"""RAG 编排：增量入库、阈值过滤、提示词渲染与引用构造。"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .config import Settings
from .embeddings import Embedder
from .errors import (
    ConfigError,
    DocumentError,
    EmbeddingError,
    VectorStoreError,
)
from .llm import LLMClient
from .loader import load_paths
from .models import (
    Chunk,
    Citation,
    Document,
    IngestReport,
    RAGAnswer,
    RetrievedChunk,
    SkippedFile,
)
from .prompts import PromptTemplates, load_prompts
from .retrieval import (
    expand_section_contexts,
    fuse_rankings,
    lexical_search,
)
from .splitter import split_documents
from .table_qa import TableQueryOutcome, answer_table_question
from .tables import TableStore, extract_tables
from .vector_store import DocumentUpdate, FaissVectorStore

logger = logging.getLogger(__name__)

NO_RELEVANT_CONTEXT_ANSWER = "根据已有资料无法回答该问题。"
MAX_TOP_K = 50
RETRIEVAL_FETCH_FACTOR = 3
_CITATION_PATTERN = re.compile(r"[\[【［]\s*(\d+)\s*[\]】］]")

# 进度回调：(stage, completed, total)。当前在 embedding 阶段按批触发，stage 固定为 "embed"。
ProgressCallback = Callable[[str, int, int], None]


def extract_citation_indices(answer: str) -> list[int]:
    """按出现顺序提取答案中的引用编号（支持 [1]、【1】、［1］），去重。"""
    indices: list[int] = []
    seen: set[int] = set()
    for match in _CITATION_PATTERN.finditer(answer):
        index = int(match.group(1))
        if index not in seen:
            seen.add(index)
            indices.append(index)
    return indices


def _fallback_answer() -> RAGAnswer:
    return RAGAnswer(answer=NO_RELEVANT_CONTEXT_ANSWER, sources=[], fallback=True)


def select_diverse_chunks(
    candidates: Sequence[RetrievedChunk],
    *,
    limit: int,
    max_per_doc: int,
) -> list[RetrievedChunk]:
    """在候选已按混合相关性排序的前提下，按每文档数量上限筛选。

    不按 chunk_index 相邻关系跳过候选：结构感知切分后，相邻片段通常是不同章节、
    表格或标题下的要点，跳过会把关键证据误删；多文档多样性由 max_per_doc 控制
    （0 表示不限制）。
    """
    selected: list[RetrievedChunk] = []
    counts: dict[str, int] = {}

    for item in candidates:
        source = item.chunk.source
        if max_per_doc > 0 and counts.get(source, 0) >= max_per_doc:
            continue
        selected.append(item)
        counts[source] = counts.get(source, 0) + 1
        if len(selected) >= limit:
            break

    return selected


def format_context(contexts: Sequence[RetrievedChunk]) -> str:
    """把检索片段格式化为带编号、来源和位置的资料块。"""
    blocks: list[str] = []
    for index, item in enumerate(contexts, start=1):
        chunk = item.chunk
        location = f"片段 {chunk.chunk_index}，字符 {chunk.start_char}-{chunk.end_char}"
        if chunk.heading:
            location += f"，标题：{chunk.heading}"
        blocks.append(f"[{index}] 来源：{chunk.source}（{location}）\n{chunk.text}")
    return "\n\n".join(blocks)


def _is_within(source: str, directory: str) -> bool:
    if directory in ("", "."):
        return True
    prefix = directory.rstrip("/") + "/"
    return source == directory or source.startswith(prefix)


def _is_protected(source: str, skipped: Sequence[SkippedFile]) -> bool:
    for item in skipped:
        path = item.path
        if source == path:
            return True
        if path not in ("", ".") and source.startswith(path.rstrip("/") + "/"):
            return True
    return False


def _path_still_exists(source: str) -> bool:
    try:
        os.stat(source)
    except FileNotFoundError:
        return False
    except OSError:
        # 无法判断时保守处理，不删除旧索引中的文档。
        return True
    return True


def find_deleted_sources(
    existing_sources: Sequence[str],
    loaded_sources: set[str],
    skipped: Sequence[SkippedFile],
    scanned_dirs: Sequence[str],
) -> list[str]:
    """只在本次成功扫描的目录范围内，移除磁盘上确实已不存在的旧文档。"""
    if not scanned_dirs:
        return []
    deleted: list[str] = []
    for source in existing_sources:
        if source in loaded_sources:
            continue
        if not any(_is_within(source, directory) for directory in scanned_dirs):
            continue
        if _is_protected(source, skipped):
            continue
        if _path_still_exists(source):
            continue
        deleted.append(source)
    return sorted(deleted)


class RAGPipeline:
    """把加载、切分、嵌入、向量库与 LLM 组合成完整 RAG 流程。"""

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder,
        store: FaissVectorStore,
        llm: LLMClient | None = None,
        prompts: PromptTemplates | None = None,
        table_store: TableStore | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._prompts = prompts
        self._table_store = table_store or TableStore(store.index_dir)

    def ingest(
        self,
        paths: Sequence[str | Path],
        *,
        rebuild: bool = False,
        progress: ProgressCallback | None = None,
    ) -> IngestReport:
        settings = self._settings
        load_result = load_paths(paths, max_file_size_bytes=settings.max_file_size_bytes)

        existing = {} if rebuild else self._store.existing_documents()
        loaded_sources = {document.source for document in load_result.documents}

        if rebuild:
            unchanged_docs: list[Document] = []
            changed_docs = list(load_result.documents)
            deleted_sources: list[str] = []
        else:
            unchanged_docs = [
                document
                for document in load_result.documents
                if document.source in existing
                and existing[document.source].sha256 == document.fingerprint.sha256
            ]
            unchanged_sources = {document.source for document in unchanged_docs}
            changed_docs = [
                document
                for document in load_result.documents
                if document.source not in unchanged_sources
            ]
            deleted_sources = find_deleted_sources(
                list(existing),
                loaded_sources,
                load_result.skipped,
                load_result.scanned_dirs,
            )

        if not load_result.documents and not deleted_sources:
            if load_result.skipped:
                preview = "、".join(
                    f"{item.path}（{item.reason}）" for item in load_result.skipped[:3]
                )
                suffix = (
                    f" 等 {len(load_result.skipped)} 个" if len(load_result.skipped) > 3 else ""
                )
                raise DocumentError(f"没有可入库的文档：{preview}{suffix}。")
            raise DocumentError("没有找到可处理的 .txt / .md 文档。")

        chunks = (
            split_documents(
                changed_docs,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            if changed_docs
            else []
        )
        chunks_by_source: dict[str, list[Chunk]] = {doc.source: [] for doc in changed_docs}
        for chunk in chunks:
            chunks_by_source[chunk.source].append(chunk)

        vectors_by_source = self._embed_changed_documents(changed_docs, chunks_by_source, progress)
        updates = [
            DocumentUpdate(
                document=document,
                chunks=chunks_by_source[document.source],
                vectors=vectors_by_source[document.source],
            )
            for document in changed_docs
        ]

        apply_result = self._store.apply_changes(
            updates,
            deleted_sources=deleted_sources,
            rebuild=rebuild,
        )
        tables_by_source = {document.source: extract_tables(document) for document in changed_docs}
        table_result = self._table_store.apply_changes(
            tables_by_source,
            deleted_sources=deleted_sources,
            rebuild=rebuild,
        )

        added = sum(1 for update in updates if update.document.source not in existing)
        updated = len(updates) - added
        report = IngestReport(
            added=added,
            updated=updated,
            unchanged=len(unchanged_docs),
            deleted=len(deleted_sources),
            chunks_added=apply_result.chunks_added,
            chunks_removed=apply_result.chunks_removed,
            total_chunks=apply_result.total_chunks,
            tables_added=table_result.tables_added,
            tables_removed=table_result.tables_removed,
            total_tables=table_result.total_tables,
            skipped_files=list(load_result.skipped),
        )
        logger.debug(
            "入库完成：新增 %d，更新 %d，未变 %d，删除 %d，跳过 %d，片段总数 %d，表格总数 %d",
            report.added,
            report.updated,
            report.unchanged,
            report.deleted,
            report.skipped,
            report.total_chunks,
            report.total_tables,
        )
        return report

    def _embed_changed_documents(
        self,
        changed_docs: Sequence[Document],
        chunks_by_source: dict[str, list[Chunk]],
        progress: ProgressCallback | None,
    ) -> dict[str, np.ndarray]:
        flat_chunks = [chunk for doc in changed_docs for chunk in chunks_by_source[doc.source]]
        if not flat_chunks:
            return {doc.source: np.empty((0, 0), dtype=np.float32) for doc in changed_docs}

        vectors = self._embed_texts([chunk.text for chunk in flat_chunks], progress)
        vectors_by_source: dict[str, np.ndarray] = {}
        offset = 0
        for document in changed_docs:
            count = len(chunks_by_source[document.source])
            if count:
                vectors_by_source[document.source] = vectors[offset : offset + count]
            else:
                vectors_by_source[document.source] = np.empty((0, 0), dtype=np.float32)
            offset += count
        return vectors_by_source

    def _embed_texts(
        self,
        texts: Sequence[str],
        progress: ProgressCallback | None,
    ) -> np.ndarray:
        batch_size = self._settings.embedding_batch_size
        total = len(texts)
        collected: list[np.ndarray] = []

        for start in range(0, total, batch_size):
            batch = list(texts[start : start + batch_size])
            raw_vectors = self._embedder.embed_documents(batch)
            vectors = np.asarray(raw_vectors, dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                raise EmbeddingError(
                    f"向量模型返回的形状不符合预期：期望 {len(batch)} 条向量，"
                    f"实际为 {vectors.shape}。"
                )
            collected.append(np.ascontiguousarray(vectors))
            if progress is not None:
                progress("embed", min(start + len(batch), total), total)

        if not collected:
            return np.empty((0, 0), dtype=np.float32)
        try:
            return np.ascontiguousarray(np.vstack(collected), dtype=np.float32)
        except ValueError as exc:
            raise EmbeddingError(f"合并批次向量失败：{exc}") from exc

    def ask(self, question: str, *, top_k: int | None = None) -> RAGAnswer:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("问题不能为空。")

        k = self._settings.top_k if top_k is None else top_k
        if not 1 <= k <= MAX_TOP_K:
            raise ValueError(f"top_k 必须在 1 到 {MAX_TOP_K} 之间。")

        if self._llm is None:
            raise ConfigError("执行 ask 需要一个 LLM 客户端。")
        prompts = self._prompts or load_prompts(self._settings.prompts_dir)

        manifest = FaissVectorStore.read_manifest(self._store.index_dir)
        if manifest is None:
            raise VectorStoreError("索引不存在，请先执行 `local-rag ingest <路径>` 建立索引。")
        # 触发完整校验（模型、归一化设置、文件一致性和模型配置），也避免配置错误时白跑向量模型。
        _ = self._store.existing_documents()
        if manifest.chunk_count == 0:
            return _fallback_answer()

        if self._settings.structured_qa_enabled:
            structured = self._answer_from_tables(clean_question)
            if structured is not None:
                return structured

        query_vector = self._embedder.embed_query(clean_question)
        fetch_k = min(k * RETRIEVAL_FETCH_FACTOR, MAX_TOP_K)
        vector_results = self._store.search(query_vector, fetch_k)
        vector_filtered = [
            item for item in vector_results if item.score >= self._settings.min_similarity
        ]
        all_chunks = self._store.all_chunks()
        similarities = self._store.similarities(query_vector)
        similarity_by_id = {
            chunk.id: float(score) for chunk, score in zip(all_chunks, similarities, strict=True)
        }
        lexical_hits = lexical_search(clean_question, all_chunks, fetch_k)
        lexical_candidates = [
            RetrievedChunk(chunk=chunk, score=similarity_by_id[chunk.id])
            for chunk, _ in lexical_hits
            if similarity_by_id[chunk.id] >= self._settings.min_similarity
        ]
        fused = fuse_rankings(vector_filtered, lexical_candidates)
        selected = select_diverse_chunks(
            fused,
            limit=k,
            max_per_doc=self._settings.max_chunks_per_doc,
        )
        expanded = expand_section_contexts(
            selected,
            all_chunks,
            clean_question,
            max_chunks=self._settings.section_expansion_max_chunks,
            similarity_by_id=similarity_by_id,
        )
        logger.debug(
            "检索：向量候选 %d（阈值 %.3f 后 %d），全库关键词命中 %d（阈值后 %d），"
            "融合 %d，每文档上限后 %d，章节展开后 %d",
            len(vector_results),
            self._settings.min_similarity,
            len(vector_filtered),
            len(lexical_hits),
            len(lexical_candidates),
            len(fused),
            len(selected),
            len(expanded),
        )
        if not expanded:
            return _fallback_answer()
        filtered = expanded

        citations = [
            Citation(
                index=index,
                source=item.chunk.source,
                chunk_index=item.chunk.chunk_index,
                start_char=item.chunk.start_char,
                end_char=item.chunk.end_char,
                score=item.score,
                heading=item.chunk.heading,
            )
            for index, item in enumerate(filtered, start=1)
        ]
        system, user = prompts.render(context=format_context(filtered), question=clean_question)
        answer = self._llm.generate(system, user)
        cited = extract_citation_indices(answer)
        valid_indices = tuple(sorted(i for i in set(cited) if 1 <= i <= len(citations)))
        invalid_indices = sorted(i for i in set(cited) if not 1 <= i <= len(citations))
        if invalid_indices:
            logger.warning(
                "模型回答引用了不存在的来源编号：%s（候选共 %d 个）",
                "、".join(f"[{index}]" for index in invalid_indices),
                len(citations),
            )
        return RAGAnswer(
            answer=answer,
            sources=citations,
            fallback=False,
            cited_indices=valid_indices,
            mode="rag",
        )

    def _answer_from_tables(self, question: str) -> RAGAnswer | None:
        tables = self._table_store.load()
        if not tables:
            return None
        outcome = answer_table_question(question, tables, llm=self._llm)
        if outcome is None:
            return None
        citations = self._structured_citations(outcome)
        logger.debug(
            "结构化表格回答：mode=%s，引用表格 %d 张，SQL/操作=%s",
            outcome.mode,
            len(citations),
            outcome.sql,
        )
        return RAGAnswer(
            answer=outcome.answer,
            sources=citations,
            fallback=False,
            cited_indices=tuple(citation.index for citation in citations),
            mode="structured",
        )

    def _structured_citations(self, outcome: TableQueryOutcome) -> list[Citation]:
        citations: list[Citation] = []
        for index, table in enumerate(outcome.tables, start=1):
            chunks = self._store.chunks_for_source(table.source)
            chunk_index = next(
                (
                    chunk.chunk_index
                    for chunk in chunks
                    if chunk.start_char <= table.start_char < chunk.end_char
                ),
                chunks[0].chunk_index if chunks else 0,
            )
            citations.append(
                Citation(
                    index=index,
                    source=table.source,
                    chunk_index=chunk_index,
                    start_char=table.start_char,
                    end_char=table.end_char,
                    score=1.0,
                    heading=table.heading,
                )
            )
        return citations
