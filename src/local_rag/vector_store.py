"""FAISS 向量索引与元数据持久化，支持按文档增量更新。"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from .errors import RAGError, VectorStoreError
from .models import Chunk, Document, RetrievedChunk

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
INDEX_FILE = "index.faiss"
VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.jsonl"
DOCUMENTS_FILE = "documents.json"
MANIFEST_FILE = "manifest.json"
CORE_FILES = (MANIFEST_FILE, CHUNKS_FILE, DOCUMENTS_FILE, VECTORS_FILE)
ALL_FILES = CORE_FILES + (INDEX_FILE,)


@dataclass(frozen=True, slots=True)
class IndexManifest:
    schema_version: int
    embedding_model: str
    dimension: int
    normalize_vectors: bool
    chunk_count: int
    document_count: int


@dataclass(frozen=True, slots=True)
class StoredDocument:
    source: str
    sha256: str
    size: int
    mtime_ns: int
    chunk_ids: tuple[str, ...]


@dataclass(slots=True)
class DocumentUpdate:
    """一个新增或修改文档的完整新内容。"""

    document: Document
    chunks: Sequence[Chunk]
    vectors: np.ndarray


@dataclass(frozen=True, slots=True)
class ApplyResult:
    changed: bool
    chunks_added: int
    chunks_removed: int
    total_chunks: int


def _corrupt(detail: str) -> VectorStoreError:
    return VectorStoreError(f"索引损坏或文件不完整：{detail}。请执行 ingest --rebuild 重建索引。")


def _empty_vectors() -> np.ndarray:
    return np.empty((0, 0), dtype=np.float32)


def _has_index_files(index_dir: Path) -> bool:
    return any((index_dir / name).exists() for name in ALL_FILES)


def _require_int(data: dict[str, Any], key: str, *, minimum: int = 0) -> int:
    value = data.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} 字段无效")
    return value


def _parse_manifest(data: object) -> IndexManifest:
    if not isinstance(data, dict):
        raise ValueError("manifest 不是 JSON 对象")
    schema = data.get("schema_version")
    if type(schema) is not int or schema != SCHEMA_VERSION:
        raise ValueError(f"不支持的 schema 版本：{schema!r}")
    model = data.get("embedding_model")
    if not isinstance(model, str) or not model:
        raise ValueError("embedding_model 字段无效")
    dimension = _require_int(data, "dimension")
    normalize = data.get("normalize_vectors")
    if type(normalize) is not bool:
        raise ValueError("normalize_vectors 字段无效")
    chunk_count = _require_int(data, "chunk_count")
    document_count = _require_int(data, "document_count")
    return IndexManifest(
        schema_version=schema,
        embedding_model=model,
        dimension=dimension,
        normalize_vectors=normalize,
        chunk_count=chunk_count,
        document_count=document_count,
    )


def _parse_chunk(raw: object) -> Chunk:
    if not isinstance(raw, dict):
        raise ValueError("片段记录不是 JSON 对象")
    fields = ("id", "source", "chunk_index", "start_char", "end_char", "text")
    if any(field not in raw for field in fields):
        raise ValueError("片段记录缺少字段")
    for field in ("id", "source", "text"):
        if not isinstance(raw[field], str):
            raise ValueError(f"片段字段 {field} 类型无效")
    for field in ("chunk_index", "start_char", "end_char"):
        value = raw[field]
        if type(value) is not int or value < 0:
            raise ValueError(f"片段字段 {field} 类型无效")
    heading = raw.get("heading", "")
    if not isinstance(heading, str):
        raise ValueError("片段字段 heading 类型无效")
    return Chunk(
        id=raw["id"],
        source=raw["source"],
        chunk_index=raw["chunk_index"],
        start_char=raw["start_char"],
        end_char=raw["end_char"],
        text=raw["text"],
        heading=heading,
    )


def _load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            chunks.append(_parse_chunk(json.loads(line)))
    if len({chunk.id for chunk in chunks}) != len(chunks):
        raise ValueError("chunks.jsonl 中存在重复的片段 ID")
    return chunks


def _parse_document(source: str, raw: object) -> StoredDocument:
    if not isinstance(raw, dict):
        raise ValueError("文档记录不是 JSON 对象")
    sha256 = raw.get("sha256")
    if not isinstance(sha256, str) or not sha256:
        raise ValueError("文档 sha256 字段无效")
    size = _require_int(raw, "size")
    mtime_ns = _require_int(raw, "mtime_ns")
    chunk_ids = raw.get("chunk_ids")
    if not isinstance(chunk_ids, list) or not all(isinstance(item, str) for item in chunk_ids):
        raise ValueError("文档 chunk_ids 字段无效")
    return StoredDocument(
        source=source,
        sha256=sha256,
        size=size,
        mtime_ns=mtime_ns,
        chunk_ids=tuple(chunk_ids),
    )


def _load_documents(path: Path) -> dict[str, StoredDocument]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("documents.json 不是 JSON 对象")
    documents: dict[str, StoredDocument] = {}
    for source, raw in data.items():
        if not isinstance(source, str):
            raise ValueError("文档来源必须是字符串")
        documents[source] = _parse_document(source, raw)
    return documents


class FaissVectorStore:
    """以 IndexFlatIP 为基础的向量库；不负责向量归一化，按给定向量原样存储。"""

    def __init__(
        self,
        index_dir: Path | str,
        *,
        embedding_model: str,
        normalize_vectors: bool,
    ) -> None:
        self._index_dir = Path(index_dir)
        self._embedding_model = embedding_model
        self._normalize_vectors = normalize_vectors
        self._loaded = False
        self._manifest = IndexManifest(
            schema_version=SCHEMA_VERSION,
            embedding_model=embedding_model,
            dimension=0,
            normalize_vectors=normalize_vectors,
            chunk_count=0,
            document_count=0,
        )
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray = _empty_vectors()
        self._documents: dict[str, StoredDocument] = {}
        self._index: faiss.IndexFlatIP | None = None

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    @staticmethod
    def read_manifest(index_dir: Path | str) -> IndexManifest | None:
        """只读取清单；索引完全不存在时返回 None，损坏时抛 VectorStoreError。"""
        directory = Path(index_dir)
        manifest_path = directory / MANIFEST_FILE
        if not manifest_path.exists():
            other_files = (INDEX_FILE, VECTORS_FILE, CHUNKS_FILE, DOCUMENTS_FILE)
            if any((directory / name).exists() for name in other_files):
                raise _corrupt("缺少 manifest.json")
            return None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            return _parse_manifest(data)
        except RAGError:
            raise
        except Exception as exc:
            raise _corrupt(f"manifest.json 无法解析（{exc}）") from exc

    def _load_state(self) -> None:
        if self._loaded:
            return
        manifest = self.read_manifest(self._index_dir)
        if manifest is None:
            self._loaded = True
            return

        if manifest.embedding_model != self._embedding_model:
            raise VectorStoreError(
                f"索引由 embedding 模型 {manifest.embedding_model!r} 构建，"
                f"与当前配置 {self._embedding_model!r} 不一致。"
                "请执行 ingest --rebuild 重建索引。"
            )
        if manifest.normalize_vectors != self._normalize_vectors:
            raise VectorStoreError(
                "索引构建时的向量归一化设置（EMBEDDING_NORMALIZE）与当前配置不一致。"
                "请执行 ingest --rebuild 重建索引。"
            )

        directory = self._index_dir
        for name in (CHUNKS_FILE, DOCUMENTS_FILE, VECTORS_FILE):
            if not (directory / name).exists():
                raise _corrupt(f"缺少 {name}")

        try:
            chunks = _load_chunks(directory / CHUNKS_FILE)
            documents = _load_documents(directory / DOCUMENTS_FILE)
            vectors = np.load(directory / VECTORS_FILE, allow_pickle=False)
        except Exception as exc:
            raise _corrupt(f"元数据或向量文件无法读取（{exc}）") from exc

        if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
            raise _corrupt("vectors.npy 形状无效")
        try:
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        except Exception as exc:
            raise _corrupt(f"vectors.npy 无法转换为 float32（{exc}）") from exc

        if len(chunks) != manifest.chunk_count:
            raise _corrupt(
                f"manifest 记录 {manifest.chunk_count} 个片段，chunks.jsonl 实际有 {len(chunks)} 个"
            )
        if vectors.shape[0] != manifest.chunk_count:
            raise _corrupt(
                f"manifest 记录 {manifest.chunk_count} 个片段，vectors.npy 实际有 {vectors.shape[0]} 行"
            )
        if manifest.chunk_count == 0:
            if manifest.dimension != 0 or vectors.shape != (0, 0):
                raise _corrupt("空索引的维度或向量形状不一致")
        else:
            if manifest.dimension <= 0 or vectors.shape[1] != manifest.dimension:
                raise _corrupt(
                    f"manifest 维度 {manifest.dimension} 与 vectors.npy 列数 {vectors.shape[1]} 不一致"
                )
        if manifest.document_count != len(documents):
            raise _corrupt(
                f"manifest 记录 {manifest.document_count} 个文档，documents.json 实际有 {len(documents)} 个"
            )

        chunk_by_id = {chunk.id: chunk for chunk in chunks}
        referenced: set[str] = set()
        for source, document in documents.items():
            for chunk_id in document.chunk_ids:
                chunk = chunk_by_id.get(chunk_id)
                if chunk is None:
                    raise _corrupt(f"文档 {source} 引用了不存在的片段 {chunk_id}")
                if chunk.source != source:
                    raise _corrupt(f"片段 {chunk_id} 的来源与文档 {source} 不一致")
                if chunk_id in referenced:
                    raise _corrupt(f"片段 {chunk_id} 被多个文档引用")
                referenced.add(chunk_id)
        if referenced != set(chunk_by_id):
            raise _corrupt("存在未被任何文档引用的片段")

        index: faiss.IndexFlatIP | None = None
        if manifest.chunk_count > 0:
            index_path = directory / INDEX_FILE
            if not index_path.exists():
                raise _corrupt("缺少 index.faiss")
            try:
                # 用字节序列化而非 faiss.read_index(path)，避免 Windows 中文路径无法打开。
                raw = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
                if raw.size == 0:
                    raise ValueError("文件为空")
                loaded_index = faiss.deserialize_index(raw)
            except Exception as exc:
                raise _corrupt(f"index.faiss 无法读取（{exc}）") from exc
            if not isinstance(loaded_index, faiss.IndexFlatIP):
                raise _corrupt("index.faiss 不是 IndexFlatIP 索引")
            if loaded_index.d != manifest.dimension or loaded_index.ntotal != manifest.chunk_count:
                raise _corrupt("index.faiss 的维度或向量数量与清单不一致")
            index = loaded_index

        self._manifest = manifest
        self._chunks = chunks
        self._vectors = vectors
        self._documents = documents
        self._index = index
        self._loaded = True

    def _empty_state(self) -> None:
        self._manifest = IndexManifest(
            schema_version=SCHEMA_VERSION,
            embedding_model=self._embedding_model,
            dimension=0,
            normalize_vectors=self._normalize_vectors,
            chunk_count=0,
            document_count=0,
        )
        self._chunks = []
        self._vectors = _empty_vectors()
        self._documents = {}
        self._index = None
        self._loaded = True

    def _safe_manifest_chunk_count(self) -> int:
        try:
            manifest = self.read_manifest(self._index_dir)
        except RAGError:
            return 0
        return manifest.chunk_count if manifest is not None else 0

    def existing_documents(self) -> dict[str, StoredDocument]:
        """加载当前索引并返回已入库文档的元数据。"""
        self._load_state()
        return dict(self._documents)

    def chunks_for_source(self, source: str) -> list[Chunk]:
        """按文档返回片段（保持文档内顺序），用于结构化答案定位引用片段。"""
        self._load_state()
        return [chunk for chunk in self._chunks if chunk.source == source]

    def all_chunks(self) -> list[Chunk]:
        """返回全部片段，顺序与内部向量行号一致，用于全库关键词召回。"""
        self._load_state()
        return list(self._chunks)

    def similarities(self, query_vector: np.ndarray) -> np.ndarray:
        """返回查询向量与全部片段的点积（IndexFlatIP 同口径），与 all_chunks 对齐。"""
        self._load_state()
        if not self._chunks:
            return np.empty(0, dtype=np.float32)
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self._manifest.dimension:
            raise VectorStoreError(
                f"查询向量维度 {query.shape} 与索引维度 {self._manifest.dimension} 不一致。"
                "请检查 EMBEDDING_MODEL，或执行 ingest --rebuild 重建索引。"
            )
        return np.asarray(self._vectors @ np.ascontiguousarray(query), dtype=np.float32)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        if top_k < 1:
            raise ValueError("top_k 必须大于等于 1")
        self._load_state()
        if not self._chunks or self._index is None:
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1 or query.shape[0] != self._manifest.dimension:
            raise VectorStoreError(
                f"查询向量维度 {query.shape} 与索引维度 {self._manifest.dimension} 不一致。"
                "请检查 EMBEDDING_MODEL，或执行 ingest --rebuild 重建索引。"
            )
        query = np.ascontiguousarray(query)
        k = min(top_k, len(self._chunks))
        scores, indices = self._index.search(query.reshape(1, -1), k)

        results: list[RetrievedChunk] = []
        for score, row in zip(scores[0], indices[0], strict=False):
            if row < 0:
                continue
            results.append(RetrievedChunk(chunk=self._chunks[int(row)], score=float(score)))
        return results

    def apply_changes(
        self,
        updates: Sequence[DocumentUpdate],
        deleted_sources: Sequence[str] = (),
        *,
        rebuild: bool = False,
    ) -> ApplyResult:
        """应用新增/修改/删除。rebuild 时忽略旧索引内容，只保留本次 updates。"""
        update_list = sorted(updates, key=lambda item: item.document.source)
        update_sources = [item.document.source for item in update_list]
        if len(set(update_sources)) != len(update_sources):
            raise ValueError("updates 中存在重复的文档来源")
        delete_list = list(dict.fromkeys(deleted_sources))
        if set(update_sources) & set(delete_list):
            raise ValueError("同一文档不能同时更新和删除")

        old_files_exist = _has_index_files(self._index_dir)

        if rebuild:
            old_count = self._safe_manifest_chunk_count()
            if not update_list and not old_files_exist:
                self._empty_state()
                return ApplyResult(False, 0, 0, 0)
            old_chunks: list[Chunk] = []
            old_vectors = _empty_vectors()
            old_docs: dict[str, StoredDocument] = {}
            kept_chunks: list[Chunk] = []
            kept_rows: list[np.ndarray] = []
            kept_docs: dict[str, StoredDocument] = {}
            removed_count = old_count
        else:
            self._load_state()
            if not update_list and not delete_list:
                return ApplyResult(False, 0, 0, len(self._chunks))
            effective_deletes = [source for source in delete_list if source in self._documents]
            if not update_list and not effective_deletes:
                return ApplyResult(False, 0, 0, len(self._chunks))

            old_chunks = self._chunks
            old_vectors = self._vectors
            old_docs = self._documents
            old_row = {chunk.id: row for row, chunk in enumerate(old_chunks)}
            remove_sources = set(update_sources) | set(effective_deletes)
            kept_chunks = []
            kept_rows = []
            kept_docs = {}
            for source, document in old_docs.items():
                if source in remove_sources:
                    continue
                kept_docs[source] = document
                for chunk_id in document.chunk_ids:
                    row = old_row[chunk_id]
                    kept_chunks.append(old_chunks[row])
                    kept_rows.append(old_vectors[row])
            removed_count = len(old_chunks) - len(kept_chunks)

        current_dim = kept_rows[0].shape[0] if kept_rows else 0
        new_chunks = list(kept_chunks)
        new_rows = [np.asarray(row, dtype=np.float32).reshape(-1) for row in kept_rows]
        new_docs = dict(kept_docs)
        added_count = 0

        for update in update_list:
            document = update.document
            fingerprint = document.fingerprint
            if fingerprint.source != document.source:
                raise ValueError("文档来源与 fingerprint.source 不一致")
            chunks = list(update.chunks)
            vectors = np.asarray(update.vectors, dtype=np.float32)
            if chunks:
                if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
                    raise ValueError(
                        f"文档 {document.source} 的向量数量与片段数量不一致："
                        f"{vectors.shape} vs {len(chunks)}"
                    )
                dim = vectors.shape[1]
                if dim <= 0:
                    raise ValueError(f"文档 {document.source} 的向量维度无效")
                if current_dim and dim != current_dim:
                    raise VectorStoreError(
                        f"新向量维度 {dim} 与索引维度 {current_dim} 不一致。"
                        "请检查 EMBEDDING_MODEL，或执行 ingest --rebuild 重建索引。"
                    )
                current_dim = dim
                new_rows.extend(np.asarray(row, dtype=np.float32) for row in vectors)
                new_chunks.extend(chunks)
            elif vectors.size != 0:
                raise ValueError(f"文档 {document.source} 没有片段，却提供了非空向量")
            new_docs[document.source] = StoredDocument(
                source=document.source,
                sha256=fingerprint.sha256,
                size=fingerprint.size,
                mtime_ns=fingerprint.mtime_ns,
                chunk_ids=tuple(chunk.id for chunk in chunks),
            )
            added_count += len(chunks)

        if len({chunk.id for chunk in new_chunks}) != len(new_chunks):
            raise ValueError("更新后的片段 ID 存在重复")

        if new_rows:
            vectors_array = np.ascontiguousarray(np.vstack(new_rows), dtype=np.float32)
            dimension = vectors_array.shape[1]
        else:
            vectors_array = _empty_vectors()
            dimension = 0

        index: faiss.IndexFlatIP | None = None
        if len(new_chunks) > 0:
            index = faiss.IndexFlatIP(dimension)
            index.add(vectors_array)

        manifest = IndexManifest(
            schema_version=SCHEMA_VERSION,
            embedding_model=self._embedding_model,
            dimension=dimension,
            normalize_vectors=self._normalize_vectors,
            chunk_count=len(new_chunks),
            document_count=len(new_docs),
        )
        self._write_state(
            manifest=manifest,
            documents=new_docs,
            chunks=new_chunks,
            vectors=vectors_array,
            index=index,
        )

        self._manifest = manifest
        self._chunks = new_chunks
        self._vectors = vectors_array
        self._documents = new_docs
        self._index = index
        self._loaded = True

        logger.debug(
            "索引已更新：新增 %d 个片段，移除 %d 个片段，共 %d 个片段",
            added_count,
            removed_count,
            len(new_chunks),
        )
        return ApplyResult(
            changed=True,
            chunks_added=added_count,
            chunks_removed=max(removed_count, 0),
            total_chunks=len(new_chunks),
        )

    def _write_state(
        self,
        *,
        manifest: IndexManifest,
        documents: dict[str, StoredDocument],
        chunks: list[Chunk],
        vectors: np.ndarray,
        index: faiss.IndexFlatIP | None,
    ) -> None:
        directory = self._index_dir
        temp_paths = {name: directory / f".{name}.tmp" for name in ALL_FILES}
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if index is not None:
                serialized = np.asarray(faiss.serialize_index(index), dtype=np.uint8)
                with temp_paths[INDEX_FILE].open("wb") as handle:
                    handle.write(serialized.tobytes())
            with temp_paths[VECTORS_FILE].open("wb") as handle:
                np.save(handle, vectors)

            chunk_lines = [
                json.dumps(
                    {
                        "id": chunk.id,
                        "source": chunk.source,
                        "chunk_index": chunk.chunk_index,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                        "text": chunk.text,
                        "heading": chunk.heading,
                    },
                    ensure_ascii=False,
                )
                for chunk in chunks
            ]
            with temp_paths[CHUNKS_FILE].open("w", encoding="utf-8", newline="\n") as handle:
                if chunk_lines:
                    handle.write("\n".join(chunk_lines) + "\n")

            docs_payload = {
                source: {
                    "sha256": document.sha256,
                    "size": document.size,
                    "mtime_ns": document.mtime_ns,
                    "chunk_ids": list(document.chunk_ids),
                }
                for source, document in sorted(documents.items())
            }
            with temp_paths[DOCUMENTS_FILE].open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(docs_payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")

            manifest_payload = {
                "schema_version": manifest.schema_version,
                "embedding_model": manifest.embedding_model,
                "dimension": manifest.dimension,
                "normalize_vectors": manifest.normalize_vectors,
                "chunk_count": manifest.chunk_count,
                "document_count": manifest.document_count,
            }
            with temp_paths[MANIFEST_FILE].open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(manifest_payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")

            for name in (VECTORS_FILE, CHUNKS_FILE, DOCUMENTS_FILE):
                os.replace(temp_paths[name], directory / name)
            if index is not None:
                os.replace(temp_paths[INDEX_FILE], directory / INDEX_FILE)
            else:
                (directory / INDEX_FILE).unlink(missing_ok=True)
            os.replace(temp_paths[MANIFEST_FILE], directory / MANIFEST_FILE)
        except Exception as exc:
            for temp_path in temp_paths.values():
                temp_path.unlink(missing_ok=True)
            raise VectorStoreError(
                f"写入索引失败：{exc}。可能留下不完整文件，请重新执行 ingest --rebuild。"
            ) from exc

    def clear(self) -> None:
        """删除索引文件并恢复为空状态（用于维护或测试）。"""
        try:
            for name in ALL_FILES:
                (self._index_dir / name).unlink(missing_ok=True)
                (self._index_dir / f".{name}.tmp").unlink(missing_ok=True)
        except OSError as exc:
            raise VectorStoreError(f"清空索引失败：{exc}") from exc
        self._empty_state()
