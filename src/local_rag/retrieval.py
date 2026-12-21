"""混合检索与上下文扩展：字符 n-gram BM25、RRF 融合与章节展开。"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence

from .models import Chunk, RetrievedChunk

_NGRAM_SIZES = (2, 3)
_LEXICAL_RUN_RE = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_BM25_K1 = 1.2
_BM25_B = 0.75
_RRF_K = 60
EXHAUSTIVE_SECTION_HINTS = (
    "全部",
    "所有",
    "完整",
    "列出",
    "名单",
    "有哪些",
    "哪些",
    "总结",
    "概括",
    "要点",
    "汇总",
    "各自",
    "一一",
    "分别列出",
    "分别说明",
)


def lexical_tokens(text: str) -> list[str]:
    """切分中英文词项：CJK 连续串取 2/3-gram，拉丁字母与数字按整词。

    不依赖分词库：中文实体名（如“阿里巴巴”）会稳定产生“阿里/里巴/巴巴”等
    稀有 n-gram；英文缩写（如 `FAISS`、`RAG`）保留整词，避免拆成 `ai`/`ss`
    后误命中随机英文公司名。
    """
    tokens: list[str] = []
    for run in _LEXICAL_RUN_RE.findall(text.lower()):
        if run[0].isascii():
            if len(run) >= 2:
                tokens.append(run)
            continue
        for size in _NGRAM_SIZES:
            tokens.extend(run[index : index + size] for index in range(max(0, len(run) - size + 1)))
    return tokens


def bm25_scores(query: str, documents: Sequence[str]) -> list[float]:
    """对给定文档集合计算查询的 BM25 分数（字符 n-gram 作为词项）。"""
    if not documents:
        return []
    query_tokens = list(dict.fromkeys(lexical_tokens(query)))
    if not query_tokens:
        return [0.0] * len(documents)

    tokenized_docs = [lexical_tokens(document) for document in documents]
    doc_count = len(tokenized_docs)
    average_length = sum(len(tokens) for tokens in tokenized_docs) / doc_count
    if average_length <= 0:
        return [0.0] * doc_count

    document_frequency: Counter[str] = Counter()
    for tokens in tokenized_docs:
        document_frequency.update(set(tokens))

    scores: list[float] = []
    for tokens in tokenized_docs:
        term_frequency = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            frequency = term_frequency.get(token, 0)
            if frequency == 0:
                continue
            idf = math.log(
                1.0
                + (doc_count - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5)
            )
            denominator = frequency + _BM25_K1 * (
                1.0 - _BM25_B + _BM25_B * len(tokens) / average_length
            )
            score += idf * frequency * (_BM25_K1 + 1.0) / denominator
        scores.append(score)
    return scores


def lexical_search(
    query: str,
    chunks: Sequence[Chunk],
    top_k: int,
) -> list[tuple[Chunk, float]]:
    """在整个语料上按 BM25 召回关键词命中的片段（含标题路径参与匹配）。"""
    if top_k < 1:
        raise ValueError("top_k 必须大于等于 1")
    if not chunks:
        return []
    documents = [
        f"{chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text for chunk in chunks
    ]
    scores = bm25_scores(query, documents)
    order = sorted(range(len(chunks)), key=lambda index: (-scores[index], index))
    return [(chunks[index], scores[index]) for index in order[:top_k] if scores[index] > 0]


def fuse_rankings(
    vector_candidates: Sequence[RetrievedChunk],
    lexical_candidates: Sequence[RetrievedChunk],
    *,
    rrf_k: int = _RRF_K,
) -> list[RetrievedChunk]:
    """用 Reciprocal Rank Fusion 融合向量与关键词两个有序候选列表。

    同一个片段同时出现在两个列表时，保留向量候选对象并累加两个 RRF 分数；
    只有词面命中的片段也能凭关键词排名进入结果，解决全库精确词项召回。
    """
    vector_items: list[RetrievedChunk] = []
    vector_seen: set[str] = set()
    for item in vector_candidates:
        if item.chunk.id not in vector_seen:
            vector_seen.add(item.chunk.id)
            vector_items.append(item)
    lexical_items: list[RetrievedChunk] = []
    lexical_seen: set[str] = set()
    for item in lexical_candidates:
        if item.chunk.id not in lexical_seen:
            lexical_seen.add(item.chunk.id)
            lexical_items.append(item)

    if not lexical_items:
        return vector_items
    if not vector_items:
        return lexical_items

    vector_rank = {item.chunk.id: rank for rank, item in enumerate(vector_items, start=1)}
    lexical_rank = {item.chunk.id: rank for rank, item in enumerate(lexical_items, start=1)}
    union: list[RetrievedChunk] = list(vector_items)
    union.extend(item for item in lexical_items if item.chunk.id not in vector_seen)

    missing_rank = len(union) + len(vector_items) + len(lexical_items) + 1
    fused: list[tuple[float, int, int, str, RetrievedChunk]] = []
    for item in union:
        chunk_id = item.chunk.id
        v_rank = vector_rank.get(chunk_id, missing_rank)
        l_rank = lexical_rank.get(chunk_id, missing_rank)
        score = 1.0 / (rrf_k + v_rank) + 1.0 / (rrf_k + l_rank)
        fused.append((score, v_rank, l_rank, chunk_id, item))
    fused.sort(key=lambda entry: (-entry[0], entry[1], entry[2], entry[3]))
    return [entry[4] for entry in fused]


def rerank_hybrid(
    candidates: Sequence[RetrievedChunk],
    query: str,
    *,
    rrf_k: int = _RRF_K,
) -> list[RetrievedChunk]:
    """在给定候选池内融合向量排名与 BM25 排名。

    candidates 需按向量分数降序传入。若没有任何候选与查询存在词面重叠，
    直接保持原顺序，避免无意义的排名扰动。
    """
    items = list(candidates)
    if len(items) <= 1:
        return items
    lexical = bm25_scores(query, [item.chunk.text for item in items])
    if not any(score > 0 for score in lexical):
        return items

    lexical_order = sorted(range(len(items)), key=lambda index: (-lexical[index], index))
    lexical_items = [items[index] for index in lexical_order]
    return fuse_rankings(items, lexical_items, rrf_k=rrf_k)


def has_exhaustive_section_cue(question: str) -> bool:
    compact = "".join(question.split()).lower()
    return any(hint in compact for hint in EXHAUSTIVE_SECTION_HINTS)


def _contiguous_section(anchor: Chunk, source_chunks: Sequence[Chunk]) -> list[Chunk]:
    if not anchor.heading or not source_chunks:
        return [anchor]
    anchor_index = next(
        (index for index, chunk in enumerate(source_chunks) if chunk.id == anchor.id),
        None,
    )
    if anchor_index is None:
        return [anchor]
    left = anchor_index
    while left > 0 and source_chunks[left - 1].heading == anchor.heading:
        left -= 1
    right = anchor_index + 1
    while right < len(source_chunks) and source_chunks[right].heading == anchor.heading:
        right += 1
    return list(source_chunks[left:right])


def expand_section_contexts(
    selected: Sequence[RetrievedChunk],
    all_chunks: Sequence[Chunk],
    question: str,
    *,
    max_chunks: int,
    similarity_by_id: Mapping[str, float],
) -> list[RetrievedChunk]:
    """对枚举/总结类问题展开排名最高的多片段章节，补全同一标题下的兄弟片段。

    预算 ``max_chunks`` 是展开后上下文的最大片段数；若小节片段数不超过预算，
    会优先完整包含整节，再保留其余已选片段，避免长节被其他入选片段挤掉。
    非穷举类问题或没有可展开章节时原样返回。
    """
    selected_items = list(selected)
    if max_chunks <= 0 or not selected_items or not has_exhaustive_section_cue(question):
        return selected_items
    budget = max(len(selected_items), max_chunks)

    by_source: dict[str, list[Chunk]] = {}
    for chunk in all_chunks:
        by_source.setdefault(chunk.source, []).append(chunk)
    for chunks in by_source.values():
        chunks.sort(key=lambda chunk: chunk.chunk_index)

    top_score = max(item.score for item in selected_items)
    score_floor = top_score * 0.8 if top_score > 0 else 0.0
    chosen_siblings: list[Chunk] | None = None
    chosen_anchor: Chunk | None = None
    anchor_score = 0.0
    for item in selected_items:
        if item.score < score_floor:
            continue
        anchor = item.chunk
        if not anchor.heading:
            continue
        siblings = _contiguous_section(anchor, by_source.get(anchor.source, []))
        if len(siblings) > 1:
            chosen_siblings = siblings
            chosen_anchor = anchor
            anchor_score = item.score
            break
    if chosen_siblings is None or chosen_anchor is None:
        return selected_items

    if len(chosen_siblings) > budget:
        chosen_siblings = [
            chosen_anchor,
            *(chunk for chunk in chosen_siblings if chunk.id != chosen_anchor.id),
        ]
    section_chunks = chosen_siblings[:budget]

    result: list[RetrievedChunk] = []
    seen: set[str] = set()
    for sibling in section_chunks:
        result.append(
            RetrievedChunk(
                chunk=sibling,
                score=float(similarity_by_id.get(sibling.id, anchor_score)),
            )
        )
        seen.add(sibling.id)
    for item in selected_items:
        if len(result) >= budget:
            break
        if item.chunk.id in seen:
            continue
        result.append(item)
        seen.add(item.chunk.id)
    return result
