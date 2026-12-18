"""轻量混合检索重排：字符 n-gram BM25 与向量检索排名做 RRF 融合。"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from .models import RetrievedChunk

_NGRAM_SIZES = (2, 3)
_BM25_K1 = 1.2
_BM25_B = 0.75
_RRF_K = 60


def lexical_tokens(text: str) -> list[str]:
    """把文本规范化为小写字母数字/CJK 连续串，并切出 2-gram 与 3-gram。

    不依赖分词库：中文实体名（如“阿里巴巴”）会稳定产生“阿里/里巴/巴巴”等
    稀有 n-gram，适合在候选池内把包含实体行的表格片段排到前面。
    """
    normalized = "".join(char for char in text.lower() if char.isalnum())
    tokens: list[str] = []
    for size in _NGRAM_SIZES:
        tokens.extend(
            normalized[index : index + size] for index in range(max(0, len(normalized) - size + 1))
        )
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


def rerank_hybrid(
    candidates: Sequence[RetrievedChunk],
    query: str,
    *,
    rrf_k: int = _RRF_K,
) -> list[RetrievedChunk]:
    """用 Reciprocal Rank Fusion 融合向量排名与 BM25 排名。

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
    lexical_rank = {index: rank for rank, index in enumerate(lexical_order, start=1)}

    fused: list[tuple[float, int, RetrievedChunk]] = []
    for vector_rank, item in enumerate(items, start=1):
        score = 1.0 / (rrf_k + vector_rank) + 1.0 / (rrf_k + lexical_rank[vector_rank - 1])
        fused.append((score, vector_rank, item))
    fused.sort(key=lambda entry: (-entry[0], entry[1]))
    return [item for _, _, item in fused]
