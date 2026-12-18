from __future__ import annotations

from local_rag.models import Chunk, RetrievedChunk
from local_rag.retrieval import bm25_scores, lexical_tokens, rerank_hybrid


def _candidate(text: str, score: float, index: int = 0, source: str = "doc.txt") -> RetrievedChunk:
    chunk = Chunk(
        id=f"{source}-{index}",
        source=source,
        chunk_index=index,
        start_char=0,
        end_char=len(text),
        text=text,
    )
    return RetrievedChunk(chunk=chunk, score=score)


def test_lexical_tokens_are_character_bigrams_and_trigrams() -> None:
    tokens = lexical_tokens("阿里巴巴 Group!")

    assert "阿里" in tokens
    assert "里巴" in tokens
    assert "阿里巴" in tokens
    assert "里巴巴" in tokens
    assert "gro" in tokens
    assert all("!" not in token and " " not in token for token in tokens)
    assert lexical_tokens("!!!  ") == []


def test_bm25_prefers_entity_row_over_generic_chunks() -> None:
    documents = [
        "2026 年榜单说明：本榜单按营业收入排名，统计对象为中国公司。",
        "完整榜单前五名公司为甲、乙、丙、丁、戊。",
        "| 15 | 18 | +3 | 阿里巴巴集团控股有限公司 | 144,169.6 | 14,589.5 |",
    ]

    scores = bm25_scores("阿里巴巴在财富中国500强排第几？", documents)

    assert scores[2] > scores[0]
    assert scores[2] > scores[1]


def test_bm25_returns_zeros_without_overlap() -> None:
    assert bm25_scores("完全无关", ["abc", "def"]) == [0.0, 0.0]
    assert bm25_scores("任意", []) == []


def test_rerank_hybrid_moves_lexical_match_up() -> None:
    entity = _candidate("| 15 | 阿里巴巴集团控股有限公司 | 144,169.6 |", 0.5, index=5)
    candidates = [
        *(_candidate("其他企业简介与说明", 0.9 - 0.05 * index, index=index) for index in range(5)),
        entity,
    ]

    reranked = rerank_hybrid(candidates, "阿里巴巴排第几")

    new_index = next(i for i, item in enumerate(reranked) if item is entity)
    assert new_index < 5
    assert new_index <= 3


def test_rerank_hybrid_preserves_vector_order_without_lexical_overlap() -> None:
    candidates = [
        _candidate("alpha", 0.9, index=0),
        _candidate("beta", 0.8, index=1),
        _candidate("gamma", 0.7, index=2),
    ]

    assert rerank_hybrid(candidates, "zzzz") == candidates


def test_rerank_hybrid_handles_empty_and_single_candidates() -> None:
    assert rerank_hybrid([], "问题") == []
    only = _candidate("内容", 0.8)
    assert rerank_hybrid([only], "内容") == [only]


def test_hybrid_scores_do_not_modify_vector_scores() -> None:
    candidates = [
        _candidate("其他企业简介", 0.9, index=0),
        _candidate("| 15 | 阿里巴巴集团控股有限公司 |", 0.5, index=1),
    ]

    reranked = rerank_hybrid(candidates, "阿里巴巴排第几")

    assert all(isinstance(item.score, float) for item in reranked)
    assert sorted(item.score for item in reranked) == [0.5, 0.9]
