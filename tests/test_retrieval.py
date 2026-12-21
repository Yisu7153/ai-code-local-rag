from __future__ import annotations

from local_rag.models import Chunk, RetrievedChunk
from local_rag.retrieval import (
    bm25_scores,
    expand_section_contexts,
    fuse_rankings,
    has_exhaustive_section_cue,
    lexical_search,
    lexical_tokens,
    rerank_hybrid,
)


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


def test_lexical_tokens_use_cjk_ngrams_and_latin_words() -> None:
    tokens = lexical_tokens("阿里巴巴 Group! FAISS")

    assert "阿里" in tokens
    assert "里巴" in tokens
    assert "阿里巴" in tokens
    assert "里巴巴" in tokens
    assert "group" in tokens
    assert "faiss" in tokens
    assert "gro" not in tokens
    assert "fa" not in tokens
    assert "ss" not in tokens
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


def _chunk(
    text: str,
    *,
    index: int,
    source: str = "doc.md",
    heading: str = "",
) -> Chunk:
    return Chunk(
        id=f"{source}-{index}",
        source=source,
        chunk_index=index,
        start_char=0,
        end_char=len(text),
        text=text,
        heading=heading,
    )


def test_lexical_search_covers_all_chunks_and_matches_heading_path() -> None:
    chunks = [
        _chunk("无关内容", index=0, heading="其他"),
        _chunk("正文中的实体行", index=1, heading="榜单 > 中国上榜企业"),
        _chunk("其他企业简介", index=2, heading="说明"),
    ]

    by_heading = lexical_search("中国上榜企业", chunks, 2)
    by_entity = lexical_search("实体行", chunks, 2)

    assert by_heading and by_heading[0][0].id == "doc.md-1"
    assert by_entity and by_entity[0][0].id == "doc.md-1"
    assert lexical_search("完全没有的词", chunks, 2) == []
    assert lexical_search("任意", [], 2) == []


def test_fuse_rankings_combines_lists_and_keeps_vector_scores() -> None:
    a = _candidate("A", 0.9, index=0)
    b = _candidate("B", 0.8, index=1)
    c = _candidate("C", 0.7, index=2)
    d = _candidate("D", 0.4, index=3)

    fused = fuse_rankings([a, b, c], [c, a, d])

    assert [item.chunk.id for item in fused] == ["doc.txt-0", "doc.txt-2", "doc.txt-1", "doc.txt-3"]
    assert len({item.chunk.id for item in fused}) == 4
    scores = {item.chunk.id: item.score for item in fused}
    assert scores == {"doc.txt-0": 0.9, "doc.txt-1": 0.8, "doc.txt-2": 0.7, "doc.txt-3": 0.4}
    assert fuse_rankings([], []) == []
    assert [item.chunk.id for item in fuse_rankings([a], [])] == ["doc.txt-0"]
    assert [item.chunk.id for item in fuse_rankings([], [d])] == ["doc.txt-3"]


def test_exhaustive_section_cue_detection() -> None:
    assert has_exhaustive_section_cue("请列出该章节的全部要点") is True
    assert has_exhaustive_section_cue("文件里有哪些要求？") is True
    assert has_exhaustive_section_cue("国家电网在两个榜单分别是什么情况") is False
    assert has_exhaustive_section_cue("RAG 的典型流程是什么？") is False


def test_expand_section_contexts_includes_all_contiguous_siblings() -> None:
    section = [
        _chunk("第一节正文0", index=0, heading="文档 > 要求"),
        _chunk("第一节正文1", index=1, heading="文档 > 要求"),
        _chunk("第一节正文2", index=2, heading="文档 > 要求"),
    ]
    other = _chunk("另一节正文", index=3, heading="文档 > 其他")
    selected = [_candidate_for(section[1], 0.9), _candidate_for(other, 0.8)]
    similarity = {chunk.id: 0.5 for chunk in [*section, other]}

    expanded = expand_section_contexts(
        selected,
        [*section, other],
        "请列出全部要点",
        max_chunks=5,
        similarity_by_id=similarity,
    )

    assert [item.chunk.id for item in expanded] == [
        "doc.md-0",
        "doc.md-1",
        "doc.md-2",
        "doc.md-3",
    ]
    assert expanded[0].score == 0.5
    no_cue = expand_section_contexts(
        selected,
        [*section, other],
        "这一节讲了什么？",
        max_chunks=5,
        similarity_by_id=similarity,
    )
    assert [item.chunk.id for item in no_cue] == ["doc.md-1", "doc.md-3"]
    disabled = expand_section_contexts(
        selected,
        [*section, other],
        "请列出全部要点",
        max_chunks=0,
        similarity_by_id=similarity,
    )
    assert [item.chunk.id for item in disabled] == ["doc.md-1", "doc.md-3"]


def test_expand_section_contexts_prioritizes_anchor_when_section_exceeds_budget() -> None:
    section = [_chunk(f"正文{index}", index=index, heading="文档 > 要求") for index in range(5)]
    selected = [_candidate_for(section[3], 0.9)]
    similarity = {chunk.id: 0.5 for chunk in section}

    expanded = expand_section_contexts(
        selected,
        section,
        "列出全部要点",
        max_chunks=3,
        similarity_by_id=similarity,
    )

    assert [item.chunk.id for item in expanded] == ["doc.md-3", "doc.md-0", "doc.md-1"]


def test_expand_section_contexts_skips_low_relevance_noise_section() -> None:
    relevant = _candidate_for(_chunk("RAG 检索流程说明", index=0), 0.9)
    noise_section = [
        _chunk("无关榜单" + str(index), index=index + 1, heading="榜单 > 完整榜单")
        for index in range(4)
    ]
    selected = [relevant, _candidate_for(noise_section[0], 0.3)]
    similarity = {chunk.id: 0.3 for chunk in noise_section}

    expanded = expand_section_contexts(
        selected,
        [relevant.chunk, *noise_section],
        "RAG 有哪些要点？",
        max_chunks=10,
        similarity_by_id=similarity,
    )

    assert [item.chunk.id for item in expanded] == [relevant.chunk.id, noise_section[0].id]


def _candidate_for(chunk: Chunk, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, score=score)
