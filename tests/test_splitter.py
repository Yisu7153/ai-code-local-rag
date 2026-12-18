from __future__ import annotations

import pytest

from local_rag.models import Document, FileFingerprint
from local_rag.splitter import clean_text, split_documents


def _doc(text: str, source: str = "doc.txt") -> Document:
    fingerprint = FileFingerprint(source=source, sha256="0" * 64, size=len(text), mtime_ns=0)
    return Document(source=source, text=text, fingerprint=fingerprint)


def _split(text: str, *, chunk_size: int = 500, chunk_overlap: int = 80, source: str = "doc.txt"):
    return split_documents([_doc(text, source)], chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_short_text_produces_single_chunk_with_exact_position() -> None:
    chunks = _split(" 你好，世界。 ", chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.text == "你好，世界。"
    assert chunk.source == "doc.txt"
    assert chunk.chunk_index == 0
    assert chunk.start_char == 1
    assert chunk.end_char == 7


def test_long_text_respects_size_and_overlap_with_hard_split() -> None:
    text = "字" * 1200

    chunks = _split(text, chunk_size=500, chunk_overlap=80)

    assert len(chunks) == 3
    assert all(len(chunk.text) <= 500 for chunk in chunks)
    assert [(c.start_char, c.end_char) for c in chunks] == [(0, 500), (420, 920), (840, 1200)]
    assert chunks[1].text[:80] == chunks[0].text[-80:]
    assert chunks[2].text[:80] == chunks[1].text[-80:]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_prefers_paragraph_boundary_over_hard_cut() -> None:
    first_paragraph = "甲" * 60
    second_paragraph = "乙" * 60
    text = first_paragraph + "\n\n" + second_paragraph

    chunks = _split(text, chunk_size=100, chunk_overlap=10)

    assert chunks[0].text == first_paragraph
    assert chunks[0].end_char == 60
    assert chunks[1].text.startswith("甲" * 10)
    assert "乙" in chunks[1].text
    assert len(chunks[1].text) <= 100


def test_prefers_sentence_punctuation_without_splitting_mid_sentence() -> None:
    text = "甲" * 30 + "。" + "乙" * 60

    chunks = _split(text, chunk_size=50, chunk_overlap=0)

    assert chunks[0].text == "甲" * 30 + "。"
    assert chunks[0].end_char == 31
    assert chunks[1].text == "乙" * 50
    assert chunks[2].text == "乙" * 10


def test_prefers_newline_and_space_boundaries() -> None:
    line_text = "甲" * 30 + "\n" + "乙" * 60
    chunks = _split(line_text, chunk_size=50, chunk_overlap=0)
    assert chunks[0].text == "甲" * 30
    assert chunks[0].end_char == 30

    word_text = "word " * 20
    word_chunks = _split(word_text, chunk_size=50, chunk_overlap=0)
    assert all(len(chunk.text) <= 50 for chunk in word_chunks)
    assert all(
        not chunk.text.startswith(" ") and not chunk.text.endswith(" ") for chunk in word_chunks
    )
    assert all(chunk.text.endswith("word") for chunk in word_chunks)


def test_cleaning_removes_zero_width_and_control_characters() -> None:
    raw = "﻿​你好\x00世界‍\r\n下一行\t结束\x07"

    cleaned = clean_text(raw)

    assert cleaned == "你好世界\n下一行\t结束"
    chunks = _split(raw, chunk_size=100, chunk_overlap=0)
    assert chunks[0].text == "你好世界\n下一行\t结束"
    assert cleaned[chunks[0].start_char : chunks[0].end_char] == chunks[0].text


def test_whitespace_only_text_produces_no_chunks() -> None:
    assert _split(" \n\t\r\n​　 ") == []


def test_positions_always_slice_cleaned_text() -> None:
    text = "第一段内容。\n\n" + "第二段内容很长。" * 40 + "\n结束"

    chunks = _split(text, chunk_size=80, chunk_overlap=15)

    assert chunks
    assert all(chunk.text == text[chunk.start_char : chunk.end_char] for chunk in chunks)
    assert all(len(chunk.text) <= 80 for chunk in chunks)
    assert all(not chunk.text[0].isspace() and not chunk.text[-1].isspace() for chunk in chunks)


def test_ids_are_stable_and_source_dependent() -> None:
    first = _split("同一段文本内容" * 30, chunk_size=80, chunk_overlap=10, source="a.txt")
    second = _split("同一段文本内容" * 30, chunk_size=80, chunk_overlap=10, source="a.txt")
    other_source = _split("同一段文本内容" * 30, chunk_size=80, chunk_overlap=10, source="b.txt")

    assert [c.id for c in first] == [c.id for c in second]
    assert [c.id for c in first] != [c.id for c in other_source]
    assert len({c.id for c in first}) == len(first)


def test_multiple_documents_keep_their_own_index_and_source() -> None:
    documents = [_doc("第一篇内容", "a.md"), _doc("第二篇内容", "b.md")]

    chunks = split_documents(documents, chunk_size=100, chunk_overlap=10)

    assert [(c.source, c.chunk_index, c.text) for c in chunks] == [
        ("a.md", 0, "第一篇内容"),
        ("b.md", 0, "第二篇内容"),
    ]


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-1, 0), (100, -1), (100, 100), (100, 120)],
)
def test_invalid_parameters_raise(chunk_size: int, chunk_overlap: int) -> None:
    with pytest.raises(ValueError):
        split_documents([_doc("内容")], chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_markdown_headings_split_sections_and_record_heading_path() -> None:
    text = "# 总览\n概览内容。\n\n## 利润\n利润段落内容。\n\n## 营收\n营收段落内容。"
    document = _doc(text, "report.md")

    chunks = split_documents([document], chunk_size=1000, chunk_overlap=0)

    assert [chunk.heading for chunk in chunks] == ["总览", "总览 > 利润", "总览 > 营收"]
    assert chunks[0].text == "# 总览\n概览内容。"
    assert chunks[1].text.startswith("## 利润")
    assert chunks[2].text.startswith("## 营收")
    assert all(chunk.text == text[chunk.start_char : chunk.end_char] for chunk in chunks)


def test_markdown_nested_headings_build_full_path() -> None:
    text = "# A\nA1\n\n## B\nB1\n\n### C\nC1\n\n# D\nD1"
    document = _doc(text, "nested.md")

    chunks = split_documents([document], chunk_size=1000, chunk_overlap=0)

    assert [chunk.heading for chunk in chunks] == ["A", "A > B", "A > B > C", "D"]


def test_markdown_table_is_kept_whole_in_one_chunk() -> None:
    text = (
        "# 榜单\n\n| 公司 | 营收 |\n| --- | --- |\n| 甲 | 100 |\n| 乙 | 200 |\n\n## 说明\n\n结束。"
    )
    document = _doc(text, "table.md")

    chunks = split_documents([document], chunk_size=200, chunk_overlap=0)

    table_chunks = [chunk for chunk in chunks if "| 公司 |" in chunk.text]
    assert len(table_chunks) == 1
    assert "| 甲 | 100 |" in table_chunks[0].text
    assert "| 乙 | 200 |" in table_chunks[0].text
    assert table_chunks[0].heading == "榜单"
    assert all(chunk.text == text[chunk.start_char : chunk.end_char] for chunk in chunks)
    assert all(len(chunk.text) <= 200 for chunk in chunks)


def test_long_markdown_table_splits_at_row_boundaries_without_overlap() -> None:
    header = "| 公司 | 营收 |\n| --- | --- |\n"
    rows = [f"| 公司{index:02d} | {index * 1000} |" for index in range(1, 21)]
    text = "## 数据\n\n" + header + "\n".join(rows)
    document = _doc(text, "long_table.md")

    chunks = split_documents([document], chunk_size=80, chunk_overlap=10)

    table_chunks = [chunk for chunk in chunks if "|" in chunk.text]
    assert len(table_chunks) >= 2
    assert all(chunk.heading == "数据" for chunk in chunks)
    assert all(len(chunk.text) <= 80 for chunk in chunks)
    assert all(chunk.text == text[chunk.start_char : chunk.end_char] for chunk in chunks)
    for row in rows:
        assert any(row in chunk.text for chunk in chunks), f"行被截断：{row}"
    row_occurrences = sum(chunk.text.count(rows[0]) for chunk in chunks)
    assert row_occurrences == 1


def test_headings_inside_code_fence_are_ignored() -> None:
    text = "# 标题\n\n```\n# 不是标题\n```\n\n正文。"
    document = _doc(text, "fence.md")

    chunks = split_documents([document], chunk_size=500, chunk_overlap=0)

    assert len(chunks) == 1
    assert chunks[0].heading == "标题"
    assert "# 不是标题" in chunks[0].text


def test_markdown_without_structure_falls_back_to_plain_splitter() -> None:
    text = "甲" * 120
    document = _doc(text, "plain.md")

    chunks = split_documents([document], chunk_size=50, chunk_overlap=10)

    assert all(chunk.heading == "" for chunk in chunks)
    assert all(len(chunk.text) <= 50 for chunk in chunks)


def test_short_markdown_sections_with_overlap_do_not_shrink_into_fragments() -> None:
    parts = []
    for index in range(1, 11):
        parts.append(f"## 第{index}节\n\n" + "本节内容" * 50 + f"标记{index}")
    text = "\n\n".join(parts)

    chunks = split_documents([_doc(text, "many_sections.md")], chunk_size=500, chunk_overlap=80)

    assert len(chunks) == 10
    assert [chunk.heading for chunk in chunks] == [f"第{index}节" for index in range(1, 11)]
    assert [chunk.chunk_index for chunk in chunks] == list(range(10))
    assert all(len(chunk.text) > 150 for chunk in chunks)
    assert len({(chunk.start_char, chunk.end_char) for chunk in chunks}) == 10
    assert len({chunk.text for chunk in chunks}) == 10
    assert all(chunk.text == text[chunk.start_char : chunk.end_char] for chunk in chunks)


def test_heading_directly_before_table_is_not_emitted_as_standalone_chunk() -> None:
    text = "# 区号表\n\n| 城市 | 区号 |\n| --- | --- |\n| 深圳市 | 0755 |\n"

    chunks = split_documents([_doc(text, "area.md")], chunk_size=500, chunk_overlap=80)

    assert len(chunks) == 1
    assert chunks[0].heading == "区号表"
    assert chunks[0].text.startswith("| 城市 | 区号 |")
    assert "| 深圳市 | 0755 |" in chunks[0].text


def test_long_table_with_overlap_has_unique_ranges_and_no_fragments() -> None:
    rows = [f"| 城市{index:03d} | 0{index:03d} |" for index in range(1, 101)]
    text = "## 明细\n\n| 城市 | 区号 |\n|---|---|\n" + "\n".join(rows)

    chunks = split_documents([_doc(text, "cities.md")], chunk_size=300, chunk_overlap=80)

    assert len(chunks) >= 2
    assert all(chunk.heading == "明细" for chunk in chunks)
    assert all(len(chunk.text) <= 300 for chunk in chunks)
    assert len({(chunk.start_char, chunk.end_char) for chunk in chunks}) == len(chunks)
    assert len({chunk.text for chunk in chunks}) == len(chunks)
    ends = [chunk.end_char for chunk in chunks]
    assert ends == sorted(ends)
    assert len(set(ends)) == len(ends)
    for sample in ("| 城市001 | 0001 |", "| 城市050 | 0050 |", "| 城市100 | 0100 |"):
        assert any(sample in chunk.text for chunk in chunks)
