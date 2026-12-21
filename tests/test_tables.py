from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_rag.errors import VectorStoreError
from local_rag.models import Document, FileFingerprint
from local_rag.tables import (
    TABLES_FILE,
    TableStore,
    extract_tables,
    infer_column_type,
    parse_number,
)


def _doc(text: str, source: str = "doc.md") -> Document:
    fingerprint = FileFingerprint(source=source, sha256="0" * 64, size=len(text), mtime_ns=0)
    return Document(source=source, text=text, fingerprint=fingerprint)


def _table_id(table) -> str:
    return table.id


def test_extract_tables_parses_heading_columns_types_and_positions() -> None:
    text = (
        "# 2026 榜单\n\n"
        "| 排名 | 公司名称 | 营业收入(百万美元) |\n"
        "|---:|---|---:|\n"
        "| 1 | 甲公司 | 1,234.5 |\n"
        "| 2 | 乙公司 | -20 |\n\n"
        "## 说明\n\n不是表格。"
    )

    tables = extract_tables(_doc(text))

    assert len(tables) == 1
    table = tables[0]
    assert table.source == "doc.md"
    assert table.table_index == 0
    assert table.heading == "2026 榜单"
    assert table.columns == ("排名", "公司名称", "营业收入(百万美元)")
    assert table.column_types == ("INTEGER", "TEXT", "REAL")
    assert table.rows == (("1", "甲公司", "1,234.5"), ("2", "乙公司", "-20"))
    assert table.row_count == 2
    assert text[table.start_char : table.end_char].startswith("| 排名 |")
    assert text[table.start_char : table.end_char].endswith("| 2 | 乙公司 | -20 |")
    assert len(table.id) == 16


def test_heading_path_includes_nested_sections() -> None:
    text = "# 总表\n\n## 明细\n\n### 广东\n\n| 城市 | 区号 |\n|---|---|\n| 广州市 | 020 |\n"

    table = extract_tables(_doc(text))[0]

    assert table.heading == "总表 > 明细 > 广东"


def test_type_inference_keeps_leading_zero_codes_and_percentages_as_text() -> None:
    text = (
        "# 区号\n\n"
        "| 城市 | 区号 | 占比 | 上年排名 |\n"
        "|---|---|---|---|\n"
        "| 北京市 | 010 | 28.2% | 1 |\n"
        "| 深圳市 | 0755 | 24.4% | 新上榜/重新上榜 |\n"
        "| 测试市 | 0 | 0% | — |\n"
    )

    table = extract_tables(_doc(text))[0]

    assert table.column_types == ("TEXT", "TEXT", "TEXT", "TEXT")
    assert parse_number("010") is None
    assert parse_number("0755") is None
    assert parse_number("1,234.5") == pytest.approx(1234.5)
    assert parse_number("-20") == -20
    assert parse_number("+155") == 155
    assert infer_column_type(["1", "2", "—"]) == "INTEGER"
    assert infer_column_type(["1", "2.5"]) == "REAL"
    assert infer_column_type(["", "—"]) == "TEXT"


def test_duplicate_headers_and_ragged_rows_are_normalized() -> None:
    text = (
        "| 项目 | 项目 | 备注 |\n"
        "| --- | --- | --- |\n"
        "| 甲 | 1 |\n"
        "| 乙 | 2 | 多 | 余 |\n"
        "|  |  |  |\n"
    )

    table = extract_tables(_doc(text))[0]

    assert table.columns == ("项目", "项目_2", "备注")
    assert table.rows == (("甲", "1", ""), ("乙", "2", "多 | 余"))


def test_escaped_pipe_and_bold_markers_are_cleaned_in_cells() -> None:
    text = "| 公司 | 说明 |\n| --- | --- |\n| **甲公司** | A \\| B |\n"

    table = extract_tables(_doc(text))[0]

    assert table.rows == (("甲公司", "A | B"),)


def test_tables_inside_code_fences_are_ignored() -> None:
    text = (
        "# 文档\n\n"
        "```markdown\n"
        "| 公司 | 营收 |\n"
        "| --- | --- |\n"
        "| 甲 | 100 |\n"
        "```\n\n"
        "| 公司 | 营收 |\n"
        "| --- | --- |\n"
        "| 乙 | 200 |\n"
    )

    tables = extract_tables(_doc(text))

    assert len(tables) == 1
    assert tables[0].rows == (("乙", "200"),)


def test_header_only_table_and_non_markdown_files_are_skipped() -> None:
    header_only = "| 公司 | 营收 |\n| --- | --- |\n"
    markdown_table = "| 公司 | 营收 |\n| --- | --- |\n| 甲 | 100 |\n"

    assert extract_tables(_doc(header_only)) == []
    assert extract_tables(_doc(markdown_table, "notes.txt")) == []


def test_multiple_tables_keep_document_order_and_unique_ids() -> None:
    text = (
        "# 文档\n\n"
        "| 指标 | 数据 |\n|---|---|\n| 合计 | 10 |\n\n"
        "## 明细\n\n"
        "| 公司 | 营收 |\n|---|---|\n| 甲 | 100 |\n"
    )

    tables = extract_tables(_doc(text))

    assert [table.table_index for table in tables] == [0, 1]
    assert [table.heading for table in tables] == ["文档", "文档 > 明细"]
    assert len({_table_id(table) for table in tables}) == 2
    again = extract_tables(_doc(text))
    assert [table.id for table in again] == [table.id for table in tables]


def test_table_store_roundtrip_and_incremental_sync(tmp_path: Path) -> None:
    source_a = _doc("# A\n\n| 公司 | 营收 |\n|---|---|\n| 甲 | 100 |\n", "docs/a.md")
    source_b = _doc("# B\n\n| 公司 | 营收 |\n|---|---|\n| 乙 | 200 |\n", "docs/b.md")
    store = TableStore(tmp_path / "index")

    first = store.apply_changes(
        {"docs/a.md": extract_tables(source_a), "docs/b.md": extract_tables(source_b)}
    )
    assert first.changed is True
    assert first.tables_added == 2
    assert first.tables_removed == 0
    assert first.total_tables == 2
    assert store.path.name == TABLES_FILE

    loaded = store.load()
    assert [table.source for table in loaded] == ["docs/a.md", "docs/b.md"]

    updated_text = "## A2\n\n| 公司 | 营收 |\n|---|---|\n| 丙 | 300 |\n| 丁 | 400 |\n"
    updated = _doc(updated_text, "docs/a.md")
    second = store.apply_changes({"docs/a.md": extract_tables(updated)})

    assert second.changed is True
    assert second.tables_added == 1
    assert second.tables_removed == 1
    assert second.total_tables == 2
    by_source = {table.source: table for table in store.load()}
    assert by_source["docs/a.md"].heading == "A2"
    assert by_source["docs/a.md"].row_count == 2
    assert by_source["docs/b.md"].rows == (("乙", "200"),)

    third = store.apply_changes({}, deleted_sources=["docs/b.md"])
    assert third.tables_removed == 1
    assert third.total_tables == 1
    assert [table.source for table in store.load()] == ["docs/a.md"]

    rebuilt = store.apply_changes({"docs/b.md": extract_tables(source_b)}, rebuild=True)
    assert rebuilt.tables_removed == 1
    assert rebuilt.total_tables == 1
    assert [table.source for table in store.load()] == ["docs/b.md"]


def test_table_store_noop_keeps_file_and_counts(tmp_path: Path) -> None:
    store = TableStore(tmp_path / "index")

    assert store.apply_changes({}).changed is False
    assert store.load() == []

    table = extract_tables(_doc("| A | B |\n|---|---|\n| 1 | 2 |\n"))[0]
    store.apply_changes({"doc.md": [table]})
    noop = store.apply_changes({})

    assert noop.changed is False
    assert noop.tables_added == 0
    assert noop.total_tables == 1
    assert store.count() == 1


def test_table_store_rejects_updating_and_deleting_same_source(tmp_path: Path) -> None:
    store = TableStore(tmp_path / "index")

    with pytest.raises(ValueError, match="同时更新和删除"):
        store.apply_changes({"doc.md": []}, deleted_sources=["doc.md"])


def test_table_store_ignores_corrupt_file_on_rebuild_but_fails_otherwise(tmp_path: Path) -> None:
    store = TableStore(tmp_path / "index")
    (tmp_path / "index").mkdir(parents=True)
    store.path.write_text("{not json", encoding="utf-8")

    with pytest.raises(VectorStoreError, match="--rebuild"):
        store.load()

    table = extract_tables(_doc("| A | B |\n|---|---|\n| 1 | 2 |\n"))[0]
    result = store.apply_changes({"doc.md": [table]}, rebuild=True)

    assert result.total_tables == 1
    assert store.count() == 1


def test_table_store_validates_schema_rows_and_duplicate_ids(tmp_path: Path) -> None:
    store = TableStore(tmp_path / "index")
    store.path.parent.mkdir(parents=True)
    payload = {
        "schema_version": 1,
        "tables": [
            {
                "id": "x",
                "source": "doc.md",
                "table_index": 0,
                "heading": "标题",
                "start_char": 0,
                "end_char": 10,
                "columns": ["A"],
                "rows": [["1"]],
                "column_types": ["INTEGER"],
            }
        ],
    }
    store.path.write_text(json.dumps(payload), encoding="utf-8")
    assert store.count() == 1

    payload["tables"].append(dict(payload["tables"][0]))
    store.path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(VectorStoreError, match="重复"):
        store.load()

    payload["tables"] = [dict(payload["tables"][0], rows=[["1", "extra"]])]
    store.path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(VectorStoreError, match="--rebuild"):
        store.load()


def test_table_store_clear_removes_file(tmp_path: Path) -> None:
    store = TableStore(tmp_path / "index")
    table = extract_tables(_doc("| A | B |\n|---|---|\n| 1 | 2 |\n"))[0]
    store.apply_changes({"doc.md": [table]})

    store.clear()

    assert not store.path.exists()
    assert store.load() == []
