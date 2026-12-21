"""Markdown 表格抽取、列类型推断与 ``tables.json`` 持久化。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import VectorStoreError
from .models import Document
from .splitter import clean_text

logger = logging.getLogger(__name__)

TABLE_SCHEMA_VERSION = 1
TABLES_FILE = "tables.json"
_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_FENCE_PREFIXES = ("```", "~~~")
_CELL_SPLIT_RE = re.compile(r"(?<!\\)\|")
_NUMBER_RE = re.compile(r"^[+-]?(?:0|[1-9]\d*)(?:\.\d+)?$")
_INTEGER_RE = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_MISSING_MARKERS = frozenset({"", "—", "–", "-", "--", "N/A", "n/a"})
_COLUMN_TYPES = frozenset({"TEXT", "INTEGER", "REAL"})


@dataclass(frozen=True, slots=True)
class StructuredTable:
    """从 Markdown 中抽取的一张完整表格。"""

    id: str
    source: str
    table_index: int
    heading: str
    start_char: int
    end_char: int
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    column_types: tuple[str, ...]

    @property
    def row_count(self) -> int:
        return len(self.rows)


@dataclass(frozen=True, slots=True)
class TableApplyResult:
    changed: bool
    tables_added: int
    tables_removed: int
    total_tables: int


def _format_cell(raw: str) -> str:
    cell = raw.strip().replace("\\|", "|")
    if len(cell) >= 4 and (
        (cell.startswith("**") and cell.endswith("**"))
        or (cell.startswith("__") and cell.endswith("__"))
    ):
        cell = cell[2:-2].strip()
    return cell


def _split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    return [_format_cell(part) for part in _CELL_SPLIT_RE.split(stripped)]


def _row_to_width(cells: list[str], width: int) -> tuple[str, ...]:
    if len(cells) < width:
        cells = [*cells, *([""] * (width - len(cells)))]
    elif len(cells) > width:
        extra = " | ".join(part for part in cells[width - 1 :] if part)
        cells = [*cells[: width - 1], extra]
    return tuple(cells)


def _unique_columns(raw_headers: Sequence[str]) -> tuple[str, ...]:
    seen: dict[str, int] = {}
    columns: list[str] = []
    for position, raw in enumerate(raw_headers, start=1):
        name = raw.strip() or f"列{position}"
        seen[name] = seen.get(name, 0) + 1
        columns.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return tuple(columns)


def _is_missing(value: str) -> bool:
    return value.strip() in _MISSING_MARKERS


def parse_number(value: str) -> int | float | None:
    """把单元格解析为数字；保留前导零的编号（如区号 010）不会被当作数字。"""
    text = value.strip().replace(",", "").replace(" ", "")
    if text in _MISSING_MARKERS or not _NUMBER_RE.match(text):
        return None
    if _INTEGER_RE.match(text):
        return int(text)
    return float(text)


def infer_column_type(values: Sequence[str]) -> str:
    """按整列取值推断 SQLite 列类型；含非数字或前导零编号时退回 TEXT。"""
    seen_number = False
    all_integers = True
    for value in values:
        if _is_missing(value):
            continue
        parsed = parse_number(value)
        if parsed is None:
            return "TEXT"
        seen_number = True
        if not isinstance(parsed, int):
            all_integers = False
    if not seen_number:
        return "TEXT"
    return "INTEGER" if all_integers else "REAL"


def _table_id(
    source: str,
    start: int,
    end: int,
    heading: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
) -> str:
    raw = "\0".join(
        [
            source,
            str(start),
            str(end),
            heading,
            "\x1f".join(columns),
            "\x1e".join("\x1d".join(row) for row in rows),
        ]
    ).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class _Line:
    start: int
    content: str


def _lines_with_offsets(text: str) -> list[_Line]:
    lines: list[_Line] = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        content = raw.rstrip("\n")
        lines.append(_Line(offset, content))
        offset += len(raw)
    return lines


def _fence_flags(lines: Sequence[_Line]) -> list[bool]:
    flags = [False] * len(lines)
    fence: str | None = None
    for index, line in enumerate(lines):
        stripped = line.content.lstrip()
        if fence is None:
            matched = next(
                (prefix for prefix in _FENCE_PREFIXES if stripped.startswith(prefix)), None
            )
            if matched is not None:
                fence = matched
                flags[index] = True
        else:
            flags[index] = True
            if stripped.startswith(fence):
                fence = None
    return flags


def extract_tables(document: Document) -> list[StructuredTable]:
    """从 Markdown 文档中抽取所有带表头与至少一行数据的表格。"""
    if Path(document.source).suffix.lower() not in _MARKDOWN_SUFFIXES:
        return []
    text = clean_text(document.text)
    if not text:
        return []
    lines = _lines_with_offsets(text)
    in_fence = _fence_flags(lines)
    heading_stack: list[tuple[int, str]] = []
    tables: list[StructuredTable] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        if in_fence[index]:
            index += 1
            continue
        heading_match = _HEADING_RE.match(line.content)
        if heading_match is not None:
            title = heading_match.group(2).strip()
            if title:
                level = len(heading_match.group(1))
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            index += 1
            continue
        if (
            index + 1 < len(lines)
            and not in_fence[index + 1]
            and "|" in line.content
            and _TABLE_SEP_RE.match(lines[index + 1].content)
        ):
            header_cells = _split_row(line.content)
            columns = _unique_columns(header_cells)
            row_end = index + 2
            rows: list[tuple[str, ...]] = []
            last_line = lines[index + 1]
            while row_end < len(lines):
                candidate = lines[row_end]
                if (
                    in_fence[row_end]
                    or not candidate.content.strip()
                    or "|" not in candidate.content
                    or _HEADING_RE.match(candidate.content)
                ):
                    break
                cells = _split_row(candidate.content)
                if any(cell for cell in cells):
                    rows.append(_row_to_width(cells, len(columns)))
                last_line = candidate
                row_end += 1
            if rows:
                start_char = line.start
                end_char = last_line.start + len(last_line.content)
                heading = " > ".join(item[1] for item in heading_stack)
                column_types = tuple(
                    infer_column_type([row[column] for row in rows])
                    for column in range(len(columns))
                )
                tables.append(
                    StructuredTable(
                        id=_table_id(document.source, start_char, end_char, heading, columns, rows),
                        source=document.source,
                        table_index=len(tables),
                        heading=heading,
                        start_char=start_char,
                        end_char=end_char,
                        columns=columns,
                        rows=tuple(rows),
                        column_types=column_types,
                    )
                )
            index = row_end
            continue
        index += 1

    if tables:
        logger.debug("从 %s 抽取 %d 张结构化表格", document.source, len(tables))
    return tables


def _corrupt(detail: str) -> VectorStoreError:
    return VectorStoreError(
        f"结构化表格文件损坏或不完整：{detail}。请执行 ingest --rebuild 重建索引。"
    )


def _parse_table(raw: object) -> StructuredTable:
    if not isinstance(raw, dict):
        raise ValueError("表格记录不是 JSON 对象")
    required = (
        "id",
        "source",
        "table_index",
        "heading",
        "start_char",
        "end_char",
        "columns",
        "rows",
        "column_types",
    )
    if any(key not in raw for key in required):
        raise ValueError("表格记录缺少字段")
    for key in ("id", "source", "heading"):
        if not isinstance(raw[key], str):
            raise ValueError(f"表格字段 {key} 类型无效")
    if not raw["id"] or not raw["source"]:
        raise ValueError("表格 id 和 source 不能为空")
    for key in ("table_index", "start_char", "end_char"):
        value = raw[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"表格字段 {key} 类型无效")
    columns_raw = raw["columns"]
    if (
        not isinstance(columns_raw, list)
        or not columns_raw
        or not all(isinstance(item, str) and item for item in columns_raw)
    ):
        raise ValueError("表格 columns 字段无效")
    columns = tuple(columns_raw)
    if len(set(columns)) != len(columns):
        raise ValueError("表格列名重复")
    types_raw = raw["column_types"]
    if (
        not isinstance(types_raw, list)
        or len(types_raw) != len(columns)
        or not all(isinstance(item, str) and item in _COLUMN_TYPES for item in types_raw)
    ):
        raise ValueError("表格 column_types 字段无效")
    rows_raw = raw["rows"]
    if not isinstance(rows_raw, list):
        raise ValueError("表格 rows 字段无效")
    rows: list[tuple[str, ...]] = []
    for row in rows_raw:
        if (
            not isinstance(row, list)
            or len(row) != len(columns)
            or not all(isinstance(item, str) for item in row)
        ):
            raise ValueError("表格行与列定义不一致")
        rows.append(tuple(row))
    return StructuredTable(
        id=raw["id"],
        source=raw["source"],
        table_index=raw["table_index"],
        heading=raw["heading"],
        start_char=raw["start_char"],
        end_char=raw["end_char"],
        columns=columns,
        rows=tuple(rows),
        column_types=tuple(types_raw),
    )


def _table_payload(table: StructuredTable) -> dict[str, Any]:
    return {
        "id": table.id,
        "source": table.source,
        "table_index": table.table_index,
        "heading": table.heading,
        "start_char": table.start_char,
        "end_char": table.end_char,
        "columns": list(table.columns),
        "rows": [list(row) for row in table.rows],
        "column_types": list(table.column_types),
    }


class TableStore:
    """把结构化表格保存到索引目录下的 ``tables.json``，支持按文档增量更新。"""

    def __init__(self, index_dir: Path | str) -> None:
        self._index_dir = Path(index_dir)

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    @property
    def path(self) -> Path:
        return self._index_dir / TABLES_FILE

    def load(self) -> list[StructuredTable]:
        path = self.path
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise _corrupt(f"{TABLES_FILE} 无法读取（{exc}）") from exc
        except json.JSONDecodeError as exc:
            raise _corrupt(f"{TABLES_FILE} 不是有效 JSON（{exc}）") from exc
        if not isinstance(data, dict):
            raise _corrupt("顶层不是 JSON 对象")
        if data.get("schema_version") != TABLE_SCHEMA_VERSION:
            raise _corrupt(f"不支持的 schema 版本：{data.get('schema_version')!r}")
        raw_tables = data.get("tables")
        if not isinstance(raw_tables, list):
            raise _corrupt("tables 字段无效")
        try:
            tables = [_parse_table(item) for item in raw_tables]
        except ValueError as exc:
            raise _corrupt(str(exc)) from exc
        if len({table.id for table in tables}) != len(tables):
            raise _corrupt("存在重复的表格 ID")
        return tables

    def count(self) -> int:
        return len(self.load())

    def _safe_count(self) -> int:
        try:
            return len(self.load())
        except VectorStoreError:
            return 0

    def apply_changes(
        self,
        tables_by_source: Mapping[str, Sequence[StructuredTable]],
        *,
        deleted_sources: Sequence[str] = (),
        rebuild: bool = False,
    ) -> TableApplyResult:
        updates = {source: list(tables) for source, tables in tables_by_source.items()}
        delete_list = list(dict.fromkeys(deleted_sources))
        if set(updates) & set(delete_list):
            raise ValueError("同一文档不能同时更新和删除表格")

        old_count = self._safe_count() if rebuild else 0
        old_tables = [] if rebuild else self.load()
        if not rebuild:
            old_count = len(old_tables)
        if not updates and not delete_list and not rebuild:
            return TableApplyResult(False, 0, 0, len(old_tables))
        if rebuild and not updates and old_count == 0 and not self.path.exists():
            return TableApplyResult(False, 0, 0, 0)

        removed_sources = set(updates) | set(delete_list)
        kept = [table for table in old_tables if table.source not in removed_sources]
        removed = old_count - len(kept)
        added_tables = sorted(
            (table for tables in updates.values() for table in tables),
            key=lambda table: (table.source, table.table_index),
        )
        combined = [*kept, *added_tables]
        if len({table.id for table in combined}) != len(combined):
            raise ValueError("更新后的表格 ID 存在重复")
        combined.sort(key=lambda table: (table.source, table.table_index))

        if not rebuild and not updates and not delete_list and len(combined) == len(old_tables):
            return TableApplyResult(False, 0, 0, len(old_tables))

        self._write(combined)
        logger.debug(
            "结构化表格已更新：新增 %d 张，移除 %d 张，当前 %d 张",
            len(added_tables),
            removed,
            len(combined),
        )
        return TableApplyResult(
            changed=True,
            tables_added=len(added_tables),
            tables_removed=removed,
            total_tables=len(combined),
        )

    def _write(self, tables: Sequence[StructuredTable]) -> None:
        directory = self._index_dir
        temp_path = directory / f".{TABLES_FILE}.tmp"
        payload = {
            "schema_version": TABLE_SCHEMA_VERSION,
            "tables": [_table_payload(table) for table in tables],
        }
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            os.replace(temp_path, self.path)
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            raise VectorStoreError(
                f"写入结构化表格失败：{exc}。请重新执行 ingest --rebuild 重建索引。"
            ) from exc

    def clear(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
            (self._index_dir / f".{TABLES_FILE}.tmp").unlink(missing_ok=True)
        except OSError as exc:
            raise VectorStoreError(f"清空结构化表格失败：{exc}") from exc
