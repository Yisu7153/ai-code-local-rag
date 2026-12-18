"""文本清洗与切分：普通文本带重叠切分，Markdown 额外感知标题与表格结构。"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .models import Chunk, Document

logger = logging.getLogger(__name__)

_ZERO_WIDTH_CODEPOINTS = (
    *range(0x200B, 0x2010),
    *range(0x202A, 0x202F),
    *range(0x2060, 0x2070),
    0xFEFF,
)
_ZERO_WIDTH_RE = re.compile("[" + "".join(chr(c) for c in _ZERO_WIDTH_CODEPOINTS) + "]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_SENTENCE_BREAKS = "。！？!?；;."
_PARAGRAPH_SEP = "\n\n"
_MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_HORIZONTAL_RULE_RE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_FENCE_PREFIXES = ("```", "~~~")


@dataclass(frozen=True, slots=True)
class _MarkdownStructure:
    heading_sections: tuple[tuple[int, str], ...]
    heading_starts: tuple[int, ...]
    tables: tuple[tuple[int, int], ...]


_EMPTY_STRUCTURE = _MarkdownStructure(heading_sections=((0, ""),), heading_starts=(), tables=())


def clean_text(text: str) -> str:
    """统一换行，移除零宽字符与不可见控制字符（保留换行和制表符）。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    return _CONTROL_RE.sub("", normalized)


def _find_break(text: str, start: int, max_end: int) -> int:
    """在 [start, max_end) 内按优先级找断点；找不到则返回 max_end 硬切。"""
    n = len(text)
    if max_end >= n:
        return n
    min_end = start + max(1, (max_end - start) // 2)

    for separator in (_PARAGRAPH_SEP, "\n"):
        index = text.rfind(separator, min_end, max_end)
        if index != -1:
            return index

    sentence_candidates = [text.rfind(mark, min_end, max_end) for mark in _SENTENCE_BREAKS]
    sentence_index = max(sentence_candidates)
    if sentence_index != -1:
        return sentence_index + 1

    whitespace_candidates = (text.rfind(" ", min_end, max_end), text.rfind("\t", min_end, max_end))
    whitespace_index = max(whitespace_candidates)
    if whitespace_index != -1:
        return whitespace_index

    return max_end


def _parse_markdown_structure(text: str) -> _MarkdownStructure:
    """解析标题层级、标题起始位置与 Markdown 表格范围（忽略代码块内内容）。"""
    lines: list[tuple[int, str]] = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        content = raw.rstrip("\n")
        lines.append((offset, content))
        offset += len(raw)
    if not lines:
        return _EMPTY_STRUCTURE

    in_fence = [False] * len(lines)
    fence: str | None = None
    for index, (_, content) in enumerate(lines):
        stripped = content.lstrip()
        if fence is None:
            matched = next(
                (prefix for prefix in _FENCE_PREFIXES if stripped.startswith(prefix)), None
            )
            if matched is not None:
                fence = matched
                in_fence[index] = True
        else:
            in_fence[index] = True
            if stripped.startswith(fence):
                fence = None

    stack: list[tuple[int, str]] = []
    sections: list[tuple[int, str]] = [(0, "")]
    heading_starts: list[int] = []
    for index, (line_start, content) in enumerate(lines):
        if in_fence[index]:
            continue
        match = _HEADING_RE.match(content)
        if match is None:
            continue
        title = match.group(2).strip()
        if not title:
            continue
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        path = " > ".join(item[1] for item in stack)
        if line_start == 0:
            sections[0] = (0, path)
        else:
            sections.append((line_start, path))
        heading_starts.append(line_start)

    tables: list[tuple[int, int]] = []
    line_index = 0
    while line_index + 1 < len(lines):
        if in_fence[line_index] or in_fence[line_index + 1]:
            line_index += 1
            continue
        header_line = lines[line_index][1]
        separator_line = lines[line_index + 1][1]
        if "|" in header_line and _TABLE_SEP_RE.match(separator_line):
            table_start = lines[line_index][0]
            end_index = line_index + 2
            while end_index < len(lines):
                content = lines[end_index][1]
                if (
                    in_fence[end_index]
                    or not content.strip()
                    or "|" not in content
                    or _HEADING_RE.match(content)
                ):
                    break
                end_index += 1
            last_start, last_content = lines[end_index - 1]
            tables.append((table_start, last_start + len(last_content)))
            line_index = end_index
        else:
            line_index += 1

    return _MarkdownStructure(
        heading_sections=tuple(sections),
        heading_starts=tuple(heading_starts),
        tables=tuple(tables),
    )


def _heading_at(structure: _MarkdownStructure, position: int) -> str:
    current = ""
    for offset, path in structure.heading_sections:
        if offset > position:
            break
        current = path
    return current


def _next_offset(offsets: Sequence[int], start: int, max_end: int) -> int | None:
    for offset in offsets:
        if offset > max_end:
            break
        if offset > start:
            return offset
    return None


def _table_containing(tables: Sequence[tuple[int, int]], position: int) -> tuple[int, int] | None:
    for table_start, table_end in tables:
        if table_start <= position < table_end:
            return table_start, table_end
        if table_start > position:
            break
    return None


def _split_clean_text(
    text: str, *, chunk_size: int, chunk_overlap: int
) -> list[tuple[int, int, str, str]]:
    spans: list[tuple[int, int, str, str]] = []
    length = len(text)
    start = 0

    while start < length:
        while start < length and text[start].isspace():
            start += 1
        if start >= length:
            break

        max_end = min(start + chunk_size, length)
        reached_end = max_end >= length
        end = _find_break(text, start, max_end)
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            end = min(start + 1, length)

        spans.append((start, end, text[start:end], ""))
        if reached_end or end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

    return spans


def _is_heading_only(chunk_text: str) -> bool:
    """判断片段是否只包含 Markdown 标题或分隔线（没有可检索正文）。"""
    lines = [line.strip() for line in chunk_text.splitlines() if line.strip()]
    if not lines:
        return True
    return all(
        _HEADING_RE.match(line) is not None or _HORIZONTAL_RULE_RE.match(line) is not None
        for line in lines
    )


def _split_markdown_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    structure: _MarkdownStructure,
) -> list[tuple[int, int, str, str]]:
    """按标题边界切块；表格整体保留，超长表格按行切分并跳过重叠。"""
    spans: list[tuple[int, int, str, str]] = []
    length = len(text)
    table_starts = tuple(table_start for table_start, _ in structure.tables)
    start = 0

    while start < length:
        while start < length and text[start].isspace():
            start += 1
        if start >= length:
            break

        heading = _heading_at(structure, start)
        max_end = min(start + chunk_size, length)
        forced_next: int | None = None

        active_table = _table_containing(structure.tables, start)
        if active_table is not None:
            _, table_end = active_table
            if table_end <= max_end:
                raw_end = table_end
            else:
                cut = text.rfind("\n", start, max_end)
                raw_end = cut if cut > start else max_end
            forced_next = raw_end
        else:
            candidates: list[int] = []
            next_heading = _next_offset(structure.heading_starts, start, max_end)
            if next_heading is not None:
                candidates.append(next_heading)
            next_table = _next_offset(table_starts, start, max_end)
            if next_table is not None:
                candidates.append(next_table)
            boundary = min(candidates) if candidates else None
            if boundary is not None:
                # 当前窗口内出现下一个标题/表格起点时，直接在该边界切分；
                # 不调用 _find_break 提前断开，也不让 overlap 跨过结构边界，
                # 否则下一个片段会反复止于同一边界并退化成碎片。
                raw_end = boundary
                forced_next = boundary
            else:
                raw_end = _find_break(text, start, max_end)

        raw_end = min(raw_end, length)
        end = raw_end
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            end = min(start + 1, length)

        chunk_text = text[start:end]
        if not _is_heading_only(chunk_text):
            spans.append((start, end, chunk_text, heading))
        if raw_end >= length:
            break
        if forced_next is not None:
            next_start = forced_next
        else:
            next_start = end - chunk_overlap
        start = max(next_start, start + 1)

    return spans


def _chunk_id(source: str, start: int, end: int, text: str) -> str:
    raw = f"{source}\0{start}\0{end}\0{text}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def split_documents(
    documents: Sequence[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """清洗并切分文档。空白文档不产生片段；位置基于清洗后的文本。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")

    chunks: list[Chunk] = []
    for document in documents:
        cleaned = clean_text(document.text)
        is_markdown = Path(document.source).suffix.lower() in _MARKDOWN_SUFFIXES
        structure = _parse_markdown_structure(cleaned) if is_markdown else _EMPTY_STRUCTURE
        if structure.heading_starts or structure.tables:
            spans = _split_markdown_text(
                cleaned,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                structure=structure,
            )
        else:
            spans = _split_clean_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not spans:
            logger.debug("文档 %s 清洗后没有有效文本，跳过切分", document.source)
            continue
        for chunk_index, (start, end, text, heading) in enumerate(spans):
            chunks.append(
                Chunk(
                    id=_chunk_id(document.source, start, end, text),
                    source=document.source,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    text=text,
                    heading=heading,
                )
            )
    logger.debug("共生成 %d 个片段", len(chunks))
    return chunks
