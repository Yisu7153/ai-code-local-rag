"""文本清洗与带重叠的字符切分。"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence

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


def _split_clean_text(
    text: str, *, chunk_size: int, chunk_overlap: int
) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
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

        spans.append((start, end, text[start:end]))
        if reached_end or end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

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
        spans = _split_clean_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not spans:
            logger.debug("文档 %s 清洗后没有有效文本，跳过切分", document.source)
            continue
        for chunk_index, (start, end, text) in enumerate(spans):
            chunks.append(
                Chunk(
                    id=_chunk_id(document.source, start, end, text),
                    source=document.source,
                    chunk_index=chunk_index,
                    start_char=start,
                    end_char=end,
                    text=text,
                )
            )
    logger.debug("共生成 %d 个片段", len(chunks))
    return chunks
