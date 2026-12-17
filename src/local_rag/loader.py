"""递归加载 TXT / Markdown 文档，处理二进制、编码、权限与大小限制。"""

from __future__ import annotations

import codecs
import errno
import hashlib
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from charset_normalizer import from_bytes

from .errors import DocumentError
from .models import Document, FileFingerprint, LoadResult, SkippedFile

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown"})
_BINARY_SAMPLE_SIZE = 8192
_CONTROL_RATIO_LIMIT = 0.30
_BOM_DECODERS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


class _SkipFile(Exception):
    """单个文件不可用；由调用方转为 SkippedFile。"""


def _normalize_source(path: Path, cwd: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    try:
        resolved = resolved.relative_to(cwd)
    except ValueError:
        pass
    return resolved.as_posix()


def _read_error_reason(exc: OSError) -> str:
    winerror = getattr(exc, "winerror", None)
    if winerror in (32, 33):
        return "文件被占用"
    if isinstance(exc, PermissionError) or getattr(exc, "errno", None) in (
        errno.EACCES,
        errno.EPERM,
    ):
        return "无权限访问"
    return f"读取失败：{exc.strerror or exc}"


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} 字节"


def _is_binary(data: bytes) -> bool:
    sample = data[:_BINARY_SAMPLE_SIZE]
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    control = sum(
        1 for byte in sample if (byte < 32 and byte not in (9, 10, 12, 13)) or byte == 127
    )
    return control / len(sample) > _CONTROL_RATIO_LIMIT


def _decode_bytes(data: bytes) -> str:
    if not data:
        return ""
    for bom, encoding in _BOM_DECODERS:
        if data.startswith(bom):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError as exc:
                raise _SkipFile("无法识别文本编码") from exc
    if _is_binary(data):
        raise _SkipFile("疑似二进制文件")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        best = from_bytes(data).best()
    except Exception as exc:  # charset-normalizer 对极端输入可能抛异常
        raise _SkipFile("无法识别文本编码") from exc
    if best is None:
        raise _SkipFile("无法识别文本编码")
    try:
        return str(best)
    except (UnicodeError, LookupError) as exc:
        raise _SkipFile("无法识别文本编码") from exc


def _read_bytes(path: Path) -> bytes:
    return path.read_bytes()


def _load_file(path: Path, source: str, max_file_size_bytes: int) -> Document:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise _SkipFile("不支持的文件类型（仅支持 .txt、.md、.markdown）")
    try:
        stat = path.stat()
    except OSError as exc:
        raise _SkipFile(_read_error_reason(exc)) from exc
    if stat.st_size > max_file_size_bytes:
        raise _SkipFile(
            f"文件大小 {_format_size(stat.st_size)} 超过上限 {_format_size(max_file_size_bytes)}"
        )
    try:
        data = _read_bytes(path)
    except OSError as exc:
        raise _SkipFile(_read_error_reason(exc)) from exc
    if len(data) > max_file_size_bytes:
        raise _SkipFile(
            f"文件大小 {_format_size(len(data))} 超过上限 {_format_size(max_file_size_bytes)}"
        )
    text = _decode_bytes(data)
    fingerprint = FileFingerprint(
        source=source,
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
        mtime_ns=stat.st_mtime_ns,
    )
    logger.debug("已加载 %s（%s）", source, _format_size(len(data)))
    return Document(source=source, text=text, fingerprint=fingerprint)


def _collect_dir(
    dir_path: Path,
    files: dict[str, Path],
    result: LoadResult,
    cwd: Path,
) -> None:
    root = dir_path.resolve()
    top_failed = False

    def on_error(exc: OSError) -> None:
        nonlocal top_failed
        raw_name = getattr(exc, "filename", None)
        bad = Path(raw_name) if raw_name else root
        try:
            bad_resolved = bad.resolve()
        except OSError:
            bad_resolved = bad
        if bad_resolved == root:
            top_failed = True
        result.skipped.append(
            SkippedFile(_normalize_source(bad_resolved, cwd), _read_error_reason(exc))
        )

    for current, dirnames, filenames in os.walk(root, onerror=on_error, followlinks=False):
        dirnames.sort()
        filenames.sort()
        current_path = Path(current)
        for filename in filenames:
            candidate = current_path / filename
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                resolved = candidate.resolve()
            except OSError:
                resolved = candidate.absolute()
            files[_normalize_source(resolved, cwd)] = resolved

    if not top_failed:
        root_source = _normalize_source(root, cwd)
        if root_source not in result.scanned_dirs:
            result.scanned_dirs.append(root_source)


def load_paths(
    paths: Sequence[str | Path],
    *,
    max_file_size_bytes: int,
) -> LoadResult:
    """加载一个或多个文件/目录。不可用文件记入 skipped；输入路径不存在则报错。"""
    if max_file_size_bytes <= 0:
        raise ValueError("max_file_size_bytes 必须大于 0")

    cwd = Path.cwd().resolve()
    result = LoadResult()
    files: dict[str, Path] = {}

    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise DocumentError(f"路径不存在：{raw}")
        if path.is_dir():
            _collect_dir(path, files, result, cwd)
        elif path.is_file():
            files[_normalize_source(path, cwd)] = path.resolve()
        else:
            result.skipped.append(SkippedFile(_normalize_source(path, cwd), "不是普通文件或目录"))

    for source in sorted(files):
        try:
            document = _load_file(files[source], source, max_file_size_bytes)
        except _SkipFile as exc:
            reason = str(exc)
            logger.warning("跳过 %s：%s", source, reason)
            result.skipped.append(SkippedFile(source, reason))
        else:
            result.documents.append(document)

    result.scanned_dirs.sort()
    return result
