from __future__ import annotations

import codecs
import errno
import hashlib
import os
from pathlib import Path

import pytest

from local_rag import loader as loader_module
from local_rag.errors import DocumentError
from local_rag.loader import load_paths

MAX_SIZE = 1024 * 1024


class _NoMatch:
    def best(self) -> None:
        return None


class _LockedError(OSError):
    winerror = 32


def _write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(encoding))
    return path


def test_loads_txt_and_markdown_recursively_in_sorted_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "b.md", "# 标题\n内容")
    _write(tmp_path / "sub" / "a.txt", "纯文本")
    _write(tmp_path / "sub" / "c.markdown", "markdown")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    result = load_paths(["sub", "b.md"], max_file_size_bytes=MAX_SIZE)

    assert [doc.source for doc in result.documents] == ["b.md", "sub/a.txt", "sub/c.markdown"]
    assert [doc.text for doc in result.documents] == ["# 标题\n内容", "纯文本", "markdown"]
    assert result.skipped == []
    assert result.scanned_dirs == ["sub"]


def test_fingerprint_contains_hash_size_and_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    data = "增量判断".encode()
    path = tmp_path / "doc.txt"
    path.write_bytes(data)

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)
    fingerprint = result.documents[0].fingerprint

    assert fingerprint.source == "doc.txt"
    assert fingerprint.sha256 == hashlib.sha256(data).hexdigest()
    assert fingerprint.size == len(data)
    assert fingerprint.mtime_ns == path.stat().st_mtime_ns


def test_hash_is_stable_and_changes_with_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path / "doc.txt", "第一版")

    first = load_paths([path], max_file_size_bytes=MAX_SIZE).documents[0].fingerprint.sha256
    path.write_text("第二版", encoding="utf-8")
    second = load_paths([path], max_file_size_bytes=MAX_SIZE).documents[0].fingerprint.sha256
    path.write_text("第一版", encoding="utf-8")
    third = load_paths([path], max_file_size_bytes=MAX_SIZE).documents[0].fingerprint.sha256

    assert first == third
    assert first != second


def test_utf8_bom_is_stripped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "bom.txt"
    path.write_bytes(codecs.BOM_UTF8 + "中文内容".encode())

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)

    assert result.documents[0].text == "中文内容"


def test_utf16_bom_is_decoded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "utf16.txt"
    path.write_bytes("UTF-16 文本".encode("utf-16"))

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)

    assert result.documents[0].text == "UTF-16 文本"


def test_gbk_is_detected_as_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    text = "这是一个使用国标编码保存的中文文档，用来测试编码探测是否能正确识别。" * 4
    path = _write(tmp_path / "gbk.txt", text, encoding="gbk")

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)

    assert result.documents[0].text == text
    assert result.skipped == []


def test_binary_file_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "fake.txt"
    path.write_bytes(b"MZ\x90\x00\x03\x00\x00\x00binary")

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)

    assert result.documents == []
    assert result.skipped[0].path == "fake.txt"
    assert "二进制" in result.skipped[0].reason


def test_empty_file_loads_as_empty_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "empty.md"
    path.write_bytes(b"")

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)

    assert result.skipped == []
    assert result.documents[0].text == ""
    assert result.documents[0].fingerprint.size == 0


def test_oversized_file_is_skipped_without_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path / "big.txt", "x" * 100)

    def fail_read(self: Path) -> bytes:
        raise AssertionError("超限文件不应被读取")

    monkeypatch.setattr(Path, "read_bytes", fail_read)

    result = load_paths([path], max_file_size_bytes=10)

    assert result.documents == []
    assert "超过上限" in result.skipped[0].reason


def test_permission_error_is_skipped_and_batch_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "denied.txt", "无法读取")
    _write(tmp_path / "ok.txt", "正常内容")
    real_read = Path.read_bytes

    def fake_read(self: Path) -> bytes:
        if self.name == "denied.txt":
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read)

    result = load_paths([tmp_path], max_file_size_bytes=MAX_SIZE)

    assert [doc.source for doc in result.documents] == ["ok.txt"]
    skipped = {item.path: item.reason for item in result.skipped}
    assert skipped["denied.txt"] == "无权限访问"


def test_locked_file_is_reported_as_busy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path / "locked.txt", "内容")

    def fake_read(self: Path) -> bytes:
        raise _LockedError(errno.EACCES, "sharing violation", str(self))

    monkeypatch.setattr(Path, "read_bytes", fake_read)

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)

    assert result.documents == []
    assert result.skipped[0].reason == "文件被占用"


def test_unrecognized_encoding_is_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "mystery.txt"
    path.write_bytes(b"plain bytes without a usable encoding \xff\xfe")
    monkeypatch.setattr(loader_module, "from_bytes", lambda data: _NoMatch())

    result = load_paths([path], max_file_size_bytes=MAX_SIZE)

    assert result.documents == []
    assert "编码" in result.skipped[0].reason


def test_unsupported_explicit_file_is_skipped_but_ignored_in_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pdf = _write(tmp_path / "doc.pdf", "not really a pdf")
    _write(tmp_path / "ok.txt", "ok")

    explicit = load_paths([pdf], max_file_size_bytes=MAX_SIZE)
    scanned = load_paths([tmp_path], max_file_size_bytes=MAX_SIZE)

    assert "不支持" in explicit.skipped[0].reason
    assert [doc.source for doc in scanned.documents] == ["ok.txt"]
    assert scanned.skipped == []


def test_missing_input_path_raises_document_error(tmp_path: Path) -> None:
    with pytest.raises(DocumentError, match="路径不存在"):
        load_paths([tmp_path / "missing.txt"], max_file_size_bytes=MAX_SIZE)


def test_empty_directory_returns_empty_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()

    result = load_paths([empty], max_file_size_bytes=MAX_SIZE)

    assert result.documents == []
    assert result.skipped == []
    assert result.scanned_dirs == ["empty"]


def test_overlapping_inputs_are_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = _write(tmp_path / "doc.txt", "内容")

    result = load_paths([path, path, tmp_path], max_file_size_bytes=MAX_SIZE)

    assert [doc.source for doc in result.documents] == ["doc.txt"]


def test_unreadable_directory_is_reported_and_excluded_from_scan_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    denied = tmp_path / "denied"
    denied.mkdir()

    def fake_walk(root: str, onerror=None, followlinks: bool = False):
        error = PermissionError(errno.EACCES, "Permission denied", root)
        if onerror is not None:
            onerror(error)
        return
        yield  # pragma: no cover

    monkeypatch.setattr(os, "walk", fake_walk)

    result = load_paths([denied], max_file_size_bytes=MAX_SIZE)

    assert result.documents == []
    assert result.scanned_dirs == []
    assert result.skipped[0].reason == "无权限访问"
