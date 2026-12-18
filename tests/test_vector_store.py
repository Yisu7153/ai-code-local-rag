from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from local_rag import vector_store as store_module
from local_rag.errors import VectorStoreError
from local_rag.models import Chunk, Document, FileFingerprint
from local_rag.vector_store import (
    CHUNKS_FILE,
    DOCUMENTS_FILE,
    INDEX_FILE,
    MANIFEST_FILE,
    VECTORS_FILE,
    DocumentUpdate,
    FaissVectorStore,
    StoredDocument,
)


def _update(
    source: str,
    sha: str,
    chunks: list[tuple[str, str]],
    vectors: list[list[float]] | None,
    *,
    mtime_ns: int = 100,
) -> DocumentUpdate:
    chunk_objects = [
        Chunk(
            id=chunk_id,
            source=source,
            chunk_index=index,
            start_char=0,
            end_char=len(text),
            text=text,
        )
        for index, (chunk_id, text) in enumerate(chunks)
    ]
    text = "".join(item[1] for item in chunks)
    fingerprint = FileFingerprint(
        source=source, sha256=sha, size=len(text.encode()), mtime_ns=mtime_ns
    )
    document = Document(source=source, text=text, fingerprint=fingerprint)
    vector_array = (
        np.asarray(vectors, dtype=np.float32) if vectors is not None else np.empty((0, 0))
    )
    return DocumentUpdate(document=document, chunks=chunk_objects, vectors=vector_array)


def _new_store(
    directory: Path,
    *,
    model: str = "model-a",
    normalize: bool = True,
) -> FaissVectorStore:
    return FaissVectorStore(directory, embedding_model=model, normalize_vectors=normalize)


def _two_doc_store(directory: Path) -> FaissVectorStore:
    store = _new_store(directory)
    store.apply_changes(
        [
            _update("a.txt", "sha-a", [("a-0", "alpha"), ("a-1", "beta")], [[1, 0], [0.6, 0.8]]),
            _update("b.txt", "sha-b", [("b-0", "gamma")], [[0, 1]]),
        ]
    )
    return store


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_add_search_persist_and_roundtrip(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _two_doc_store(index_dir)

    results = store.search(np.array([1.0, 0.0]), top_k=10)

    assert [item.chunk.id for item in results] == ["a-0", "a-1", "b-0"]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.6)
    assert results[2].score == pytest.approx(0.0)

    manifest = FaissVectorStore.read_manifest(index_dir)
    assert manifest is not None
    assert manifest.dimension == 2
    assert manifest.chunk_count == 3
    assert manifest.document_count == 2
    assert manifest.embedding_model == "model-a"
    assert manifest.normalize_vectors is True

    reloaded = _new_store(index_dir)
    assert reloaded.existing_documents()["a.txt"] == StoredDocument(
        source="a.txt",
        sha256="sha-a",
        size=len(b"alphabeta"),
        mtime_ns=100,
        chunk_ids=("a-0", "a-1"),
    )
    again = reloaded.search(np.array([1.0, 0.0]), top_k=3)
    assert [item.chunk.id for item in again] == ["a-0", "a-1", "b-0"]
    assert [item.score for item in again] == pytest.approx([item.score for item in results])


def test_store_uses_raw_vectors_and_respects_normalize_flag(tmp_path: Path) -> None:
    store = _new_store(tmp_path / "cosine", normalize=True)
    store.apply_changes(
        [
            _update("a", "sha", [("x", "x")], [[2.0, 0.0]]),
            _update("b", "sha", [("y", "y")], [[2.0, 0.0]]),
        ]
    )
    score = store.search(np.array([1.0, 0.0]), top_k=1)[0].score
    assert score == pytest.approx(2.0)

    dot_store = _new_store(tmp_path / "dot", normalize=False)
    dot_store.apply_changes(
        [
            _update("big", "sha", [("big-0", "big")], [[10.0, 0.0]]),
            _update("small", "sha", [("small-0", "small")], [[1.0, 0.0]]),
        ]
    )
    results = dot_store.search(np.array([1.0, 0.0]), top_k=2)
    assert [item.chunk.id for item in results] == ["big-0", "small-0"]
    assert results[0].score == pytest.approx(10.0)
    assert FaissVectorStore.read_manifest(tmp_path / "dot").normalize_vectors is False


def test_without_index_is_empty(tmp_path: Path) -> None:
    store = _new_store(tmp_path / "missing")

    assert FaissVectorStore.read_manifest(tmp_path / "missing") is None
    assert store.existing_documents() == {}
    assert store.search(np.array([1.0, 0.0]), top_k=3) == []


def test_noop_changes_do_not_rewrite_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _two_doc_store(tmp_path / "index")

    def fail_replace(src: object, dst: object) -> None:
        raise AssertionError("无变化时不应写文件")

    monkeypatch.setattr(store_module.os, "replace", fail_replace)

    first = store.apply_changes([])
    second = store.apply_changes([], deleted_sources=["not-indexed.txt"])

    assert first.changed is False
    assert second.changed is False
    assert first.total_chunks == 3


def test_incremental_add_preserves_existing_documents(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _new_store(index_dir)
    first = store.apply_changes([_update("a.txt", "sha-a", [("a-0", "alpha")], [[1, 0]])])
    assert first.chunks_added == 1

    second = store.apply_changes([_update("b.txt", "sha-b", [("b-0", "beta")], [[0, 1]])])

    assert second == type(second)(changed=True, chunks_added=1, chunks_removed=0, total_chunks=2)
    reloaded = _new_store(index_dir)
    assert set(reloaded.existing_documents()) == {"a.txt", "b.txt"}
    assert {item.chunk.id for item in reloaded.search(np.array([1.0, 1.0]), top_k=5)} == {
        "a-0",
        "b-0",
    }


def test_update_replaces_only_that_document_chunks(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _two_doc_store(index_dir)

    result = store.apply_changes(
        [_update("a.txt", "sha-a2", [("a-new", "new content")], [[0, 1]], mtime_ns=200)]
    )

    assert result.changed is True
    assert result.chunks_added == 1
    assert result.chunks_removed == 2
    assert result.total_chunks == 2

    reloaded = _new_store(index_dir)
    documents = reloaded.existing_documents()
    assert documents["a.txt"].sha256 == "sha-a2"
    assert documents["a.txt"].chunk_ids == ("a-new",)
    assert documents["b.txt"].chunk_ids == ("b-0",)
    assert {item.chunk.id for item in reloaded.search(np.array([1.0, 0.0]), top_k=5)} == {
        "a-new",
        "b-0",
    }
    chunk_ids = [item.chunk.id for item in reloaded.search(np.array([0.0, 1.0]), top_k=5)]
    assert "a-0" not in chunk_ids
    assert "a-1" not in chunk_ids


def test_delete_removes_document_and_its_chunks(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _two_doc_store(index_dir)

    result = store.apply_changes([], deleted_sources=["b.txt"])

    assert result.changed is True
    assert result.chunks_removed == 1
    assert result.total_chunks == 2
    reloaded = _new_store(index_dir)
    assert set(reloaded.existing_documents()) == {"a.txt"}
    assert {item.chunk.id for item in reloaded.search(np.array([1.0, 1.0]), top_k=5)} == {
        "a-0",
        "a-1",
    }


def test_updating_document_to_empty_removes_chunks_and_index(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _new_store(index_dir)
    store.apply_changes([_update("a.txt", "sha-a", [("a-0", "alpha")], [[1, 0]])])

    result = store.apply_changes([_update("a.txt", "sha-empty", [], None)])

    assert result.chunks_removed == 1
    assert result.total_chunks == 0
    assert not (index_dir / INDEX_FILE).exists()
    reloaded = _new_store(index_dir)
    assert reloaded.existing_documents()["a.txt"].chunk_ids == ()
    assert reloaded.existing_documents()["a.txt"].sha256 == "sha-empty"
    assert reloaded.search(np.array([1.0, 0.0]), top_k=2) == []
    manifest = FaissVectorStore.read_manifest(index_dir)
    assert manifest is not None
    assert manifest.chunk_count == 0
    assert manifest.dimension == 0

    result = reloaded.apply_changes([_update("b.txt", "sha-b", [("b-0", "beta")], [[1, 0, 0]])])
    assert result.total_chunks == 1
    assert reloaded.search(np.array([1.0, 0.0, 0.0]), top_k=1)[0].chunk.id == "b-0"


def test_rebuild_replaces_index_and_recovers_from_corruption(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    _two_doc_store(index_dir)
    (index_dir / INDEX_FILE).write_bytes(b"corrupted index")
    with pytest.raises(VectorStoreError, match="--rebuild"):
        _new_store(index_dir).existing_documents()

    store = _new_store(index_dir)
    result = store.apply_changes(
        [_update("c.txt", "sha-c", [("c-0", "fresh")], [[0.7, 0.7]])], rebuild=True
    )

    assert result.changed is True
    assert result.chunks_added == 1
    assert result.chunks_removed == 3
    assert result.total_chunks == 1
    reloaded = _new_store(index_dir)
    assert set(reloaded.existing_documents()) == {"c.txt"}
    assert reloaded.search(np.array([0.7, 0.7]), top_k=1)[0].chunk.id == "c-0"


def test_clear_removes_files_and_resets(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _two_doc_store(index_dir)

    store.clear()

    for name in (INDEX_FILE, VECTORS_FILE, CHUNKS_FILE, DOCUMENTS_FILE, MANIFEST_FILE):
        assert not (index_dir / name).exists()
    assert store.existing_documents() == {}
    assert store.search(np.array([1.0, 0.0]), top_k=3) == []


def test_dimension_mismatch_on_incremental_update_keeps_old_index(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _two_doc_store(index_dir)

    with pytest.raises(VectorStoreError, match="--rebuild"):
        store.apply_changes([_update("c.txt", "sha-c", [("c-0", "other dim")], [[1, 0, 0]])])

    reloaded = _new_store(index_dir)
    assert set(reloaded.existing_documents()) == {"a.txt", "b.txt"}


def test_model_or_normalization_mismatch_requires_rebuild(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    _two_doc_store(index_dir)

    with pytest.raises(VectorStoreError, match="--rebuild"):
        _new_store(index_dir, model="model-b").existing_documents()

    with pytest.raises(VectorStoreError, match="EMBEDDING_NORMALIZE"):
        _new_store(index_dir, normalize=False).existing_documents()


def _corrupt_index(directory: Path) -> None:
    (directory / INDEX_FILE).write_bytes(b"not a faiss file")


def _remove_index(directory: Path) -> None:
    (directory / INDEX_FILE).unlink()


def _remove_chunks(directory: Path) -> None:
    (directory / CHUNKS_FILE).unlink()


def _remove_manifest(directory: Path) -> None:
    (directory / MANIFEST_FILE).unlink()


def _bad_manifest_json(directory: Path) -> None:
    (directory / MANIFEST_FILE).write_text("{broken", encoding="utf-8")


def _old_schema(directory: Path) -> None:
    data = _read_json(directory / MANIFEST_FILE)
    data["schema_version"] = 99
    _write_json(directory / MANIFEST_FILE, data)


def _wrong_chunk_count(directory: Path) -> None:
    data = _read_json(directory / MANIFEST_FILE)
    data["chunk_count"] = 99
    _write_json(directory / MANIFEST_FILE, data)


def _wrong_dimension(directory: Path) -> None:
    data = _read_json(directory / MANIFEST_FILE)
    data["dimension"] = 3
    _write_json(directory / MANIFEST_FILE, data)


def _wrong_document_count(directory: Path) -> None:
    data = _read_json(directory / MANIFEST_FILE)
    data["document_count"] = 99
    _write_json(directory / MANIFEST_FILE, data)


def _bad_vectors_shape(directory: Path) -> None:
    np.save(directory / VECTORS_FILE, np.zeros((1, 2), dtype=np.float32))


def _bad_chunk_json(directory: Path) -> None:
    (directory / CHUNKS_FILE).write_text("{not json}\n", encoding="utf-8")


def _document_references_missing_chunk(directory: Path) -> None:
    data = _read_json(directory / DOCUMENTS_FILE)
    data["a.txt"]["chunk_ids"].append("ghost")
    _write_json(directory / DOCUMENTS_FILE, data)


def _unreferenced_chunk(directory: Path) -> None:
    data = _read_json(directory / DOCUMENTS_FILE)
    data["a.txt"]["chunk_ids"] = ["a-0"]
    _write_json(directory / DOCUMENTS_FILE, data)


@pytest.mark.parametrize(
    "mutator",
    [
        _corrupt_index,
        _remove_index,
        _remove_chunks,
        _remove_manifest,
        _bad_manifest_json,
        _old_schema,
        _wrong_chunk_count,
        _wrong_dimension,
        _wrong_document_count,
        _bad_vectors_shape,
        _bad_chunk_json,
        _document_references_missing_chunk,
        _unreferenced_chunk,
    ],
)
def test_corrupted_index_reports_error_with_rebuild_hint(tmp_path: Path, mutator: Any) -> None:
    index_dir = tmp_path / "index"
    _two_doc_store(index_dir)
    mutator(index_dir)

    with pytest.raises(VectorStoreError) as exc_info:
        _new_store(index_dir).existing_documents()

    assert "ingest --rebuild" in str(exc_info.value)


def test_invalid_updates_are_rejected(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _new_store(index_dir)
    store.apply_changes([_update("a.txt", "sha", [("a-0", "a")], [[1, 0]])])

    with pytest.raises(ValueError, match="重复"):
        store.apply_changes(
            [
                _update("b.txt", "sha", [("b-0", "b")], [[1, 0]]),
                _update("b.txt", "sha", [("b-1", "b")], [[1, 0]]),
            ]
        )

    with pytest.raises(ValueError, match="同时"):
        store.apply_changes(
            [_update("b.txt", "sha", [("b-0", "b")], [[1, 0]])], deleted_sources=["b.txt"]
        )

    with pytest.raises(ValueError, match="向量数量"):
        store.apply_changes([_update("b.txt", "sha", [("b-0", "b")], [[1, 0], [0, 1]])])

    with pytest.raises(ValueError, match="非空向量"):
        bad = _update("b.txt", "sha", [], [[1, 0]])
        store.apply_changes([bad])

    with pytest.raises(ValueError, match="top_k"):
        store.search(np.array([1.0, 0.0]), top_k=0)

    with pytest.raises(VectorStoreError, match="--rebuild"):
        store.search(np.array([1.0, 0.0, 0.0]), top_k=1)

    assert set(_new_store(index_dir).existing_documents()) == {"a.txt"}


def test_heading_roundtrip_and_legacy_chunk_without_heading(tmp_path: Path) -> None:
    index_dir = tmp_path / "index"
    store = _new_store(index_dir)
    chunk = Chunk("c1", "a.md", 0, 0, 5, "alpha", heading="榜单 > 利润")
    fingerprint = FileFingerprint("a.md", "sha-a", 5, 1)
    document = Document("a.md", "alpha", fingerprint)
    store.apply_changes(
        [DocumentUpdate(document=document, chunks=[chunk], vectors=np.array([[1.0, 0.0]]))]
    )

    results = _new_store(index_dir).search(np.array([1.0, 0.0]), top_k=1)
    assert results[0].chunk.heading == "榜单 > 利润"

    chunks_path = index_dir / CHUNKS_FILE
    records = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines()]
    records[0].pop("heading")
    chunks_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )

    legacy = _new_store(index_dir).search(np.array([1.0, 0.0]), top_k=1)
    assert legacy[0].chunk.heading == ""
