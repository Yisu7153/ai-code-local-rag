from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from huggingface_hub.errors import HFValidationError

from local_rag.config import Settings
from local_rag.embeddings import DEFAULT_QUERY_PREFIX, SentenceTransformerEmbedder
from local_rag.errors import EmbeddingError

MODEL_NAME = "BAAI/bge-small-zh-v1.5"


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


class FakeModel:
    def __init__(
        self,
        dim: int = 4,
        error: BaseException | None = None,
        dtype: np.dtype[Any] = np.float64,
    ) -> None:
        self.dim = dim
        self.error = error
        self.dtype = dtype
        self.calls: list[dict[str, Any]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append({"texts": list(texts), "kwargs": kwargs})
        if self.error is not None:
            raise self.error
        rows = []
        for index, text in enumerate(texts):
            row = [float(len(text)), float(index + 1), 1.0, 2.0]
            if self.dim <= len(row):
                row = row[: self.dim]
            else:
                row = row + [0.0] * (self.dim - len(row))
            rows.append(row)
        return np.asarray(rows, dtype=self.dtype)


class FakeLoader:
    def __init__(self, model: FakeModel | None = None, *, cache_miss: bool = False) -> None:
        self.model = model or FakeModel()
        self.cache_miss = cache_miss
        self.calls: list[tuple[str, bool]] = []

    def __call__(self, name: str, *, local_files_only: bool) -> FakeModel:
        self.calls.append((name, local_files_only))
        if self.cache_miss and local_files_only and name == MODEL_NAME:
            raise OSError("not in cache")
        return self.model


def _failing_downloader(name: str) -> str:
    raise AssertionError("不应触发下载")


def test_model_is_loaded_lazily_and_reused() -> None:
    model = FakeModel()
    loader = FakeLoader(model)
    embedder = SentenceTransformerEmbedder(
        _settings(),
        model_loader=loader,
        downloader=_failing_downloader,
        environ={},
    )

    assert loader.calls == []

    vectors = embedder.embed_documents(["a", "bb"])

    assert loader.calls == [(MODEL_NAME, True)]
    assert vectors.shape == (2, 4)
    assert vectors.dtype == np.float32
    assert vectors.flags["C_CONTIGUOUS"]

    embedder.embed_documents(["ccc"])
    assert len(loader.calls) == 1
    kwargs = model.calls[0]["kwargs"]
    assert kwargs["batch_size"] == 32
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True


def test_cache_miss_downloads_then_loads_local_snapshot() -> None:
    model = FakeModel()
    loader = FakeLoader(model, cache_miss=True)
    downloads: list[str] = []

    def downloader(name: str) -> str:
        downloads.append(name)
        return "snapshots/demo"

    embedder = SentenceTransformerEmbedder(
        _settings(),
        model_loader=loader,
        downloader=downloader,
        environ={},
    )

    vectors = embedder.embed_documents(["内容"])

    assert downloads == [MODEL_NAME]
    assert loader.calls == [(MODEL_NAME, True), ("snapshots/demo", True)]
    assert vectors.shape == (1, 4)


def test_local_files_only_missing_model_fails_without_download() -> None:
    loader = FakeLoader(cache_miss=True)
    downloads: list[str] = []

    def downloader(name: str) -> str:
        downloads.append(name)
        raise AssertionError("不应联网")

    embedder = SentenceTransformerEmbedder(
        _settings(embedding_local_files_only=True),
        model_loader=loader,
        downloader=downloader,
        environ={},
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_documents(["内容"])

    message = str(exc_info.value)
    assert "EMBEDDING_LOCAL_FILES_ONLY" in message
    assert "EMBEDDING_MODEL" in message
    assert downloads == []


def test_network_errors_are_retried_then_succeed() -> None:
    loader = FakeLoader(FakeModel(), cache_miss=True)
    attempts: list[str] = []
    sleeps: list[float] = []

    def downloader(name: str) -> str:
        attempts.append(name)
        if len(attempts) < 3:
            raise ConnectionError("network down")
        return "snapshots/ok"

    embedder = SentenceTransformerEmbedder(
        _settings(embedding_max_retries=2),
        model_loader=loader,
        downloader=downloader,
        sleep=sleeps.append,
        environ={},
    )

    vectors = embedder.embed_documents(["内容"])

    assert vectors.shape == (1, 4)
    assert len(attempts) == 3
    assert len(sleeps) == 2
    assert sleeps == sorted(sleeps)


def test_retries_exhausted_reports_retry_count_and_mirror_hint() -> None:
    loader = FakeLoader(FakeModel(), cache_miss=True)
    attempts: list[str] = []
    sleeps: list[float] = []

    def downloader(name: str) -> str:
        attempts.append(name)
        raise TimeoutError("timed out")

    embedder = SentenceTransformerEmbedder(
        _settings(embedding_max_retries=2),
        model_loader=loader,
        downloader=downloader,
        sleep=sleeps.append,
        environ={},
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_documents(["内容"])

    message = str(exc_info.value)
    assert "已重试 2 次" in message
    assert "HF_ENDPOINT" in message
    assert len(attempts) == 3
    assert len(sleeps) == 2


def test_model_not_found_is_not_retried() -> None:
    loader = FakeLoader(FakeModel(), cache_miss=True)
    attempts: list[str] = []
    sleeps: list[float] = []

    def downloader(name: str) -> str:
        attempts.append(name)
        raise HFValidationError("invalid repo id")

    embedder = SentenceTransformerEmbedder(
        _settings(embedding_max_retries=3),
        model_loader=loader,
        downloader=downloader,
        sleep=sleeps.append,
        environ={},
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_documents(["内容"])

    message = str(exc_info.value)
    assert "模型不存在" in message
    assert "EMBEDDING_MODEL" in message
    assert "HF_ENDPOINT" in message
    assert len(attempts) == 1
    assert sleeps == []


def test_other_download_error_is_not_retried() -> None:
    loader = FakeLoader(FakeModel(), cache_miss=True)
    attempts: list[str] = []
    sleeps: list[float] = []

    def downloader(name: str) -> str:
        attempts.append(name)
        raise ValueError("unexpected response")

    embedder = SentenceTransformerEmbedder(
        _settings(embedding_max_retries=3),
        model_loader=loader,
        downloader=downloader,
        sleep=sleeps.append,
        environ={},
    )

    with pytest.raises(EmbeddingError, match="下载模型失败"):
        embedder.embed_documents(["内容"])

    assert len(attempts) == 1
    assert sleeps == []


def test_hf_environment_is_applied_before_model_loading() -> None:
    environ: dict[str, str] = {}
    seen_by_loader: list[dict[str, str]] = []

    def loader(name: str, *, local_files_only: bool) -> FakeModel:
        seen_by_loader.append(dict(environ))
        return FakeModel()

    embedder = SentenceTransformerEmbedder(
        _settings(
            hf_home="D:/hf-cache",
            hf_endpoint="https://hf-mirror.com",
            embedding_download_timeout_seconds=15,
        ),
        model_loader=loader,
        downloader=_failing_downloader,
        environ=environ,
    )

    assert environ["HF_HOME"] == "D:/hf-cache"
    assert environ["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert environ["HF_HUB_DOWNLOAD_TIMEOUT"] == "15"
    assert environ["HF_HUB_ETAG_TIMEOUT"] == "15"

    embedder.embed_documents(["内容"])

    assert seen_by_loader == [dict(environ)]


def test_existing_local_directory_skips_download(tmp_path: Path) -> None:
    model_dir = tmp_path / "my-model"
    model_dir.mkdir()
    model = FakeModel(dim=3)
    loader = FakeLoader(model)

    embedder = SentenceTransformerEmbedder(
        _settings(embedding_model=str(model_dir)),
        model_loader=loader,
        downloader=_failing_downloader,
        environ={},
    )

    vectors = embedder.embed_documents(["文本"])

    assert loader.calls == [(str(model_dir), True)]
    assert vectors.shape == (1, 3)


def test_normalization_switch_and_batch_size_are_passed_through() -> None:
    model = FakeModel()
    loader = FakeLoader(model)
    embedder = SentenceTransformerEmbedder(
        _settings(embedding_normalize=False, embedding_batch_size=8),
        model_loader=loader,
        downloader=_failing_downloader,
        environ={},
    )

    embedder.embed_documents(["一", "二", "三"])

    kwargs = model.calls[0]["kwargs"]
    assert kwargs["normalize_embeddings"] is False
    assert kwargs["batch_size"] == 8
    assert model.calls[0]["texts"] == ["一", "二", "三"]


def test_query_gets_bge_chinese_prefix_and_returns_1d_float32() -> None:
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(
        _settings(),
        model_loader=FakeLoader(model),
        downloader=_failing_downloader,
        environ={},
    )

    vector = embedder.embed_query("什么是 RAG？")

    assert model.calls[0]["texts"] == [DEFAULT_QUERY_PREFIX + "什么是 RAG？"]
    assert vector.shape == (4,)
    assert vector.dtype == np.float32
    assert vector.flags["C_CONTIGUOUS"]


def test_non_bge_chinese_model_gets_no_query_prefix() -> None:
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(
        _settings(embedding_model="sentence-transformers/all-MiniLM-L6-v2"),
        model_loader=FakeLoader(model),
        downloader=_failing_downloader,
        environ={},
    )

    embedder.embed_query("question")

    assert model.calls[0]["texts"] == ["question"]


def test_out_of_memory_during_encode_is_explained() -> None:
    model = FakeModel(error=RuntimeError("CUDA out of memory"))
    embedder = SentenceTransformerEmbedder(
        _settings(embedding_batch_size=16),
        model_loader=FakeLoader(model),
        downloader=_failing_downloader,
        environ={},
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_documents(["内容"])

    message = str(exc_info.value)
    assert "内存不足" in message
    assert "EMBEDDING_BATCH_SIZE" in message


def test_model_load_failure_after_download_is_reported() -> None:
    def broken_loader(name: str, *, local_files_only: bool) -> FakeModel:
        if local_files_only and name == MODEL_NAME:
            raise OSError("not cached")
        raise ValueError("corrupt weights")

    embedder = SentenceTransformerEmbedder(
        _settings(),
        model_loader=broken_loader,
        downloader=lambda name: "snapshots/broken",
        environ={},
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_documents(["内容"])

    message = str(exc_info.value)
    assert "加载 embedding 模型失败" in message
    assert "缓存可能损坏" in message


def test_default_downloader_passes_revision_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_snapshot_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        return "snapshots/pinned"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    loader = FakeLoader(FakeModel(), cache_miss=True)
    embedder = SentenceTransformerEmbedder(
        _settings(embedding_revision="commit-abc123", embedding_download_timeout_seconds=15),
        model_loader=loader,
        environ={},
    )

    embedder.embed_documents(["内容"])

    assert calls == [{"repo_id": MODEL_NAME, "revision": "commit-abc123", "etag_timeout": 15}]
    assert loader.calls[-1] == ("snapshots/pinned", True)


def test_empty_document_list_does_not_load_model() -> None:
    loader = FakeLoader()
    embedder = SentenceTransformerEmbedder(
        _settings(),
        model_loader=loader,
        downloader=_failing_downloader,
        environ={},
    )

    vectors = embedder.embed_documents([])

    assert vectors.shape == (0, 0)
    assert vectors.dtype == np.float32
    assert loader.calls == []
