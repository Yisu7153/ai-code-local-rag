"""本地向量模型封装：懒加载、HF 缓存优先、下载重试与归一化开关。"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, MutableMapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import Settings
from .errors import EmbeddingError

logger = logging.getLogger(__name__)

DEFAULT_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

ModelLoader = Callable[..., Any]
Downloader = Callable[[str], str]


class Embedder(Protocol):
    """RAG 流程依赖的向量化接口。"""

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _default_model_loader(model_name_or_path: str, *, local_files_only: bool) -> Any:
    # 延迟导入：确保 HF_* 环境变量在此之前已经写入，同时避免无谓加载 torch。
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name_or_path, local_files_only=local_files_only)


def _make_default_downloader(timeout_seconds: float, revision: str | None) -> Downloader:
    def download(repo_id: str) -> str:
        from huggingface_hub import snapshot_download

        return str(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                etag_timeout=timeout_seconds,
            )
        )

    return download


def _error_text(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or exc.__class__.__name__


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _classify_download_error(exc: BaseException) -> str:
    """把下载异常归为 network（可重试）、model（模型不可用）或 other。"""
    try:
        from huggingface_hub import errors as hf_errors
    except Exception:  # pragma: no cover - 依赖缺失时退回通用分类
        hf_errors = None

    if hf_errors is not None:
        model_errors = tuple(
            cls
            for cls in (
                getattr(hf_errors, "RepositoryNotFoundError", None),
                getattr(hf_errors, "GatedRepoError", None),
                getattr(hf_errors, "RevisionNotFoundError", None),
                getattr(hf_errors, "HFValidationError", None),
                getattr(hf_errors, "DisabledRepoError", None),
            )
            if isinstance(cls, type)
        )
        if model_errors and isinstance(exc, model_errors):
            return "model"
        hub_http = getattr(hf_errors, "HfHubHTTPError", None)
        if isinstance(hub_http, type) and isinstance(exc, hub_http):
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            if status in (408, 429) or (isinstance(status, int) and status >= 500):
                return "network"
            return "other"

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return "network"
    try:
        import httpx

        if isinstance(exc, httpx.TransportError):
            return "network"
    except ImportError:  # pragma: no cover
        pass
    return "other"


class SentenceTransformerEmbedder:
    """使用 sentence-transformers 在本地生成向量。"""

    def __init__(
        self,
        settings: Settings,
        *,
        model_loader: ModelLoader | None = None,
        downloader: Downloader | None = None,
        sleep: Callable[[float], None] | None = None,
        environ: MutableMapping[str, str] | None = None,
    ) -> None:
        self._settings = settings
        self._model_loader = model_loader or _default_model_loader
        self._downloader = downloader or _make_default_downloader(
            settings.embedding_download_timeout_seconds,
            settings.embedding_revision,
        )
        self._sleep = sleep or time.sleep
        self._environ = environ if environ is not None else os.environ
        self._model: Any = None
        self._apply_hf_environment()

    def _apply_hf_environment(self) -> None:
        for key, value in self._settings.hf_environment().items():
            self._environ[key] = value

    def _query_prefix(self) -> str:
        name = self._settings.embedding_model.lower()
        if "bge" in name and ("zh" in name or "chinese" in name):
            return DEFAULT_QUERY_PREFIX
        return ""

    def _load_from_path(self, path: str | Path, display_name: str) -> Any:
        try:
            return self._model_loader(str(path), local_files_only=True)
        except Exception as exc:
            if _is_oom(exc):
                raise EmbeddingError(
                    "加载 embedding 模型时内存不足。请关闭其他占用内存的程序，"
                    "或改用更小的 EMBEDDING_MODEL 后重试。"
                ) from exc
            raise EmbeddingError(
                f"加载 embedding 模型失败（{display_name}）：{_error_text(exc)}。"
                "缓存可能损坏，请清理缓存或检查网络后重试。"
            ) from exc

    def _download_model(self) -> str:
        model_name = self._settings.embedding_model
        retries = self._settings.embedding_max_retries
        attempts = retries + 1

        for attempt in range(attempts):
            try:
                return self._downloader(model_name)
            except Exception as exc:
                kind = _classify_download_error(exc)
                if kind == "model":
                    raise EmbeddingError(
                        f"模型不存在或无法访问：{model_name}。请检查 EMBEDDING_MODEL；"
                        "国内网络可设置 HF_ENDPOINT=https://hf-mirror.com 使用镜像。"
                    ) from exc
                if kind != "network":
                    raise EmbeddingError(
                        f"下载模型失败（{model_name}）：{_error_text(exc)}。"
                        "请检查网络、代理或 HF_ENDPOINT 镜像配置。"
                    ) from exc
                if attempt >= attempts - 1:
                    raise EmbeddingError(
                        f"下载模型失败（已重试 {retries} 次）：{_error_text(exc)}。"
                        "请检查网络或代理；可设置 HF_ENDPOINT=https://hf-mirror.com 使用镜像。"
                    ) from exc
                delay = min(0.5 * (2**attempt), 8.0)
                logger.warning(
                    "下载模型失败（第 %d/%d 次）：%s；%.1f 秒后重试",
                    attempt + 1,
                    attempts,
                    _error_text(exc),
                    delay,
                )
                self._sleep(delay)

        raise EmbeddingError("下载模型失败：未知原因。请检查网络或 HF_ENDPOINT 镜像配置。")

    def _load_model(self) -> Any:
        settings = self._settings
        model_name = settings.embedding_model

        local_candidate = Path(model_name).expanduser()
        if local_candidate.is_dir():
            return self._load_from_path(local_candidate, model_name)

        try:
            return self._model_loader(model_name, local_files_only=True)
        except Exception as cache_error:
            logger.debug("本地缓存未命中或加载失败：%s", _error_text(cache_error))
            if settings.embedding_local_files_only:
                raise EmbeddingError(
                    f"本地缓存中没有可用模型 {model_name!r}，且已开启 "
                    "EMBEDDING_LOCAL_FILES_ONLY。请关闭该开关联网下载，"
                    "或把 EMBEDDING_MODEL 指向本地模型目录。"
                ) from cache_error

        downloaded_path = self._download_model()
        return self._load_from_path(downloaded_path, model_name)

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._apply_hf_environment()
            self._model = self._load_model()
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self._ensure_model()
        try:
            encoded = model.encode(
                texts,
                batch_size=self._settings.embedding_batch_size,
                normalize_embeddings=self._settings.embedding_normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            if _is_oom(exc):
                raise EmbeddingError(
                    "生成向量时内存不足。请调小 EMBEDDING_BATCH_SIZE"
                    f"（当前 {self._settings.embedding_batch_size}）或 CHUNK_SIZE 后重试。"
                ) from exc
            raise EmbeddingError(f"文本向量化失败：{_error_text(exc)}") from exc

        try:
            vectors = np.asarray(encoded, dtype=np.float32)
        except Exception as exc:
            raise EmbeddingError(f"向量模型返回了无法转换的结果：{_error_text(exc)}") from exc
        if vectors.ndim == 1 and len(texts) == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise EmbeddingError(
                f"向量模型返回的形状不符合预期：期望 {len(texts)} 条向量，实际为 {vectors.shape}"
            )
        return np.ascontiguousarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return self._encode([str(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        prefix = self._query_prefix()
        vectors = self._encode([f"{prefix}{text}"])
        return np.ascontiguousarray(vectors[0], dtype=np.float32)
