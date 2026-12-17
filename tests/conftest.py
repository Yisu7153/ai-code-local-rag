from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from local_rag.config import Settings

_CONFIG_ENV_VARS = [name.upper() for name in Settings.model_fields]


@pytest.fixture(autouse=True)
def _clean_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离宿主机环境变量，避免影响配置测试。"""
    for name in _CONFIG_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


class FakeEmbedder:
    """确定性的字符袋哈希 embedder，共享字符越多余弦相似度越高。"""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for char in text:
            if not char.isspace():
                vector[ord(char) % self.dim] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.doc_calls.append(list(texts))
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([self._vector(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        self.query_calls.append(text)
        return self._vector(text)


class FakeLLM:
    """记录提示词并返回固定答案的离线 LLM 替身。"""

    def __init__(self, answer: str = "测试回答 [1]", error: BaseException | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> Any:
        self.calls.append((system, user))
        if self.error is not None:
            raise self.error
        return self.answer
