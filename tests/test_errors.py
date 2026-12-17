from __future__ import annotations

import pytest

from local_rag.errors import (
    ConfigError,
    DocumentError,
    EmbeddingError,
    LLMAuthError,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMQuotaError,
    LLMTimeoutError,
    RAGError,
    VectorStoreError,
)


@pytest.mark.parametrize(
    ("error_cls", "exit_code", "error_type"),
    [
        (RAGError, 1, "internal"),
        (ConfigError, 3, "config"),
        (DocumentError, 4, "document"),
        (EmbeddingError, 5, "embedding"),
        (VectorStoreError, 6, "vector_store"),
        (LLMError, 7, "llm"),
        (LLMAuthError, 7, "llm_auth"),
        (LLMQuotaError, 7, "llm_quota"),
        (LLMModelNotFoundError, 7, "llm_model_not_found"),
        (LLMTimeoutError, 7, "llm_timeout"),
        (LLMConnectionError, 7, "llm_connection"),
    ],
)
def test_error_metadata(error_cls: type[RAGError], exit_code: int, error_type: str) -> None:
    error = error_cls("自定义信息")

    assert error.exit_code == exit_code
    assert error.error_type == error_type
    assert error.message == "自定义信息"
    assert str(error) == "自定义信息"


def test_default_message_is_used() -> None:
    assert str(ConfigError()) == ConfigError.default_message


def test_llm_errors_are_llm_error_subclasses() -> None:
    assert issubclass(LLMAuthError, LLMError)
    assert issubclass(LLMQuotaError, LLMError)
    assert issubclass(LLMModelNotFoundError, LLMError)
    assert issubclass(LLMTimeoutError, LLMError)
    assert issubclass(LLMConnectionError, LLMError)
