from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from local_rag import llm as llm_module
from local_rag.config import Settings
from local_rag.errors import (
    ConfigError,
    LLMAuthError,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMQuotaError,
    LLMTimeoutError,
)
from local_rag.llm import LLMClient, OpenAICompatibleLLM

SECRET = "sk-secret-value"


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"llm_api_key": SECRET, "llm_model": "test-model"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _response(content: Any) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class FakeCompletions:
    def __init__(self, response: Any = None, error: BaseException | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, response: Any = None, error: BaseException | None = None) -> None:
        self.completions = FakeCompletions(response=response, error=error)
        self.chat = SimpleNamespace(completions=self.completions)


def _request() -> httpx2.Request:
    return httpx2.Request("POST", "https://llm.example.test/v1/chat/completions")


def _status_error(cls: type[APIStatusError], status: int, body: Any = None) -> APIStatusError:
    response = httpx2.Response(status, request=_request())
    return cls("upstream error", response=response, body=body)


def _quota_error() -> RateLimitError:
    return _status_error(
        RateLimitError,
        429,
        body={"error": {"code": "insufficient_quota", "message": "quota exceeded"}},
    )


def test_llm_client_is_abstract() -> None:
    with pytest.raises(TypeError):
        LLMClient()  # type: ignore[abstract]


def test_generate_sends_system_and_user_messages_and_strips_answer() -> None:
    client = FakeClient(response=_response("  答案 [1] \n"))
    llm = OpenAICompatibleLLM(_settings(), client=client)

    answer = llm.generate("系统提示", "用户问题")

    assert answer == "答案 [1]"
    assert client.completions.calls == [
        {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "系统提示"},
                {"role": "user", "content": "用户问题"},
            ],
        }
    ]


def test_list_content_parts_are_joined() -> None:
    client = FakeClient(response=_response([SimpleNamespace(text="第一段"), {"text": "第二段"}]))
    llm = OpenAICompatibleLLM(_settings(), client=client)

    assert llm.generate("s", "u") == "第一段第二段"


@pytest.mark.parametrize(
    "response",
    [_response(None), _response("   "), SimpleNamespace(choices=[]), SimpleNamespace()],
)
def test_empty_answer_raises_llm_error(response: Any) -> None:
    llm = OpenAICompatibleLLM(_settings(), client=FakeClient(response=response))

    with pytest.raises(LLMError) as exc_info:
        llm.generate("s", "u")

    assert "空" in str(exc_info.value)


def test_openai_client_receives_timeout_retries_and_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_openai(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return FakeClient(response=_response("ok"))

    monkeypatch.setattr(llm_module, "OpenAI", fake_openai)

    OpenAICompatibleLLM(
        _settings(
            llm_base_url="https://api.example.test/v1",
            llm_timeout_seconds=30,
            llm_max_retries=4,
        )
    )
    OpenAICompatibleLLM(_settings())

    assert captured[0] == {
        "api_key": SECRET,
        "timeout": 30,
        "max_retries": 4,
        "base_url": "https://api.example.test/v1",
    }
    assert captured[1] == {"api_key": SECRET, "timeout": 60, "max_retries": 2}


def test_missing_credentials_raise_config_error_before_creating_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_openai(**kwargs: Any) -> Any:
        raise AssertionError("缺少配置时不应创建 SDK 客户端")

    monkeypatch.setattr(llm_module, "OpenAI", fail_openai)

    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        OpenAICompatibleLLM(_settings(llm_api_key=""))
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        OpenAICompatibleLLM(_settings(llm_model=""))


@pytest.mark.parametrize(
    ("error_factory", "expected_cls", "expected_text"),
    [
        (
            lambda: _status_error(AuthenticationError, 401),
            LLMAuthError,
            "LLM_API_KEY",
        ),
        (
            lambda: _status_error(PermissionDeniedError, 403),
            LLMAuthError,
            "LLM_API_KEY",
        ),
        (
            lambda: _status_error(APIStatusError, 402),
            LLMQuotaError,
            "402",
        ),
        (
            _quota_error,
            LLMQuotaError,
            "额度不足",
        ),
        (
            lambda: _status_error(RateLimitError, 429),
            LLMError,
            "过于频繁",
        ),
        (
            lambda: _status_error(NotFoundError, 404),
            LLMModelNotFoundError,
            "LLM_MODEL",
        ),
        (
            lambda: _status_error(BadRequestError, 400),
            LLMError,
            "HTTP 400",
        ),
        (
            lambda: APITimeoutError(request=_request()),
            LLMTimeoutError,
            "LLM_TIMEOUT_SECONDS",
        ),
        (
            lambda: APIConnectionError(request=_request()),
            LLMConnectionError,
            "LLM_BASE_URL",
        ),
    ],
)
def test_sdk_errors_are_mapped_without_outer_retries(
    error_factory: Any,
    expected_cls: type[LLMError],
    expected_text: str,
) -> None:
    client = FakeClient(error=error_factory())
    llm = OpenAICompatibleLLM(_settings(llm_timeout_seconds=60), client=client)

    with pytest.raises(expected_cls) as exc_info:
        llm.generate("s", "u")

    assert expected_text in str(exc_info.value)
    assert exc_info.value.exit_code == 7
    assert len(client.completions.calls) == 1


def test_rate_limit_without_quota_code_is_not_quota_error() -> None:
    client = FakeClient(error=_status_error(RateLimitError, 429))
    llm = OpenAICompatibleLLM(_settings(), client=client)

    with pytest.raises(LLMError) as exc_info:
        llm.generate("s", "u")

    assert not isinstance(exc_info.value, LLMQuotaError)


def test_unknown_error_does_not_leak_details() -> None:
    client = FakeClient(error=RuntimeError("internal detail sk-secret-value"))
    llm = OpenAICompatibleLLM(_settings(), client=client)

    with pytest.raises(LLMError) as exc_info:
        llm.generate("s", "u")

    message = str(exc_info.value)
    assert SECRET not in message
    assert "internal detail" not in message


def test_api_key_is_not_logged_at_debug(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient(response=_response("ok"))
    llm = OpenAICompatibleLLM(_settings(), client=client)
    caplog.set_level(logging.DEBUG, logger="local_rag.llm")

    llm.generate("s", "u")

    assert SECRET not in caplog.text
