"""大模型客户端抽象与 OpenAI 兼容实现。"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

from .config import Settings
from .errors import (
    LLMAuthError,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMQuotaError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """RAG 流程依赖的大模型接口；本地 LLM 适配器可继承此类。"""

    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        """根据 system / user 两段消息返回回答文本。"""


def _error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if code is None:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                code = error.get("code")
    return str(code) if code is not None else ""


def _translate_error(exc: BaseException, timeout_seconds: int) -> LLMError:
    if isinstance(exc, RateLimitError):
        if _error_code(exc) == "insufficient_quota":
            return LLMQuotaError(
                "账户额度不足（HTTP 429 / insufficient_quota）。请检查服务商账户余额或配额。"
            )
        return LLMError("请求过于频繁（HTTP 429），请稍后重试。")
    if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
        status = getattr(exc, "status_code", "401/403")
        return LLMAuthError(
            f"API 密钥无效或没有权限（HTTP {status}）。请检查 .env 中的 LLM_API_KEY。"
        )
    if isinstance(exc, NotFoundError):
        return LLMModelNotFoundError(
            "模型或接口地址不存在（HTTP 404）。请检查 LLM_MODEL 与 LLM_BASE_URL。"
        )
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        if status == 402:
            return LLMQuotaError("账户额度不足（HTTP 402）。请检查服务商账户余额或配额。")
        if status == 429:
            return LLMError("请求过于频繁（HTTP 429），请稍后重试。")
        if status in (401, 403):
            return LLMAuthError(
                f"API 密钥无效或没有权限（HTTP {status}）。请检查 .env 中的 LLM_API_KEY。"
            )
        if status == 404:
            return LLMModelNotFoundError(
                "模型或接口地址不存在（HTTP 404）。请检查 LLM_MODEL 与 LLM_BASE_URL。"
            )
        return LLMError(
            f"大模型接口返回错误（HTTP {status}）。请稍后重试，或检查 LLM_BASE_URL 与 LLM_MODEL。"
        )
    if isinstance(exc, APITimeoutError):
        return LLMTimeoutError(
            f"调用大模型超时（{timeout_seconds} 秒）。可调大 LLM_TIMEOUT_SECONDS 后重试。"
        )
    if isinstance(exc, APIConnectionError):
        return LLMConnectionError("无法连接大模型服务。请检查网络与 LLM_BASE_URL。")
    return LLMError("调用大模型失败。请检查配置后重试；使用 --verbose 查看调试日志。")


def _extract_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise LLMError("大模型返回了空结果（没有 choices）。")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            text = getattr(part, "text", None)
            if isinstance(text, str):
                parts.append(text)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts).strip()
    return str(content).strip()


class OpenAICompatibleLLM(LLMClient):
    """通过 openai SDK 调用任意 OpenAI 兼容的聊天补全接口。"""

    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        settings.require_llm()
        self._model = settings.llm_model
        self._timeout_seconds = settings.llm_timeout_seconds
        if client is not None:
            self._client = client
            return

        init_kwargs: dict[str, Any] = {
            "api_key": settings.llm_api_key,
            "timeout": settings.llm_timeout_seconds,
            "max_retries": settings.llm_max_retries,
        }
        if settings.llm_base_url is not None:
            init_kwargs["base_url"] = settings.llm_base_url
        self._client = OpenAI(**init_kwargs)

    def generate(self, system: str, user: str) -> str:
        logger.debug(
            "调用 LLM：model=%s，system=%d 字，user=%d 字",
            self._model,
            len(system),
            len(user),
        )
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except Exception as exc:
            translated = _translate_error(exc, self._timeout_seconds)
            logger.debug("LLM 调用失败：%s -> %s", type(exc).__name__, translated.error_type)
            raise translated from exc

        answer = _extract_text(response)
        if not answer:
            raise LLMError("大模型返回了空回答，请重试或更换 LLM_MODEL。")
        return answer
