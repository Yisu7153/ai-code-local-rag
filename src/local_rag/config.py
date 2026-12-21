"""应用配置：读取 .env 与环境变量，并转换为友好的中文错误。"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError

PLACEHOLDER_API_KEY = "your-api-key-here"


class Settings(BaseSettings):
    """全部运行配置。启动时校验类型与范围；密钥只在 ask 时要求填写。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_model: str = ""
    llm_timeout_seconds: int = Field(default=60, ge=1, le=600)
    llm_max_retries: int = Field(default=2, ge=0, le=10)

    # Embedding
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_revision: str | None = None
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    embedding_normalize: bool = True
    embedding_download_timeout_seconds: int = Field(default=60, ge=1, le=600)
    embedding_max_retries: int = Field(default=2, ge=0, le=10)
    embedding_local_files_only: bool = False
    hf_home: str | None = None
    hf_endpoint: str | None = None

    # 切分与检索
    chunk_size: int = Field(default=500, ge=50, le=10000)
    chunk_overlap: int = Field(default=80, ge=0)
    top_k: int = Field(default=8, ge=1, le=50)
    max_chunks_per_doc: int = Field(default=0, ge=0, le=50)
    min_similarity: float = Field(default=0.3, ge=0.0, le=1.0)
    structured_qa_enabled: bool = True
    section_expansion_max_chunks: int = Field(default=20, ge=0, le=100)
    prompts_dir: Path = Path("prompts")

    # 加载与索引
    max_file_size_mb: int = Field(default=10, ge=1, le=1024)
    index_dir: Path = Path(".rag/index")

    @field_validator("llm_api_key", "llm_model", mode="before")
    @classmethod
    def _strip_required_text(cls, value: object) -> object:
        if value is None:
            return ""
        return value.strip() if isinstance(value, str) else value

    @field_validator("llm_base_url", "hf_endpoint", "hf_home", "embedding_revision", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @field_validator("llm_base_url", "hf_endpoint")
    @classmethod
    def _validate_http_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("必须是 http:// 或 https:// 开头的有效地址")
        return value

    @field_validator("embedding_model", mode="before")
    @classmethod
    def _validate_embedding_model(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("不能为空")
        return value

    @field_validator("prompts_dir", "index_dir", mode="before")
    @classmethod
    def _non_empty_path(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("不能为空")
        return value

    @model_validator(mode="after")
    def _check_overlap(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        return self

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def require_llm(self) -> None:
        """仅在真正调用 LLM 前检查必填项。"""
        missing: list[str] = []
        if not self.llm_api_key or self.llm_api_key == PLACEHOLDER_API_KEY:
            missing.append("LLM_API_KEY")
        if not self.llm_model:
            missing.append("LLM_MODEL")
        if missing:
            names = "、".join(missing)
            raise ConfigError(
                f"执行 ask 需要配置 {names}。请复制 .env.example 为 .env 并填写后重试。"
            )

    def hf_environment(self) -> dict[str, str]:
        """需要在导入 huggingface_hub / sentence_transformers 之前设置的环境变量。"""
        env = {
            "HF_HUB_DOWNLOAD_TIMEOUT": str(self.embedding_download_timeout_seconds),
            "HF_HUB_ETAG_TIMEOUT": str(self.embedding_download_timeout_seconds),
        }
        if self.hf_home:
            env["HF_HOME"] = self.hf_home
        if self.hf_endpoint:
            env["HF_ENDPOINT"] = self.hf_endpoint
        return env


_ENV_NAMES = {name: name.upper() for name in Settings.model_fields}


def _friendly_message(error: dict[str, object]) -> str:
    kind = str(error.get("type", ""))
    ctx = error.get("ctx") or {}
    message = str(error.get("msg", ""))
    if message.startswith("Value error, "):
        message = message[len("Value error, ") :]
    if kind == "greater_than_equal":
        return f"必须大于等于 {ctx.get('ge')}"
    if kind == "less_than_equal":
        return f"必须小于等于 {ctx.get('le')}"
    if kind in {"int_parsing", "int_type"}:
        return "必须是整数"
    if kind in {"float_parsing", "float_type"}:
        return "必须是数字"
    if kind in {"bool_parsing", "bool_type"}:
        return "必须是 true 或 false"
    if kind == "string_type":
        return "必须是字符串"
    if kind == "missing":
        return "不能为空"
    return message


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors():
        loc = error.get("loc") or ()
        field = str(loc[0]) if loc else ""
        message = _friendly_message(error)
        env_name = _ENV_NAMES.get(field)
        parts.append(f"{env_name}：{message}" if env_name else message)
    unique = list(dict.fromkeys(parts))
    return "配置校验失败：" + "；".join(unique)


def load_settings(
    env_file: str | Path | None = ".env",
    **overrides: object,
) -> Settings:
    """加载配置，并把 pydantic 校验错误转成 ConfigError。"""
    try:
        return Settings(_env_file=env_file, **overrides)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from None
