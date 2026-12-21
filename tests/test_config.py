from __future__ import annotations

from pathlib import Path

import pytest

from local_rag.config import Settings, load_settings
from local_rag.errors import ConfigError


def test_defaults_do_not_require_llm() -> None:
    settings = load_settings(env_file=None)

    assert settings.llm_api_key == ""
    assert settings.llm_model == ""
    assert settings.llm_base_url is None
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 80
    assert settings.top_k == 8
    assert settings.max_chunks_per_doc == 0
    assert settings.min_similarity == pytest.approx(0.3)
    assert settings.structured_qa_enabled is True
    assert settings.section_expansion_max_chunks == 20
    assert settings.embedding_model == "BAAI/bge-small-zh-v1.5"
    assert settings.embedding_normalize is True
    assert settings.index_dir == Path(".rag/index")
    assert settings.max_file_size_bytes == 10 * 1024 * 1024


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOP_K", "7")
    monkeypatch.setenv("EMBEDDING_NORMALIZE", "false")
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    monkeypatch.setenv("STRUCTURED_QA_ENABLED", "false")

    settings = load_settings(env_file=None)

    assert settings.top_k == 7
    assert settings.embedding_normalize is False
    assert settings.hf_endpoint == "https://hf-mirror.com"
    assert settings.structured_qa_enabled is False


def test_reads_dotenv_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_MODEL=demo-model\nCHUNK_SIZE=400\nCHUNK_OVERLAP=40\nTOP_K=3\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file)

    assert settings.llm_model == "demo-model"
    assert settings.chunk_size == 400
    assert settings.chunk_overlap == 40
    assert settings.top_k == 3


def test_blank_optional_values_become_none() -> None:
    settings = load_settings(
        env_file=None,
        llm_base_url="  ",
        hf_home="",
        hf_endpoint="   ",
    )

    assert settings.llm_base_url is None
    assert settings.hf_home is None
    assert settings.hf_endpoint is None


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"chunk_size": 100, "chunk_overlap": 100}, "CHUNK_OVERLAP"),
        ({"top_k": 0}, "TOP_K"),
        ({"max_chunks_per_doc": -1}, "MAX_CHUNKS_PER_DOC"),
        ({"max_chunks_per_doc": 51}, "MAX_CHUNKS_PER_DOC"),
        ({"section_expansion_max_chunks": -1}, "SECTION_EXPANSION_MAX_CHUNKS"),
        ({"section_expansion_max_chunks": 101}, "SECTION_EXPANSION_MAX_CHUNKS"),
        ({"llm_timeout_seconds": 0}, "LLM_TIMEOUT_SECONDS"),
        ({"llm_max_retries": 11}, "LLM_MAX_RETRIES"),
        ({"embedding_batch_size": 513}, "EMBEDDING_BATCH_SIZE"),
        ({"min_similarity": 1.5}, "MIN_SIMILARITY"),
        ({"llm_base_url": "ftp://example.com"}, "LLM_BASE_URL"),
        ({"hf_endpoint": "not-a-url"}, "HF_ENDPOINT"),
        ({"embedding_model": "   "}, "EMBEDDING_MODEL"),
        ({"top_k": "abc"}, "TOP_K"),
        ({"embedding_normalize": "maybe"}, "EMBEDDING_NORMALIZE"),
        ({"prompts_dir": "  "}, "PROMPTS_DIR"),
    ],
)
def test_invalid_config_reports_env_var(overrides: dict[str, object], expected: str) -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env_file=None, **overrides)

    message = str(exc_info.value)
    assert expected in message
    assert "配置校验失败" in message


def test_overlap_error_mentions_both_variables() -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env_file=None, chunk_size=200, chunk_overlap=200)

    message = str(exc_info.value)
    assert "CHUNK_OVERLAP" in message
    assert "CHUNK_SIZE" in message


def test_require_llm_lists_missing_variables() -> None:
    settings = load_settings(env_file=None)

    with pytest.raises(ConfigError) as exc_info:
        settings.require_llm()

    message = str(exc_info.value)
    assert "LLM_API_KEY" in message
    assert "LLM_MODEL" in message


def test_require_llm_rejects_placeholder_key() -> None:
    settings = load_settings(env_file=None, llm_api_key="your-api-key-here", llm_model="m")

    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        settings.require_llm()


def test_require_llm_passes_with_key_and_model() -> None:
    settings = load_settings(env_file=None, llm_api_key="sk-test", llm_model="m")

    settings.require_llm()


def test_hf_environment_contains_timeouts_and_optional_values() -> None:
    defaults = load_settings(env_file=None)
    env = defaults.hf_environment()
    assert env["HF_HUB_DOWNLOAD_TIMEOUT"] == "60"
    assert env["HF_HUB_ETAG_TIMEOUT"] == "60"
    assert "HF_HOME" not in env
    assert "HF_ENDPOINT" not in env

    custom = Settings(
        _env_file=None,
        hf_home="D:/hf-cache",
        hf_endpoint="https://hf-mirror.com",
        embedding_download_timeout_seconds=15,
    )
    env = custom.hf_environment()
    assert env["HF_HOME"] == "D:/hf-cache"
    assert env["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert env["HF_HUB_DOWNLOAD_TIMEOUT"] == "15"
