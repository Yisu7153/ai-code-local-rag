from __future__ import annotations

import pytest

from local_rag.config import Settings

_CONFIG_ENV_VARS = [name.upper() for name in Settings.model_fields]


@pytest.fixture(autouse=True)
def _clean_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离宿主机环境变量，避免影响配置测试。"""
    for name in _CONFIG_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
