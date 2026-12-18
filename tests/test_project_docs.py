"""项目元数据与文档一致性检查。"""

from __future__ import annotations

import tomllib
from pathlib import Path

from local_rag import __version__
from local_rag.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_package_version_matches_pyproject_and_changelog() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    assert metadata["project"]["version"] == __version__
    assert f"## [{__version__}]" in changelog


def test_all_config_variables_are_documented() -> None:
    env_names = {name.upper() for name in Settings.model_fields}
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    example_keys = {
        line.split("=", 1)[0].strip()
        for line in env_example.splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
    }

    assert env_names - example_keys == set()
    assert example_keys - env_names == set()
    assert [name for name in sorted(env_names) if f"`{name}`" not in readme] == []
