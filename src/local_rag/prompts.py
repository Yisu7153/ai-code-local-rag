"""外置提示词模板的加载、校验与渲染。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from string import Template

from .errors import ConfigError

REQUIRED_PLACEHOLDERS = frozenset({"context", "question"})
SYSTEM_FILE = "system.md"
USER_FILE = "rag_user.md"


def _validate_user_template(template_text: str) -> None:
    try:
        identifiers = Template(template_text).get_identifiers()
    except ValueError as exc:
        raise ConfigError(
            f"提示词模板 {USER_FILE} 的占位符语法无效：{exc}。"
            "字面 $ 请写成 $$，变量请写成 $context / $question。"
        ) from exc
    names = set(identifiers)
    missing = sorted(REQUIRED_PLACEHOLDERS - names)
    unknown = sorted(names - REQUIRED_PLACEHOLDERS)
    if missing:
        raise ConfigError(
            f"提示词模板 {USER_FILE} 缺少占位符：{', '.join('$' + name for name in missing)}。"
            "需要同时包含 $context 和 $question。"
        )
    if unknown:
        raise ConfigError(
            f"提示词模板 {USER_FILE} 包含未知占位符："
            f"{', '.join('$' + name for name in unknown)}。只允许 $context 和 $question。"
        )
    try:
        Template(template_text).substitute(context="", question="")
    except (KeyError, ValueError) as exc:
        raise ConfigError(
            f"提示词模板 {USER_FILE} 的占位符语法无效：{exc}。"
            "字面 $ 请写成 $$，变量请写成 $context / $question。"
        ) from exc


@dataclass(frozen=True, slots=True)
class PromptTemplates:
    system: str
    user_template: str

    def __post_init__(self) -> None:
        if not self.system.strip():
            raise ConfigError(f"提示词模板 {SYSTEM_FILE} 不能为空。")
        _validate_user_template(self.user_template)

    def render(self, *, context: str, question: str) -> tuple[str, str]:
        try:
            user = Template(self.user_template).substitute(context=context, question=question)
        except (KeyError, ValueError) as exc:
            raise ConfigError(f"渲染提示词模板 {USER_FILE} 失败：{exc}") from exc
        return self.system, user


def _read_template(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(
            f"无法读取提示词模板 {path}：{exc}。"
            "请检查 PROMPTS_DIR 是否包含 system.md 和 rag_user.md。"
        ) from exc


def load_prompts(prompts_dir: Path | str) -> PromptTemplates:
    directory = Path(prompts_dir)
    system = _read_template(directory / SYSTEM_FILE)
    user = _read_template(directory / USER_FILE)
    return PromptTemplates(system=system.strip(), user_template=user)
