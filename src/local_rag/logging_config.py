"""统一日志配置：所有日志只写 stderr。"""

from __future__ import annotations

import logging
import sys
from typing import TextIO

NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "sentence_transformers",
    "huggingface_hub",
    "faiss",
)


class _StderrHandler(logging.StreamHandler):
    """标记由本模块安装的 handler，便于重复配置时替换而非累加。"""


def configure_logging(verbose: bool = False, stream: TextIO | None = None) -> None:
    """配置根 logger。默认 WARNING，verbose 时 DEBUG。"""
    level = logging.DEBUG if verbose else logging.WARNING
    root = logging.getLogger()

    for handler in list(root.handlers):
        if isinstance(handler, _StderrHandler):
            root.removeHandler(handler)

    target = stream if stream is not None else sys.stderr
    handler = _StderrHandler(target)
    handler.setLevel(level)
    fmt = "%(levelname)s %(name)s: %(message)s"
    if verbose:
        fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    handler.setFormatter(logging.Formatter(fmt))

    root.addHandler(handler)
    root.setLevel(level)

    # 第三方库在 DEBUG 模式下会非常嘈杂，统一压到 WARNING。
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
