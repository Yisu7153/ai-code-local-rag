from __future__ import annotations

import io
import logging
from collections.abc import Iterator

import pytest

from local_rag.logging_config import NOISY_LOGGERS, configure_logging


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    handlers = root.handlers[:]
    level = root.level
    noisy_levels = {name: logging.getLogger(name).level for name in NOISY_LOGGERS}
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    for name, old_level in noisy_levels.items():
        logging.getLogger(name).setLevel(old_level)


def test_default_level_is_warning_and_writes_to_stream() -> None:
    stream = io.StringIO()
    configure_logging(verbose=False, stream=stream)
    logger = logging.getLogger("local_rag.test")

    logger.debug("debug-detail")
    logger.warning("公开警告")

    output = stream.getvalue()
    assert "debug-detail" not in output
    assert "公开警告" in output
    assert logging.getLogger().level == logging.WARNING


def test_verbose_enables_debug() -> None:
    stream = io.StringIO()
    configure_logging(verbose=True, stream=stream)
    logger = logging.getLogger("local_rag.test")

    logger.debug("详细调试信息")

    assert "详细调试信息" in stream.getvalue()
    assert logging.getLogger().level == logging.DEBUG


def test_repeated_configuration_does_not_duplicate_handlers() -> None:
    stream = io.StringIO()
    configure_logging(verbose=False, stream=stream)
    configure_logging(verbose=False, stream=stream)

    logging.getLogger("local_rag.test").warning("只出现一次")

    assert stream.getvalue().count("只出现一次") == 1


def test_noisy_loggers_are_capped_at_warning_even_in_verbose_mode() -> None:
    stream = io.StringIO()
    configure_logging(verbose=True, stream=stream)

    for name in NOISY_LOGGERS:
        assert logging.getLogger(name).level == logging.WARNING

    logging.getLogger("httpx").debug("不发出的第三方调试日志")
    assert "第三方调试日志" not in stream.getvalue()


def test_configuring_does_not_emit_anything(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(verbose=True)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
