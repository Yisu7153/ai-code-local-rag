from __future__ import annotations

import io
import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from local_rag import cli
from local_rag.config import Settings
from local_rag.errors import DocumentError, LLMAuthError
from local_rag.logging_config import NOISY_LOGGERS
from local_rag.models import (
    Chunk,
    Citation,
    Document,
    FileFingerprint,
    IngestReport,
    RAGAnswer,
    SkippedFile,
)
from local_rag.rag import NO_RELEVANT_CONTEXT_ANSWER
from local_rag.vector_store import DocumentUpdate, FaissVectorStore

runner = CliRunner()
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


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


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "index_dir": tmp_path / "index",
        "prompts_dir": tmp_path / "prompts",
        "llm_api_key": "sk-test",
        "llm_model": "test-model",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _default_report() -> IngestReport:
    return IngestReport(
        added=2,
        updated=1,
        unchanged=3,
        deleted=0,
        chunks_added=5,
        chunks_removed=2,
        total_chunks=10,
        skipped_files=[SkippedFile("broken.bin", "疑似二进制文件")],
    )


def _default_answer() -> RAGAnswer:
    return RAGAnswer(
        answer="答案 [1]",
        sources=[Citation(1, "docs/a.txt", 0, 0, 5, 0.91)],
        fallback=False,
        cited_indices=(1,),
    )


class FakePipeline:
    def __init__(
        self,
        *,
        report: IngestReport | None = None,
        answer: RAGAnswer | None = None,
        ingest_error: BaseException | None = None,
        ask_error: BaseException | None = None,
    ) -> None:
        self.report = report if report is not None else _default_report()
        self.answer = answer if answer is not None else _default_answer()
        self.ingest_error = ingest_error
        self.ask_error = ask_error
        self.ingest_calls: list[dict[str, Any]] = []
        self.ask_calls: list[dict[str, Any]] = []

    def ingest(
        self,
        paths: list[Path],
        *,
        rebuild: bool = False,
        progress: Any = None,
    ) -> IngestReport:
        self.ingest_calls.append({"paths": list(paths), "rebuild": rebuild, "progress": progress})
        if self.ingest_error is not None:
            raise self.ingest_error
        if progress is not None:
            progress("embed", 1, 1)
        return self.report

    def ask(self, question: str, *, top_k: int | None = None) -> RAGAnswer:
        self.ask_calls.append({"question": question, "top_k": top_k})
        if self.ask_error is not None:
            raise self.ask_error
        return self.answer


def _install(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    pipeline: FakePipeline | None = None,
) -> tuple[FakePipeline, list[bool]]:
    fake = pipeline if pipeline is not None else FakePipeline()
    build_calls: list[bool] = []

    def fake_build(settings_arg: Settings, *, need_llm: bool) -> FakePipeline:
        assert settings_arg is settings
        build_calls.append(need_llm)
        return fake

    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_pipeline", fake_build)
    return fake, build_calls


def _forbid_build(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_build(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("该命令不应组装真实 pipeline")

    monkeypatch.setattr(cli, "build_pipeline", fail_build)


def _seed_index(settings: Settings) -> None:
    store = FaissVectorStore(
        settings.index_dir,
        embedding_model=settings.embedding_model,
        normalize_vectors=settings.embedding_normalize,
    )
    fingerprint = FileFingerprint("a.txt", "sha-a", 5, 1)
    document = Document("a.txt", "alpha", fingerprint)
    chunk = Chunk("c1", "a.txt", 0, 0, 5, "alpha")
    store.apply_changes(
        [DocumentUpdate(document=document, chunks=[chunk], vectors=np.array([[1.0, 0.0]]))]
    )


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--help"], ["ingest", "ask", "status", "--verbose"]),
        (["ingest", "--help"], ["--rebuild", "--json", "示例"]),
        (["ask", "--help"], ["--top-k", "--json", "示例"]),
        (["status", "--help"], ["--json", "示例"]),
    ],
)
def test_help_lists_commands_and_options(args: list[str], expected: list[str]) -> None:
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0
    plain_output = _strip_ansi(result.output)
    for text in expected:
        assert text in plain_output


def test_strip_ansi_removes_color_sequences() -> None:
    assert _strip_ansi("\x1b[1m--json\x1b[0m 示例") == "--json 示例"


def test_ingest_human_output_does_not_require_llm_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, llm_api_key="", llm_model="")
    fake, build_calls = _install(monkeypatch, settings)
    docs = tmp_path / "docs"

    result = runner.invoke(cli.app, ["ingest", str(docs), "--rebuild"])

    assert result.exit_code == 0
    assert build_calls == [False]
    call = fake.ingest_calls[0]
    assert call["paths"] == [docs]
    assert call["rebuild"] is True
    assert call["progress"] is None
    output = result.stdout
    assert "入库完成：新增 2，更新 1，未变 3，删除 0，跳过 1" in output
    assert "片段：新增 5，移除 2，当前 10" in output
    assert "broken.bin" in output
    assert "疑似二进制文件" in output
    assert str(settings.index_dir) in output


def test_ingest_json_is_clean_and_structured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    fake, build_calls = _install(monkeypatch, settings)

    result = runner.invoke(cli.app, ["ingest", str(tmp_path / "docs"), "--json"])

    assert result.exit_code == 0
    assert build_calls == [False]
    assert fake.ingest_calls[0]["rebuild"] is False
    assert fake.ingest_calls[0]["progress"] is None
    payload = json.loads(result.stdout)
    assert payload == {
        "command": "ingest",
        "status": "ok",
        "index_dir": str(settings.index_dir),
        "files": {"added": 2, "updated": 1, "unchanged": 3, "deleted": 0, "skipped": 1},
        "chunks": {"added": 5, "removed": 2, "total": 10},
        "tables": {"added": 0, "removed": 0, "total": 0},
        "skipped_files": [{"path": "broken.bin", "reason": "疑似二进制文件"}],
    }


def test_ingest_domain_error_human_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    error = DocumentError("没有可入库的文档：bad.txt（疑似二进制文件）。")
    _install(monkeypatch, settings, FakePipeline(ingest_error=error))

    human = runner.invoke(cli.app, ["ingest", str(tmp_path / "docs")])
    assert human.exit_code == 4
    assert human.stdout == ""
    assert "错误：没有可入库的文档" in human.stderr

    as_json = runner.invoke(cli.app, ["ingest", str(tmp_path / "docs"), "--json"])
    assert as_json.exit_code == 4
    payload = json.loads(as_json.stdout)
    assert payload == {
        "command": "ingest",
        "status": "error",
        "error_type": "document",
        "message": "没有可入库的文档：bad.txt（疑似二进制文件）。",
    }


def test_ask_human_output_lists_only_cited_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    answer = RAGAnswer(
        answer="只引用第二个来源 [2]",
        sources=[
            Citation(1, "docs/a.txt", 0, 0, 5, 0.91),
            Citation(2, "docs/b.txt", 1, 10, 20, 0.82),
        ],
        fallback=False,
        cited_indices=(2,),
    )
    _install(monkeypatch, settings, FakePipeline(answer=answer))

    human = runner.invoke(cli.app, ["ask", "问题"])
    assert human.exit_code == 0
    assert "[2] docs/b.txt（片段 1，字符 10-20），相似度 0.8200" in human.stdout
    assert "docs/a.txt" not in human.stdout

    as_json = runner.invoke(cli.app, ["ask", "问题", "--json"])
    assert as_json.exit_code == 0
    payload = json.loads(as_json.stdout)
    assert [source["index"] for source in payload["sources"]] == [1, 2]
    assert [source["index"] for source in payload["cited_sources"]] == [2]


def test_ask_human_output_warns_when_model_cites_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    answer = RAGAnswer(
        answer="没有标注引用的回答",
        sources=[Citation(1, "docs/a.txt", 0, 0, 5, 0.91)],
        fallback=False,
        cited_indices=(),
    )
    _install(monkeypatch, settings, FakePipeline(answer=answer))

    human = runner.invoke(cli.app, ["ask", "问题"])
    assert human.exit_code == 0
    assert "未标注有效的引用编号" in human.stdout
    assert "参考来源：" not in human.stdout

    as_json = runner.invoke(cli.app, ["ask", "问题", "--json"])
    assert as_json.exit_code == 0
    payload = json.loads(as_json.stdout)
    assert len(payload["sources"]) == 1
    assert payload["cited_sources"] == []


def test_ask_human_output_includes_answer_and_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    fake, build_calls = _install(monkeypatch, settings)

    result = runner.invoke(cli.app, ["ask", "问题是什么？"])

    assert result.exit_code == 0
    assert build_calls == [True]
    assert fake.ask_calls == [{"question": "问题是什么？", "top_k": None}]
    output = result.stdout
    assert "答案 [1]" in output
    assert "参考来源：" in output
    assert "[1] docs/a.txt（片段 0，字符 0-5），相似度 0.9100" in output


def test_ask_json_with_top_k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    fake, _ = _install(monkeypatch, settings)

    result = runner.invoke(cli.app, ["ask", "问题", "--top-k", "2", "--json"])

    assert result.exit_code == 0
    assert fake.ask_calls == [{"question": "问题", "top_k": 2}]
    payload = json.loads(result.stdout)
    assert payload == {
        "command": "ask",
        "status": "ok",
        "question": "问题",
        "answer": "答案 [1]",
        "fallback": False,
        "mode": "rag",
        "sources": [
            {
                "index": 1,
                "source": "docs/a.txt",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 5,
                "score": 0.91,
                "heading": "",
            }
        ],
        "cited_sources": [
            {
                "index": 1,
                "source": "docs/a.txt",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 5,
                "score": 0.91,
                "heading": "",
            }
        ],
    }


def test_ask_json_reports_structured_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    answer = RAGAnswer(
        answer="共 2 条记录 [1]",
        sources=[Citation(1, "docs/rank.md", 0, 0, 20, 1.0, heading="榜单")],
        fallback=False,
        cited_indices=(1,),
        mode="structured",
    )
    _install(monkeypatch, settings, FakePipeline(answer=answer))

    result = runner.invoke(cli.app, ["ask", "榜单里有哪些公司", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["mode"] == "structured"
    assert payload["cited_sources"][0]["heading"] == "榜单"


def test_ask_fallback_human_and_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    fallback_answer = RAGAnswer(NO_RELEVANT_CONTEXT_ANSWER, [], True)
    _install(monkeypatch, settings, FakePipeline(answer=fallback_answer))

    human = runner.invoke(cli.app, ["ask", "无关问题"])
    assert human.exit_code == 0
    assert NO_RELEVANT_CONTEXT_ANSWER in human.stdout
    assert "参考来源" not in human.stdout

    as_json = runner.invoke(cli.app, ["ask", "无关问题", "--json"])
    assert as_json.exit_code == 0
    payload = json.loads(as_json.stdout)
    assert payload["fallback"] is True
    assert payload["answer"] == NO_RELEVANT_CONTEXT_ANSWER
    assert payload["sources"] == []


def test_ask_missing_key_exits_3_without_building_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, llm_api_key="", llm_model="")
    _forbid_build(monkeypatch)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    result = runner.invoke(cli.app, ["ask", "问题", "--json"])

    assert result.exit_code == 3
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert payload["error_type"] == "config"
    assert "LLM_API_KEY" in payload["message"]


def test_ask_llm_error_exits_7(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    error = LLMAuthError("API 密钥无效或没有权限（HTTP 401）。请检查 .env 中的 LLM_API_KEY。")
    _install(monkeypatch, settings, FakePipeline(ask_error=error))

    human = runner.invoke(cli.app, ["ask", "问题"])
    assert human.exit_code == 7
    assert human.stdout == ""
    assert "错误：API 密钥无效" in human.stderr

    as_json = runner.invoke(cli.app, ["ask", "问题", "--json"])
    assert as_json.exit_code == 7
    payload = json.loads(as_json.stdout)
    assert payload["error_type"] == "llm_auth"
    assert payload["message"] == error.message


def test_ask_value_error_is_usage_exit_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(tmp_path)
    _install(
        monkeypatch,
        settings,
        FakePipeline(ask_error=ValueError("top_k 必须在 1 到 50 之间。")),
    )

    result = runner.invoke(cli.app, ["ask", "问题", "--top-k", "99", "--json"])

    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    assert payload["error_type"] == "usage"
    assert payload["message"] == "top_k 必须在 1 到 50 之间。"


def test_unexpected_error_exits_1_without_leaking_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _install(monkeypatch, settings, FakePipeline(ingest_error=RuntimeError("internal boom")))

    result = runner.invoke(cli.app, ["ingest", str(tmp_path), "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["error_type"] == "internal"
    assert "internal boom" not in payload["message"]
    assert "--verbose" in payload["message"]


def test_status_without_index_does_not_build_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path, llm_api_key="", llm_model="")
    _forbid_build(monkeypatch)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    human = runner.invoke(cli.app, ["status"])
    assert human.exit_code == 0
    assert "索引不存在" in human.stdout
    assert "ingest" in human.stdout

    as_json = runner.invoke(cli.app, ["status", "--json"])
    assert as_json.exit_code == 0
    payload = json.loads(as_json.stdout)
    assert payload == {
        "command": "status",
        "status": "ok",
        "exists": False,
        "index_dir": str(settings.index_dir),
        "schema_version": None,
        "embedding_model": None,
        "dimension": None,
        "normalize_vectors": None,
        "chunk_count": None,
        "document_count": None,
        "table_count": None,
    }


def test_status_with_index_reads_manifest_without_loading_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _seed_index(settings)
    _forbid_build(monkeypatch)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    human = runner.invoke(cli.app, ["status"])
    assert human.exit_code == 0
    assert "片段数：1" in human.stdout
    assert "文档数：1" in human.stdout
    assert "向量维度：2" in human.stdout
    assert "Embedding 模型：BAAI/bge-small-zh-v1.5" in human.stdout
    assert "向量归一化：是" in human.stdout

    as_json = runner.invoke(cli.app, ["status", "--json"])
    assert as_json.exit_code == 0
    payload = json.loads(as_json.stdout)
    assert payload == {
        "command": "status",
        "status": "ok",
        "exists": True,
        "index_dir": str(settings.index_dir),
        "schema_version": 1,
        "embedding_model": "BAAI/bge-small-zh-v1.5",
        "dimension": 2,
        "normalize_vectors": True,
        "chunk_count": 1,
        "document_count": 1,
        "table_count": 0,
    }


def test_ingest_shows_progress_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    fake, _ = _install(monkeypatch, settings)
    monkeypatch.setattr(cli, "_should_show_progress", lambda: True)

    result = runner.invoke(cli.app, ["ingest", str(tmp_path / "docs")])

    assert result.exit_code == 0
    assert fake.ingest_calls[0]["progress"] is not None
    assert "入库完成" in result.stdout


def test_json_mode_keeps_stdout_clean_with_verbose_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _install(monkeypatch, settings)

    result = runner.invoke(cli.app, ["--verbose", "ingest", str(tmp_path), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"


class _RedirectedStdout:
    def __init__(self) -> None:
        self.buffer = io.BytesIO()
        self.text_parts: list[str] = []

    def isatty(self) -> bool:
        return False

    def flush(self) -> None:
        pass

    def write(self, text: str) -> None:
        self.text_parts.append(text)


class _TtyStdout:
    def __init__(self) -> None:
        self.text_parts: list[str] = []

    def isatty(self) -> bool:
        return True

    def flush(self) -> None:
        pass

    def write(self, text: str) -> None:
        self.text_parts.append(text)


def test_emit_json_writes_utf8_when_stdout_is_redirected() -> None:
    stream = _RedirectedStdout()

    cli._emit_json({"message": "中文内容"}, stream=stream)

    raw = stream.buffer.getvalue()
    assert stream.text_parts == []
    assert json.loads(raw.decode("utf-8")) == {"message": "中文内容"}
    assert "中文内容".encode() in raw


def test_emit_json_writes_text_when_stdout_is_a_tty() -> None:
    stream = _TtyStdout()

    cli._emit_json({"message": "中文内容"}, stream=stream)

    assert "".join(stream.text_parts) == '{"message": "中文内容"}\n'


def test_ask_displays_heading_metadata_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    answer = RAGAnswer(
        answer="榜单结论 [1]",
        sources=[Citation(1, "docs/f.md", 0, 0, 20, 0.9, heading="榜单 > 利润")],
        cited_indices=(1,),
    )
    _install(monkeypatch, settings, FakePipeline(answer=answer))

    human = runner.invoke(cli.app, ["ask", "问题"])
    assert human.exit_code == 0
    assert "[1] docs/f.md（片段 0，字符 0-20；标题：榜单 > 利润），相似度 0.9000" in human.stdout

    as_json = runner.invoke(cli.app, ["ask", "问题", "--json"])
    assert as_json.exit_code == 0
    payload = json.loads(as_json.stdout)
    assert payload["sources"][0]["heading"] == "榜单 > 利润"
    assert payload["cited_sources"][0]["heading"] == "榜单 > 利润"
