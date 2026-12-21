"""命令行入口：ingest / status / ask。"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn

from .config import Settings, load_settings
from .embeddings import SentenceTransformerEmbedder
from .errors import RAGError
from .llm import OpenAICompatibleLLM
from .logging_config import configure_logging
from .models import Citation, IngestReport, RAGAnswer
from .rag import ProgressCallback, RAGPipeline
from .tables import TableStore
from .vector_store import FaissVectorStore

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="local-rag",
    help="本地 RAG 文档问答工具：把 TXT / Markdown 文档入库，再基于检索结果回答问题。",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


class CliState:
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose


def build_pipeline(settings: Settings, *, need_llm: bool) -> RAGPipeline:
    """组装真实依赖；测试中可替换此函数。"""
    embedder = SentenceTransformerEmbedder(settings)
    store = FaissVectorStore(
        settings.index_dir,
        embedding_model=settings.embedding_model,
        normalize_vectors=settings.embedding_normalize,
    )
    llm = OpenAICompatibleLLM(settings) if need_llm else None
    return RAGPipeline(settings, embedder=embedder, store=store, llm=llm)


def _should_show_progress() -> bool:
    return sys.stderr.isatty()


@contextmanager
def _progress_context(enabled: bool) -> Iterator[ProgressCallback | None]:
    if not enabled:
        yield None
        return

    console = Console(stderr=True)
    state: dict[str, Any] = {}
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
        transient=True,
    ) as progress:

        def callback(stage: str, completed: int, total: int) -> None:
            if total <= 0:
                return
            task_id = state.get("task_id")
            if task_id is None:
                label = "生成向量" if stage == "embed" else stage
                task_id = progress.add_task(label, total=total)
                state["task_id"] = task_id
            progress.update(task_id, completed=completed, total=total)

        yield callback


def _emit_json(payload: dict[str, Any], stream: Any | None = None) -> None:
    """输出单个 JSON 对象。重定向/管道时固定写 UTF-8，避免 Windows 默认编码破坏 JSON。"""
    target = stream if stream is not None else sys.stdout
    text = json.dumps(payload, ensure_ascii=False)
    if getattr(target, "isatty", lambda: False)():
        target.write(text + "\n")
        target.flush()
        return
    buffer = getattr(target, "buffer", None)
    if buffer is not None:
        target.flush()
        buffer.write((text + "\n").encode("utf-8"))
        buffer.flush()
    else:
        target.write(text + "\n")
        target.flush()


def _emit_error(command: str, json_output: bool, error_type: str, message: str) -> None:
    if json_output:
        payload = {
            "command": command,
            "status": "error",
            "error_type": error_type,
            "message": message,
        }
        _emit_json(payload)
    else:
        typer.echo(f"错误：{message}", err=True)


def _handle_errors(command: str, json_output: bool, action: Callable[[], None]) -> None:
    try:
        action()
    except RAGError as exc:
        _emit_error(command, json_output, exc.error_type, exc.message)
        raise typer.Exit(code=exc.exit_code) from None
    except ValueError as exc:
        _emit_error(command, json_output, "usage", str(exc))
        raise typer.Exit(code=2) from None
    except Exception:
        logger.debug("未预期错误", exc_info=True)
        _emit_error(
            command,
            json_output,
            "internal",
            "发生未预期的错误。请使用 --verbose 查看调试日志。",
        )
        raise typer.Exit(code=1) from None


def _print_ingest(report: IngestReport, settings: Settings) -> None:
    typer.echo(
        f"入库完成：新增 {report.added}，更新 {report.updated}，"
        f"未变 {report.unchanged}，删除 {report.deleted}，跳过 {report.skipped}"
    )
    typer.echo(
        f"片段：新增 {report.chunks_added}，移除 {report.chunks_removed}，"
        f"当前 {report.total_chunks}"
    )
    typer.echo(
        f"表格：新增 {report.tables_added}，移除 {report.tables_removed}，"
        f"当前 {report.total_tables}"
    )
    typer.echo(f"索引目录：{settings.index_dir}")
    if report.skipped_files:
        typer.echo("跳过的文件：")
        for item in report.skipped_files[:10]:
            typer.echo(f"  - {item.path}：{item.reason}")
        remaining = len(report.skipped_files) - 10
        if remaining > 0:
            typer.echo(f"  ... 另有 {remaining} 个，使用 --json 可查看完整列表")


def _ingest_payload(report: IngestReport, settings: Settings) -> dict[str, Any]:
    return {
        "command": "ingest",
        "status": "ok",
        "index_dir": str(settings.index_dir),
        "files": {
            "added": report.added,
            "updated": report.updated,
            "unchanged": report.unchanged,
            "deleted": report.deleted,
            "skipped": report.skipped,
        },
        "chunks": {
            "added": report.chunks_added,
            "removed": report.chunks_removed,
            "total": report.total_chunks,
        },
        "tables": {
            "added": report.tables_added,
            "removed": report.tables_removed,
            "total": report.total_tables,
        },
        "skipped_files": [
            {"path": item.path, "reason": item.reason} for item in report.skipped_files
        ],
    }


def _source_payload(source: Citation) -> dict[str, Any]:
    return {
        "index": source.index,
        "source": source.source,
        "chunk_index": source.chunk_index,
        "start_char": source.start_char,
        "end_char": source.end_char,
        "score": source.score,
        "heading": source.heading,
    }


def _cited_sources(answer: RAGAnswer) -> list[Citation]:
    by_index = {source.index: source for source in answer.sources}
    return [by_index[index] for index in answer.cited_indices if index in by_index]


def _ask_payload(question: str, answer: RAGAnswer) -> dict[str, Any]:
    return {
        "command": "ask",
        "status": "ok",
        "question": question,
        "answer": answer.answer,
        "fallback": answer.fallback,
        "mode": answer.mode,
        "sources": [_source_payload(source) for source in answer.sources],
        "cited_sources": [_source_payload(source) for source in _cited_sources(answer)],
    }


def _print_answer(answer: RAGAnswer) -> None:
    typer.echo(answer.answer)
    if not answer.sources:
        return
    cited = _cited_sources(answer)
    if not cited:
        typer.echo("")
        typer.echo("注意：模型回答未标注有效的引用编号，未列出参考来源。")
        return
    typer.echo("")
    typer.echo("参考来源：")
    for source in cited:
        heading_suffix = f"；标题：{source.heading}" if source.heading else ""
        typer.echo(
            f"[{source.index}] {source.source}"
            f"（片段 {source.chunk_index}，字符 {source.start_char}-{source.end_char}"
            f"{heading_suffix}），相似度 {source.score:.4f}"
        )


@app.callback()
def main(
    ctx: typer.Context,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="输出 DEBUG 级别日志到 stderr，便于排查问题。"),
    ] = False,
) -> None:
    """本地 RAG 文档问答工具。使用 --help 查看各子命令说明与示例。"""
    configure_logging(verbose=verbose)
    ctx.obj = CliState(verbose=verbose)


@app.command(
    "ingest",
    help=(
        "把一个或多个 TXT / Markdown 文件或目录增量入库。\n\n"
        "示例：local-rag ingest docs/ \n"
        "      local-rag ingest a.md b.txt --rebuild --json"
    ),
)
def ingest_command(
    paths: Annotated[
        list[Path],
        typer.Argument(help="要入库的文件或目录，可传入多个；目录会递归扫描。"),
    ],
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="忽略并丢弃旧索引，按本次输入全量重建。"),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option(
            "--json",
            help="在 stdout 输出结构化 JSON（日志与进度仍走 stderr）。",
        ),
    ] = False,
) -> None:
    _handle_errors(
        "ingest",
        json_output,
        lambda: _run_ingest(paths, rebuild=rebuild, json_output=json_output),
    )


def _run_ingest(paths: list[Path], *, rebuild: bool, json_output: bool) -> None:
    settings = load_settings()
    pipeline = build_pipeline(settings, need_llm=False)
    show_progress = not json_output and _should_show_progress()
    with _progress_context(show_progress) as progress:
        report = pipeline.ingest(paths, rebuild=rebuild, progress=progress)
    if json_output:
        _emit_json(_ingest_payload(report, settings))
    else:
        _print_ingest(report, settings)


@app.command(
    "ask",
    help=(
        "根据已入库的资料回答问题，并列出带编号的参考来源。\n\n"
        '示例：local-rag ask "什么是 RAG？" --top-k 4'
    ),
)
def ask_command(
    question: Annotated[str, typer.Argument(help="要提问的问题。")],
    top_k: Annotated[
        int | None,
        typer.Option("--top-k", help="检索候选片段数，范围 1-50；默认使用 TOP_K 配置。"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="在 stdout 输出结构化 JSON。"),
    ] = False,
) -> None:
    _handle_errors(
        "ask",
        json_output,
        lambda: _run_ask(question, top_k=top_k, json_output=json_output),
    )


def _run_ask(question: str, *, top_k: int | None, json_output: bool) -> None:
    settings = load_settings()
    settings.require_llm()
    pipeline = build_pipeline(settings, need_llm=True)
    answer = pipeline.ask(question, top_k=top_k)
    if json_output:
        _emit_json(_ask_payload(question.strip(), answer))
    else:
        _print_answer(answer)


@app.command(
    "status",
    help="查看当前索引概况（不加载 embedding 模型，也不需要 LLM 密钥）。示例：local-rag status --json",
)
def status_command(
    json_output: Annotated[
        bool,
        typer.Option("--json", help="在 stdout 输出结构化 JSON。"),
    ] = False,
) -> None:
    _handle_errors("status", json_output, lambda: _run_status(json_output=json_output))


def _run_status(*, json_output: bool) -> None:
    settings = load_settings()
    manifest = FaissVectorStore.read_manifest(settings.index_dir)
    table_count = TableStore(settings.index_dir).count() if manifest is not None else None
    if json_output:
        payload: dict[str, Any] = {
            "command": "status",
            "status": "ok",
            "exists": manifest is not None,
            "index_dir": str(settings.index_dir),
            "schema_version": manifest.schema_version if manifest else None,
            "embedding_model": manifest.embedding_model if manifest else None,
            "dimension": manifest.dimension if manifest else None,
            "normalize_vectors": manifest.normalize_vectors if manifest else None,
            "chunk_count": manifest.chunk_count if manifest else None,
            "document_count": manifest.document_count if manifest else None,
            "table_count": table_count,
        }
        _emit_json(payload)
        return

    if manifest is None:
        typer.echo(f"索引不存在：{settings.index_dir}。请先执行 local-rag ingest <路径> 建立索引。")
        return
    typer.echo(f"索引目录：{settings.index_dir}")
    typer.echo(f"片段数：{manifest.chunk_count}")
    typer.echo(f"文档数：{manifest.document_count}")
    typer.echo(f"表格数：{table_count}")
    typer.echo(f"向量维度：{manifest.dimension}")
    typer.echo(f"Embedding 模型：{manifest.embedding_model}")
    typer.echo(f"向量归一化：{'是' if manifest.normalize_vectors else '否'}")
