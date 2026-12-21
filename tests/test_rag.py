from __future__ import annotations

import logging
import math
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from local_rag import loader as loader_module
from local_rag.config import Settings
from local_rag.errors import (
    ConfigError,
    DocumentError,
    LLMError,
    VectorStoreError,
)
from local_rag.models import Chunk, Document, FileFingerprint, RAGAnswer, RetrievedChunk
from local_rag.rag import (
    NO_RELEVANT_CONTEXT_ANSWER,
    RAGPipeline,
    extract_citation_indices,
    format_context,
)
from local_rag.splitter import split_documents
from local_rag.vector_store import INDEX_FILE, FaissVectorStore
from tests.conftest import FakeLLM

VALID_USER_TEMPLATE = "资料：\n$context\n问题：$question"


@pytest.fixture(autouse=True)
def _run_inside_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


class ControlledEmbedder:
    """按文本查表返回固定向量，便于精确控制检索分数。"""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = {
            text: np.asarray(vector, dtype=np.float32) for text, vector in mapping.items()
        }
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.doc_calls.append(list(texts))
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([self.mapping[text] for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        self.query_calls.append(text)
        return self.mapping[text]


def _write_prompts(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "system.md").write_text("系统提示词", encoding="utf-8")
    (directory / "rag_user.md").write_text(VALID_USER_TEMPLATE, encoding="utf-8")
    return directory


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    prompts_dir = _write_prompts(tmp_path / "prompts")
    values: dict[str, object] = {
        "index_dir": tmp_path / "index",
        "prompts_dir": prompts_dir,
        "chunk_size": 50,
        "chunk_overlap": 0,
        "min_similarity": 0.3,
        "embedding_batch_size": 2,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _pipeline(
    settings: Settings,
    embedder: ControlledEmbedder,
    llm: FakeLLM | None = None,
) -> tuple[RAGPipeline, FakeLLM]:
    store = FaissVectorStore(
        settings.index_dir,
        embedding_model=settings.embedding_model,
        normalize_vectors=settings.embedding_normalize,
    )
    fake_llm = llm if llm is not None else FakeLLM()
    pipeline = RAGPipeline(settings, embedder=embedder, store=store, llm=fake_llm)
    return pipeline, fake_llm


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_ingest_then_ask_returns_answer_and_numbered_citations(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder(
        {"alpha": [1.0, 0.0], "beta": [0.0, 1.0], "alpha question": [1.0, 0.0]}
    )
    pipeline, llm = _pipeline(settings, embedder)
    a_file = _write(tmp_path / "a.txt", "alpha")
    b_file = _write(tmp_path / "b.md", "beta")

    report = pipeline.ingest([a_file, b_file])
    answer = pipeline.ask("alpha question")

    assert report.added == 2
    assert report.updated == 0
    assert report.unchanged == 0
    assert report.deleted == 0
    assert report.chunks_added == 2
    assert report.total_chunks == 2
    assert report.skipped == 0

    assert isinstance(answer, RAGAnswer)
    assert answer.answer == "测试回答 [1]"
    assert answer.fallback is False
    assert len(answer.sources) == 1
    citation = answer.sources[0]
    assert citation.index == 1
    assert citation.source == "a.txt"
    assert citation.chunk_index == 0
    assert citation.start_char == 0
    assert citation.end_char == 5
    assert citation.score == pytest.approx(1.0)

    assert len(llm.calls) == 1
    system, user = llm.calls[0]
    assert system == "系统提示词"
    assert "[1] 来源：a.txt（片段 0，字符 0-5）" in user
    assert "alpha" in user
    assert "beta" not in user
    assert "问题：alpha question" in user
    assert embedder.query_calls == ["alpha question"]


def test_unchanged_files_are_skipped_without_embedding_even_if_mtime_changes(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "beta": [0.0, 1.0]})
    pipeline, _ = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    first = _write(docs / "a.txt", "alpha")
    _write(docs / "b.txt", "beta")
    pipeline.ingest([docs])
    embedder.doc_calls.clear()

    os.utime(first, (first.stat().st_atime + 100, first.stat().st_mtime + 100))
    report = pipeline.ingest([docs])

    assert report.added == 0
    assert report.updated == 0
    assert report.unchanged == 2
    assert report.deleted == 0
    assert report.chunks_added == 0
    assert report.total_chunks == 2
    assert embedder.doc_calls == []


def test_modified_and_deleted_files_are_applied_incrementally(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder(
        {
            "alpha": [1.0, 0.0],
            "beta": [0.0, 1.0],
            "gamma": [0.0, 1.0],
            "gamma question": [0.0, 1.0],
            "alpha question": [1.0, 0.0],
        }
    )
    pipeline, llm = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    a_file = _write(docs / "a.txt", "alpha")
    b_file = _write(docs / "b.txt", "beta")
    pipeline.ingest([docs])
    embedder.doc_calls.clear()

    _write(a_file, "gamma")
    b_file.unlink()
    report = pipeline.ingest([docs])

    assert report.added == 0
    assert report.updated == 1
    assert report.unchanged == 0
    assert report.deleted == 1
    assert report.chunks_added == 1
    assert report.chunks_removed == 2
    assert report.total_chunks == 1
    assert embedder.doc_calls == [["gamma"]]

    answer = pipeline.ask("gamma question")
    assert answer.fallback is False
    assert [source.source for source in answer.sources] == ["docs/a.txt"]

    fallback = pipeline.ask("alpha question")
    assert fallback.fallback is True
    assert fallback.answer == NO_RELEVANT_CONTEXT_ANSWER
    assert fallback.sources == []
    assert len(llm.calls) == 1


def test_deletion_only_applies_inside_scanned_directories(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder(
        {
            "alpha": [1.0, 0.0],
            "beta": [0.0, 1.0],
            "gamma": [1.0, 0.0],
        }
    )
    pipeline, _ = _pipeline(settings, embedder)
    root = tmp_path / "docs"
    sub1 = root / "sub1"
    sub2 = root / "sub2"
    a_file = _write(sub1 / "a.txt", "alpha")
    c_file = _write(sub2 / "c.txt", "beta")
    pipeline.ingest([root])

    single_file_report = pipeline.ingest([a_file])
    assert single_file_report.deleted == 0
    assert set(pipeline._store.existing_documents()) == {"docs/sub1/a.txt", "docs/sub2/c.txt"}

    a_file.unlink()
    report = pipeline.ingest([sub1])

    assert report.deleted == 1
    assert report.unchanged == 0
    assert report.total_chunks == 1
    assert set(pipeline._store.existing_documents()) == {"docs/sub2/c.txt"}

    _write(a_file, "gamma")
    assert pipeline.ingest([sub1]).added == 1
    assert set(pipeline._store.existing_documents()) == {
        "docs/sub1/a.txt",
        "docs/sub2/c.txt",
    }
    assert c_file.exists()


def test_skipped_existing_file_is_not_treated_as_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "beta": [0.0, 1.0]})
    pipeline, _ = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    _write(docs / "a.txt", "alpha")
    b_file = _write(docs / "b.txt", "beta")
    pipeline.ingest([docs])
    real_read = Path.read_bytes

    def fake_read(self: Path) -> bytes:
        if self.name == "b.txt":
            raise PermissionError("locked")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", fake_read)

    report = pipeline.ingest([docs])

    assert report.unchanged == 1
    assert report.deleted == 0
    assert report.skipped == 1
    assert report.skipped_files[0].path == "docs/b.txt"
    assert report.total_chunks == 2
    assert set(pipeline._store.existing_documents()) == {"docs/a.txt", "docs/b.txt"}
    assert b_file.exists()


def test_all_files_skipped_raises_document_error_and_keeps_old_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"beta": [0.0, 1.0]})
    pipeline, _ = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    _write(docs / "b.txt", "beta")
    pipeline.ingest([docs])

    def fake_read(self: Path) -> bytes:
        raise PermissionError("locked")

    monkeypatch.setattr(loader_module, "_read_bytes", fake_read)

    with pytest.raises(DocumentError, match="没有可入库的文档"):
        pipeline.ingest([docs])

    assert set(pipeline._store.existing_documents()) == {"docs/b.txt"}


def test_rebuild_ignores_corrupt_index_and_replaces_content(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder(
        {
            "alpha": [1.0, 0.0],
            "gamma": [0.0, 1.0],
            "gamma question": [0.0, 1.0],
            "alpha question": [1.0, 0.0],
        }
    )
    pipeline, _ = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    a_file = _write(docs / "a.txt", "alpha")
    pipeline.ingest([docs])
    (settings.index_dir / INDEX_FILE).write_bytes(b"corrupted")

    reloaded, _ = _pipeline(settings, embedder)
    with pytest.raises(VectorStoreError, match="--rebuild"):
        reloaded.ingest([docs])

    _write(a_file, "gamma")
    report = reloaded.ingest([docs], rebuild=True)

    assert report.added == 1
    assert report.updated == 0
    assert report.unchanged == 0
    assert report.total_chunks == 1

    answer = reloaded.ask("gamma question")
    assert answer.fallback is False
    assert [source.source for source in answer.sources] == ["docs/a.txt"]
    fallback = reloaded.ask("alpha question")
    assert fallback.fallback is True


def test_low_similarity_filters_everything_and_skips_llm(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "unrelated question": [-1.0, 0.0]})
    pipeline, llm = _pipeline(settings, embedder)
    pipeline.ingest([_write(tmp_path / "a.txt", "alpha")])

    answer = pipeline.ask("unrelated question")

    assert answer.fallback is True
    assert answer.answer == NO_RELEVANT_CONTEXT_ANSWER
    assert answer.sources == []
    assert llm.calls == []


def test_threshold_filters_and_citations_are_renumbered(tmp_path: Path) -> None:
    settings = _settings(tmp_path, top_k=3, min_similarity=0.3)
    embedder = ControlledEmbedder(
        {
            "doc one": [0.9, 0.4358899],
            "doc two": [0.5, 0.8660254],
            "doc three": [0.1, 0.9949874],
            "query": [1.0, 0.0],
        }
    )
    pipeline, llm = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    _write(docs / "one.txt", "doc one")
    _write(docs / "two.txt", "doc two")
    _write(docs / "three.txt", "doc three")
    pipeline.ingest([docs])

    answer = pipeline.ask("query", top_k=3)

    assert answer.fallback is False
    assert [(s.index, s.source) for s in answer.sources] == [
        (1, "docs/one.txt"),
        (2, "docs/two.txt"),
    ]
    assert answer.sources[0].score == pytest.approx(0.9, abs=1e-5)
    assert answer.sources[1].score == pytest.approx(0.5, abs=1e-5)
    _, user = llm.calls[0]
    assert "[1] 来源：docs/one.txt" in user
    assert "[2] 来源：docs/two.txt" in user
    assert "docs/three.txt" not in user


def test_top_k_override_and_argument_validation(tmp_path: Path) -> None:
    settings = _settings(tmp_path, top_k=3)
    embedder = ControlledEmbedder({"first": [1.0, 0.0], "second": [0.8, 0.6], "query": [1.0, 0.0]})
    pipeline, _ = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    _write(docs / "first.txt", "first")
    _write(docs / "second.txt", "second")
    pipeline.ingest([docs])

    answer = pipeline.ask("query", top_k=1)
    assert [s.source for s in answer.sources] == ["docs/first.txt"]

    with pytest.raises(ValueError, match="top_k"):
        pipeline.ask("query", top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        pipeline.ask("query", top_k=51)
    with pytest.raises(ValueError, match="问题不能为空"):
        pipeline.ask("   ")


def test_default_top_k_8_recalls_more_docs_for_mixed_question_and_can_be_overridden(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    assert settings.top_k == 8
    mapping: dict[str, list[float]] = {}
    docs = tmp_path / "docs"
    for index in range(10):
        score = 0.95 - 0.05 * index
        mapping[f"doc{index}"] = [score, math.sqrt(1.0 - score * score)]
        _write(docs / f"d{index}.txt", f"doc{index}")
    mapping["混合问题"] = [1.0, 0.0]
    embedder = ControlledEmbedder(mapping)
    pipeline, llm = _pipeline(settings, embedder)
    pipeline.ingest([docs])

    default_answer = pipeline.ask("混合问题")

    assert len(default_answer.sources) == 8
    assert [source.index for source in default_answer.sources] == list(range(1, 9))
    assert [source.source for source in default_answer.sources] == [
        f"docs/d{index}.txt" for index in range(8)
    ]
    default_prompt = llm.calls[-1][1]
    assert "[8] 来源：docs/d7.txt" in default_prompt
    assert "docs/d8.txt" not in default_prompt

    expanded = pipeline.ask("混合问题", top_k=10)
    assert len(expanded.sources) == 10
    expanded_prompt = llm.calls[-1][1]
    assert "[10] 来源：docs/d9.txt" in expanded_prompt

    narrowed = pipeline.ask("混合问题", top_k=3)
    assert [source.source for source in narrowed.sources] == [
        "docs/d0.txt",
        "docs/d1.txt",
        "docs/d2.txt",
    ]


def _multi_chunk_fixture(tmp_path: Path, **settings_overrides: object):
    settings = _settings(tmp_path, **settings_overrides)
    mapping: dict[str, list[float]] = {}
    docs = tmp_path / "docs"

    def paragraph(prefix: str, index: int) -> str:
        return f"{prefix}段落{index:02d}" + "内容" * 16

    a_paragraphs = [paragraph("文档A", index) for index in range(10)]
    b_paragraphs = [paragraph("文档B", index) for index in range(6)]
    for index, text in enumerate(a_paragraphs):
        score = 0.95 - 0.05 * index
        mapping[text] = [score, math.sqrt(1.0 - score * score)]
    for index, text in enumerate(b_paragraphs):
        score = 0.45 - 0.02 * index
        mapping[text] = [score, math.sqrt(1.0 - score * score)]
    mapping["跨文档问题"] = [1.0, 0.0]

    _write(docs / "a.txt", "\n\n".join(a_paragraphs))
    _write(docs / "b.txt", "\n\n".join(b_paragraphs))
    embedder = ControlledEmbedder(mapping)
    pipeline, _ = _pipeline(settings, embedder)
    pipeline.ingest([docs])
    return settings, pipeline


def test_retrieval_diversity_caps_per_document_and_keeps_top_chunks(
    tmp_path: Path,
) -> None:
    settings, pipeline = _multi_chunk_fixture(tmp_path, top_k=8, max_chunks_per_doc=3)

    answer = pipeline.ask("跨文档问题")

    assert settings.max_chunks_per_doc == 3
    assert [(source.source, source.chunk_index) for source in answer.sources] == [
        ("docs/a.txt", 0),
        ("docs/a.txt", 1),
        ("docs/a.txt", 2),
        ("docs/b.txt", 0),
        ("docs/b.txt", 1),
        ("docs/b.txt", 2),
    ]


def test_zero_max_chunks_per_doc_disables_cap(tmp_path: Path) -> None:
    _, pipeline = _multi_chunk_fixture(tmp_path, top_k=12, max_chunks_per_doc=0)

    answer = pipeline.ask("跨文档问题")

    by_source: dict[str, list[int]] = {}
    for source in answer.sources:
        by_source.setdefault(source.source, []).append(source.chunk_index)
    assert by_source == {
        "docs/a.txt": list(range(10)),
        "docs/b.txt": [0, 1],
    }


def test_hybrid_rerank_rescues_entity_row_from_large_candidate_pool(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    entity_text = "| 15 | 阿里巴巴 | 144,169.6 |"
    mapping: dict[str, list[float]] = {
        entity_text: [0.5, 0.8660254],
        "阿里巴巴在财富中国500强排第几": [1.0, 0.0],
    }
    docs = tmp_path / "docs"
    for index, score in enumerate([0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.83, 0.81]):
        text = f"其他企业简介{index}"
        mapping[text] = [score, math.sqrt(1.0 - score * score)]
        _write(docs / f"other{index}.txt", text)
    _write(docs / "entity.txt", entity_text)
    embedder = ControlledEmbedder(mapping)
    pipeline, _ = _pipeline(settings, embedder)
    pipeline.ingest([docs])

    answer = pipeline.ask("阿里巴巴在财富中国500强排第几")

    assert any(source.source == "docs/entity.txt" for source in answer.sources)
    assert len(answer.sources) == 8


def test_sections_adjacent_to_intro_are_not_dropped(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    first_section = "# 第一节\n\n第一部分内容。"
    second_section = "# 第二节\n\n第二部分内容。"
    document_text = first_section + "\n\n" + second_section
    embedder = ControlledEmbedder(
        {
            first_section: [1.0, 0.0],
            second_section: [0.9, 0.4358899],
            "问题": [1.0, 0.0],
        }
    )
    pipeline, _ = _pipeline(settings, embedder, llm=FakeLLM(answer="见第二个片段 [2]"))
    pipeline.ingest([_write(tmp_path / "docs" / "report.md", document_text)])

    answer = pipeline.ask("问题")

    assert [(source.source, source.chunk_index) for source in answer.sources] == [
        ("docs/report.md", 0),
        ("docs/report.md", 1),
    ]
    assert answer.cited_indices == (2,)


def test_extract_citation_indices_supports_variants_and_deduplicates() -> None:
    text = "结论 [2][1]，重复 [2]，全角 【3】，方括号 ［4］。"

    assert extract_citation_indices(text) == [2, 1, 3, 4]


def test_answer_citations_are_validated_and_out_of_range_are_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder(
        {
            "alpha": [1.0, 0.0],
            "beta": [0.9, 0.4358899],
            "混合问题": [1.0, 0.0],
        }
    )
    pipeline, _ = _pipeline(
        settings,
        embedder,
        llm=FakeLLM(answer="综合 [2]，另见 [9] 与重复 [2]。"),
    )
    docs = tmp_path / "docs"
    _write(docs / "a.txt", "alpha")
    _write(docs / "b.txt", "beta")
    pipeline.ingest([docs])
    caplog.set_level(logging.WARNING, logger="local_rag.rag")

    answer = pipeline.ask("混合问题")

    assert [source.source for source in answer.sources] == ["docs/a.txt", "docs/b.txt"]
    assert answer.cited_indices == (2,)
    assert "[9]" in caplog.text
    assert "不存在" in caplog.text


def test_answer_without_citations_has_empty_cited_indices(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "问题": [1.0, 0.0]})
    pipeline, _ = _pipeline(
        settings,
        embedder,
        llm=FakeLLM(answer="没有标注引用的回答"),
    )
    pipeline.ingest([_write(tmp_path / "a.txt", "alpha")])

    answer = pipeline.ask("问题")

    assert len(answer.sources) == 1
    assert answer.cited_indices == ()


def test_format_context_includes_heading_when_present() -> None:
    chunk = Chunk(
        id="id",
        source="docs/report.md",
        chunk_index=1,
        start_char=10,
        end_char=30,
        text="| 公司 | 营收 |",
        heading="榜单 > 利润",
    )

    context = format_context([RetrievedChunk(chunk=chunk, score=0.88)])

    assert "[1] 来源：docs/report.md（片段 1，字符 10-30，标题：榜单 > 利润）" in context
    assert "| 公司 | 营收 |" in context


def test_markdown_chunks_carry_heading_into_citations(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    table_text = "| A | B |\n| --- | --- |\n| 1 | 2 |"
    second_section = "## 第二节\n\n说明文本。"
    document_text = "# 标题\n\n" + table_text + "\n\n" + second_section
    embedder = ControlledEmbedder(
        {
            table_text: [1.0, 0.0],
            second_section: [0.9, 0.4358899],
            "问题": [1.0, 0.0],
        }
    )
    pipeline, _ = _pipeline(settings, embedder, llm=FakeLLM(answer="见第二个片段 [2]"))
    pipeline.ingest([_write(tmp_path / "docs" / "report.md", document_text)])

    answer = pipeline.ask("问题")

    assert [source.heading for source in answer.sources] == ["标题", "标题 > 第二节"]
    assert answer.cited_indices == (2,)


def test_missing_index_raises_vector_store_error_without_embedding(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({})
    pipeline, llm = _pipeline(settings, embedder)

    with pytest.raises(VectorStoreError, match="ingest"):
        pipeline.ask("question")

    assert embedder.query_calls == []
    assert llm.calls == []


def test_empty_documents_produce_no_chunks_and_fallback(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({})
    pipeline, llm = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    _write(docs / "blank.txt", " \n\t ")

    report = pipeline.ingest([docs])
    answer = pipeline.ask("任意问题")

    assert report.added == 1
    assert report.chunks_added == 0
    assert report.total_chunks == 0
    assert embedder.doc_calls == []
    assert answer.fallback is True
    assert embedder.query_calls == []
    assert llm.calls == []


def test_modifying_file_to_blank_removes_old_chunks(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "alpha question": [1.0, 0.0]})
    pipeline, llm = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    a_file = _write(docs / "a.txt", "alpha")
    pipeline.ingest([docs])

    _write(a_file, "   \n")
    report = pipeline.ingest([docs])
    answer = pipeline.ask("alpha question")

    assert report.updated == 1
    assert report.chunks_removed == 1
    assert report.total_chunks == 0
    assert answer.fallback is True
    assert embedder.query_calls == []
    assert llm.calls == []


def test_missing_prompts_raise_config_error_before_embedding_query(tmp_path: Path) -> None:
    settings = _settings(tmp_path, prompts_dir=tmp_path / "missing_prompts")
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "alpha question": [1.0, 0.0]})
    pipeline, llm = _pipeline(settings, embedder)
    pipeline.ingest([_write(tmp_path / "a.txt", "alpha")])

    with pytest.raises(ConfigError, match="PROMPTS_DIR"):
        pipeline.ask("alpha question")

    assert embedder.query_calls == []
    assert llm.calls == []


def test_embedding_is_batched_and_reports_progress(tmp_path: Path) -> None:
    settings = _settings(tmp_path, embedding_batch_size=2)
    docs = tmp_path / "docs"
    mapping: dict[str, list[float]] = {}
    for index in range(5):
        text = f"t{index}"
        mapping[text] = [1.0, float(index)]
        _write(docs / f"f{index}.txt", text)
    embedder = ControlledEmbedder(mapping)
    pipeline, _ = _pipeline(settings, embedder)
    events: list[tuple[str, int, int]] = []

    report = pipeline.ingest([docs], progress=lambda *event: events.append(event))

    assert report.added == 5
    assert report.chunks_added == 5
    assert report.total_chunks == 5
    assert embedder.doc_calls == [["t0", "t1"], ["t2", "t3"], ["t4"]]
    assert events == [("embed", 2, 5), ("embed", 4, 5), ("embed", 5, 5)]


def test_ask_requires_llm_client(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "query": [1.0, 0.0]})
    store = FaissVectorStore(
        settings.index_dir,
        embedding_model=settings.embedding_model,
        normalize_vectors=settings.embedding_normalize,
    )
    pipeline = RAGPipeline(settings, embedder=embedder, store=store)
    pipeline.ingest([_write(tmp_path / "a.txt", "alpha")])

    with pytest.raises(ConfigError, match="LLM"):
        pipeline.ask("query")


def test_llm_errors_propagate(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    embedder = ControlledEmbedder({"alpha": [1.0, 0.0], "query": [1.0, 0.0]})
    pipeline, _ = _pipeline(settings, embedder, llm=FakeLLM(error=LLMError("服务不可用")))
    pipeline.ingest([_write(tmp_path / "a.txt", "alpha")])

    with pytest.raises(LLMError, match="服务不可用"):
        pipeline.ask("query")


def _ranking_markdown(second_company: str = "乙公司") -> str:
    return (
        "# 2026 世界500强\n\n"
        "| 排名 | 公司名称 | 营业收入(百万美元) |\n"
        "|---:|---|---:|\n"
        "| 1 | 甲公司 | 100 |\n"
        f"| 2 | {second_company} | 200 |\n"
    )


def test_ingest_extracts_tables_and_structured_ask_skips_embedding_and_llm(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, chunk_size=500)
    table_text = (
        "| 排名 | 公司名称 | 营业收入(百万美元) |\n"
        "|---:|---|---:|\n"
        "| 1 | 甲公司 | 100 |\n"
        "| 2 | 乙公司 | 200 |"
    )
    embedder = ControlledEmbedder({table_text: [1.0, 0.0]})
    pipeline, llm = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    path = _write(docs / "rank.md", _ranking_markdown())

    report = pipeline.ingest([docs])
    answer = pipeline.ask("2026世界500强里有哪些中国企业，公司名称和营业收入是多少")

    assert report.tables_added == 1
    assert report.tables_removed == 0
    assert report.total_tables == 1
    assert answer.mode == "structured"
    assert answer.fallback is False
    assert "甲公司" in answer.answer
    assert "乙公司" in answer.answer
    assert "| 公司名称 | 营业收入(百万美元) |" in answer.answer
    assert answer.cited_indices == (1,)
    assert len(answer.sources) == 1
    assert answer.sources[0].source == "docs/rank.md"
    assert answer.sources[0].heading == "2026 世界500强"
    assert embedder.query_calls == []
    assert llm.calls == []
    assert path.exists()


def test_incremental_ingest_keeps_table_store_in_sync(tmp_path: Path) -> None:
    settings = _settings(tmp_path, chunk_size=500)
    old_text = (
        "| 排名 | 公司名称 | 营业收入(百万美元) |\n"
        "|---:|---|---:|\n"
        "| 1 | 甲公司 | 100 |\n"
        "| 2 | 乙公司 | 200 |"
    )
    new_text = (
        "| 排名 | 公司名称 | 营业收入(百万美元) |\n"
        "|---:|---|---:|\n"
        "| 1 | 丙公司 | 300 |\n"
        "| 2 | 丁公司 | 400 |"
    )
    embedder = ControlledEmbedder({old_text: [1.0, 0.0], new_text: [1.0, 0.0]})
    pipeline, _ = _pipeline(settings, embedder)
    docs = tmp_path / "docs"
    path = _write(docs / "rank.md", _ranking_markdown())

    pipeline.ingest([docs])
    unchanged = pipeline.ingest([docs])
    _write(
        path,
        _ranking_markdown("丁公司")
        .replace("甲公司", "丙公司")
        .replace("100", "300")
        .replace("200", "400"),
    )
    updated = pipeline.ingest([docs])
    answer = pipeline.ask("2026世界500强里有哪些中国企业，公司名称和营业收入是多少")
    path.unlink()
    deleted = pipeline.ingest([docs])

    assert unchanged.unchanged == 1
    assert unchanged.tables_added == 0
    assert unchanged.total_tables == 1
    assert updated.updated == 1
    assert updated.tables_added == 1
    assert updated.tables_removed == 1
    assert updated.total_tables == 1
    assert answer.mode == "structured"
    assert "丙公司" in answer.answer
    assert "丁公司" in answer.answer
    assert "甲公司" not in answer.answer
    assert deleted.deleted == 1
    assert deleted.tables_removed == 1
    assert deleted.total_tables == 0


def test_structured_qa_can_be_disabled_to_use_text_rag(tmp_path: Path) -> None:
    settings = _settings(tmp_path, chunk_size=500, structured_qa_enabled=False)
    table_text = (
        "| 排名 | 公司名称 | 营业收入(百万美元) |\n"
        "|---:|---|---:|\n"
        "| 1 | 甲公司 | 100 |\n"
        "| 2 | 乙公司 | 200 |"
    )
    question = "2026世界500强里有哪些中国企业，公司名称和营业收入是多少"
    embedder = ControlledEmbedder({table_text: [1.0, 0.0], question: [1.0, 0.0]})
    pipeline, llm = _pipeline(settings, embedder)
    pipeline.ingest([_write(tmp_path / "docs" / "rank.md", _ranking_markdown())])

    answer = pipeline.ask(question)

    assert answer.mode == "rag"
    assert embedder.query_calls == [question]
    assert len(llm.calls) == 1


def test_pipeline_answers_grouped_country_breakdown_via_structured_sql(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, chunk_size=500)
    table_text = (
        "| 排名 | 公司名称 | 国家/地区 | 营业收入(百万美元) |\n"
        "|---:|---|---|---:|\n"
        "| 1 | 美国甲公司 | 美国 | 500 |\n"
        "| 2 | 美国乙公司 | 美国 | 400 |\n"
        "| 3 | 中国甲公司 | 中国 | 300 |\n"
        "| 4 | 日本甲公司 | 日本 | 200 |"
    )
    markdown = "# 2026 世界500强\n\n" + table_text + "\n"
    embedder = ControlledEmbedder({table_text: [1.0, 0.0]})
    pipeline, llm = _pipeline(settings, embedder)
    pipeline.ingest([_write(tmp_path / "docs" / "rank.md", markdown)])

    answer = pipeline.ask("2026世界500强，美国、中国、日本分别上榜多少家企业")

    assert answer.mode == "structured"
    assert answer.fallback is False
    assert "| 国家/地区 | 企业数 |" in answer.answer
    assert "| 美国 | 2 |" in answer.answer
    assert "| 中国 | 1 |" in answer.answer
    assert "| 日本 | 1 |" in answer.answer
    assert "共 3 组，合计 4 条" in answer.answer
    assert answer.cited_indices == (1,)
    assert embedder.query_calls == []
    assert llm.calls == []


def test_full_corpus_bm25_rescues_chunk_outside_vector_top_k(tmp_path: Path) -> None:
    settings = _settings(tmp_path, top_k=2, chunk_size=500, min_similarity=0.3)
    question = "阿里巴巴在财富中国500强排第几？"
    entity_text = "| 15 | 阿里巴巴集团控股有限公司 | 144,169.6 |"
    entity_score = 0.4
    mapping: dict[str, list[float]] = {
        entity_text: [entity_score, math.sqrt(1 - entity_score**2)],
        question: [1.0, 0.0],
    }
    docs = tmp_path / "docs"
    for index, score in enumerate([0.95, 0.93, 0.91, 0.89, 0.87, 0.85, 0.83, 0.81]):
        text = f"其他企业简介{index}"
        mapping[text] = [score, math.sqrt(1 - score * score)]
        _write(docs / f"other{index}.txt", text)
    _write(docs / "entity.txt", entity_text)
    embedder = ControlledEmbedder(mapping)
    pipeline, _ = _pipeline(settings, embedder)
    pipeline.ingest([docs])

    answer = pipeline.ask(question)

    assert answer.fallback is False
    assert len(answer.sources) == 2
    assert any(source.source == "docs/entity.txt" for source in answer.sources)


def _policy_markdown() -> str:
    paragraphs = [
        f"第{index}条 报销需要提交发票和审批单。" + "说明内容" * 8 for index in range(1, 6)
    ]
    return "# 制度\n\n## 报销要求\n\n" + "\n\n".join(paragraphs) + "\n"


def _policy_embedder(
    markdown: str, *, chunk_size: int, extra_queries: Sequence[str]
) -> ControlledEmbedder:
    fingerprint = FileFingerprint("docs/policy.md", "0" * 64, len(markdown), 0)
    chunks = split_documents(
        [Document("docs/policy.md", markdown, fingerprint)],
        chunk_size=chunk_size,
        chunk_overlap=0,
    )
    mapping: dict[str, list[float]] = {}
    for index, chunk in enumerate(chunks):
        score = 0.9 if index == 0 else 0.5
        mapping[chunk.text] = [score, math.sqrt(1 - score * score)]
    for query in extra_queries:
        mapping[query] = [1.0, 0.0]
    return ControlledEmbedder(mapping)


def test_exhaustive_question_expands_highest_ranked_section(tmp_path: Path) -> None:
    markdown = _policy_markdown()
    exhaustive = "请列出报销要求的全部要点"
    ordinary = "报销流程是什么"
    settings = _settings(
        tmp_path,
        top_k=1,
        chunk_size=80,
        chunk_overlap=0,
        section_expansion_max_chunks=20,
    )
    embedder = _policy_embedder(markdown, chunk_size=80, extra_queries=[exhaustive, ordinary])
    pipeline, llm = _pipeline(settings, embedder, llm=FakeLLM(answer="见资料 [1]"))
    pipeline.ingest([_write(tmp_path / "docs" / "policy.md", markdown)])

    expanded = pipeline.ask(exhaustive)
    normal = pipeline.ask(ordinary)

    assert len(expanded.sources) > 1
    assert [source.chunk_index for source in expanded.sources] == list(range(len(expanded.sources)))
    assert all(source.heading == "制度 > 报销要求" for source in expanded.sources)
    expanded_prompt = llm.calls[0][1]
    assert "第1条" in expanded_prompt and "第5条" in expanded_prompt
    assert len(normal.sources) == 1


def test_section_expansion_can_be_disabled(tmp_path: Path) -> None:
    markdown = _policy_markdown()
    query = "请列出报销要求的全部要点"
    settings = _settings(
        tmp_path,
        top_k=1,
        chunk_size=80,
        chunk_overlap=0,
        section_expansion_max_chunks=0,
    )
    embedder = _policy_embedder(markdown, chunk_size=80, extra_queries=[query])
    pipeline, _ = _pipeline(settings, embedder)
    pipeline.ingest([_write(tmp_path / "docs" / "policy.md", markdown)])

    answer = pipeline.ask(query)

    assert len(answer.sources) == 1
