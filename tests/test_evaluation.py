from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_rag.evaluation import (
    EvalQuestion,
    EvalSet,
    EvaluationReport,
    evaluate_question,
    format_report,
    load_eval_set,
    run_evaluation,
)
from local_rag.models import Citation, RAGAnswer


def _cite(index: int, source: str) -> Citation:
    return Citation(index=index, source=source, chunk_index=0, start_char=0, end_char=10, score=0.9)


class StubPipeline:
    def __init__(self, answers: dict[str, RAGAnswer]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, int | None]] = []

    def ask(self, question: str, *, top_k: int | None = None) -> RAGAnswer:
        self.calls.append((question, top_k))
        return self.answers[question]


def _mixed_report() -> tuple[EvalSet, StubPipeline]:
    eval_set = EvalSet(
        name="demo",
        questions=(
            EvalQuestion(
                id="q1",
                question="q1",
                expected_sources=("a.md", "b.md"),
                expected_facts=("切分", "80 万"),
            ),
            EvalQuestion(
                id="q2",
                question="q2",
                expected_sources=("a.md",),
                expected_facts=("关键事实",),
            ),
            EvalQuestion(id="q3", question="q3", answerable=False),
            EvalQuestion(id="q4", question="q4", answerable=False),
        ),
    )
    answers = {
        "q1": RAGAnswer(
            answer="先切分，再检索，预算 80万 [1][2]",
            sources=[_cite(1, "docs/a.md"), _cite(2, "docs/b.md"), _cite(3, "docs/c.md")],
            fallback=False,
            cited_indices=(1, 2),
        ),
        "q2": RAGAnswer(answer="根据已有资料无法回答该问题。", sources=[], fallback=True),
        "q3": RAGAnswer(answer="根据已有资料无法回答该问题。", sources=[], fallback=True),
        "q4": RAGAnswer(answer="天气晴", sources=[_cite(1, "other.md")], fallback=False),
    }
    return eval_set, StubPipeline(answers)


def test_run_evaluation_computes_metrics_and_passes_top_k_override() -> None:
    eval_set, pipeline = _mixed_report()

    report = run_evaluation(pipeline, eval_set, top_k=5)

    assert pipeline.calls == [("q1", 5), ("q2", 5), ("q3", 5), ("q4", 5)]
    assert [item.id for item in report.results] == ["q1", "q2", "q3", "q4"]

    q1, q2, q3, q4 = report.results
    assert q1.recall == pytest.approx(1.0)
    assert q1.reciprocal_rank == pytest.approx(1.0)
    assert q1.hit_at_1 is True
    assert q1.fact_coverage == pytest.approx(1.0)
    assert q1.cited_source_recall == pytest.approx(1.0)
    assert q1.has_valid_citation is True
    assert q1.retrieved_sources == ["docs/a.md", "docs/b.md", "docs/c.md"]
    assert q1.cited_sources == ["docs/a.md", "docs/b.md"]

    assert q2.recall == pytest.approx(0.0)
    assert q2.reciprocal_rank == pytest.approx(0.0)
    assert q2.hit_at_1 is False
    assert q2.fact_coverage == pytest.approx(0.0)
    assert q2.cited_source_recall == pytest.approx(0.0)
    assert q2.has_valid_citation is False
    assert q2.fallback_correct is None

    assert q3.fallback_correct is True
    assert q3.recall is None
    assert q3.has_valid_citation is None
    assert q4.fallback_correct is False

    summary = report.summary()
    assert summary.total == 4
    assert summary.answerable_count == 2
    assert summary.unanswerable_count == 2
    assert summary.mean_recall == pytest.approx(0.5)
    assert summary.mrr == pytest.approx(0.5)
    assert summary.hit_at_1 == pytest.approx(0.5)
    assert summary.mean_fact_coverage == pytest.approx(0.5)
    assert summary.mean_cited_source_recall == pytest.approx(0.5)
    assert summary.citation_valid_rate == pytest.approx(0.5)
    assert summary.fallback_accuracy == pytest.approx(0.5)

    payload = report.to_dict()
    assert payload["summary"]["mean_recall"] == pytest.approx(0.5)
    assert payload["results"][0]["id"] == "q1"

    rendered = format_report(report)
    assert "评测集：demo" in rendered
    assert "[q1]" in rendered
    assert "平均 Recall@k：50.0%" in rendered
    assert "无答案问题兜底准确率：50.0%" in rendered


def test_reciprocal_rank_uses_first_matching_source_position() -> None:
    question = EvalQuestion(
        id="q",
        question="q",
        expected_sources=("b.md",),
        expected_facts=(),
    )
    answer = RAGAnswer(
        answer="没有引用",
        sources=[_cite(1, "docs/a.md"), _cite(2, "docs/b.md")],
        cited_indices=(),
    )

    result = evaluate_question(question, answer)

    assert result.recall == pytest.approx(1.0)
    assert result.reciprocal_rank == pytest.approx(0.5)
    assert result.hit_at_1 is False
    assert result.cited_source_recall == pytest.approx(0.0)
    assert result.has_valid_citation is False
    assert result.fact_coverage is None


def test_load_eval_set_from_file(tmp_path: Path) -> None:
    path = tmp_path / "set.json"
    path.write_text(
        json.dumps(
            {
                "name": "自定义",
                "questions": [
                    {
                        "id": "a",
                        "question": "问题 A",
                        "expected_sources": ["doc.md"],
                        "expected_facts": ["事实"],
                    },
                    {"id": "b", "question": "问题 B", "answerable": False},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    eval_set = load_eval_set(path)

    assert eval_set.name == "自定义"
    assert len(eval_set.questions) == 2
    assert eval_set.questions[0].answerable is True
    assert eval_set.questions[0].expected_sources == ("doc.md",)
    assert eval_set.questions[1].answerable is False


def test_unanswerable_question_accepts_explicit_refusal_even_without_fallback() -> None:
    question = EvalQuestion(id="q", question="无关问题", answerable=False)
    refused = RAGAnswer(
        answer="根据已有资料无法回答该问题。资料 [1] 仅包含榜单内容。",
        sources=[_cite(1, "rank.md")],
        fallback=False,
        cited_indices=(1,),
    )
    hallucinated = RAGAnswer(
        answer="天气晴。",
        sources=[_cite(1, "rank.md")],
        fallback=False,
        cited_indices=(1,),
    )

    assert evaluate_question(question, refused).fallback_correct is True
    assert evaluate_question(question, hallucinated).fallback_correct is False


def test_mode_category_metrics_and_reporting() -> None:
    eval_set = EvalSet(
        name="structured-demo",
        questions=(
            EvalQuestion(
                id="enum",
                question="枚举",
                expected_sources=("rank.md",),
                expected_facts=("甲", "乙"),
                category="enumeration",
                expected_mode="structured",
            ),
            EvalQuestion(
                id="entity",
                question="实体",
                expected_sources=("rank.md",),
                expected_facts=("甲",),
                category="entity",
                expected_mode="rag",
            ),
            EvalQuestion(
                id="none",
                question="无关",
                answerable=False,
                category="unanswerable",
                expected_mode="rag",
            ),
        ),
    )
    answers = {
        "枚举": RAGAnswer(
            answer="甲、乙 [1]",
            sources=[_cite(1, "rank.md")],
            cited_indices=(1,),
            mode="structured",
        ),
        "实体": RAGAnswer(
            answer="甲 [1]",
            sources=[_cite(1, "rank.md")],
            cited_indices=(1,),
            mode="rag",
        ),
        "无关": RAGAnswer(
            answer="根据已有资料无法回答该问题。",
            sources=[],
            fallback=True,
            mode="rag",
        ),
    }
    report = run_evaluation(StubPipeline(answers), eval_set)

    assert [item.mode for item in report.results] == ["structured", "rag", "rag"]
    assert [item.mode_correct for item in report.results] == [True, True, True]
    summary = report.summary()
    assert summary.expected_mode_accuracy == pytest.approx(1.0)
    assert summary.category_counts == {"entity": 1, "enumeration": 1, "unanswerable": 1}
    rendered = format_report(report)
    assert "分类覆盖：" in rendered
    assert "enumeration 1" in rendered
    assert "期望回答模式准确率：100.0%" in rendered
    assert "模式=structured" in rendered
    payload = report.to_dict()
    assert payload["summary"]["category_counts"]["entity"] == 1
    assert payload["results"][0]["expected_mode"] == "structured"


def test_mode_mismatch_is_recorded() -> None:
    question = EvalQuestion(
        id="q",
        question="q",
        expected_sources=("doc.md",),
        expected_mode="structured",
    )
    answer = RAGAnswer(answer="答案 [1]", sources=[_cite(1, "doc.md")], cited_indices=(1,))

    result = evaluate_question(question, answer)
    report = EvaluationReport(name="demo", results=[result])

    assert result.mode == "rag"
    assert result.mode_correct is False
    assert report.summary().expected_mode_accuracy == pytest.approx(0.0)


def test_load_eval_set_reads_category_and_expected_mode(tmp_path: Path) -> None:
    path = tmp_path / "set.json"
    path.write_text(
        json.dumps(
            {
                "name": "分类",
                "questions": [
                    {
                        "id": "a",
                        "question": "枚举问题",
                        "category": "enumeration",
                        "expected_sources": ["doc.md"],
                        "expected_mode": "structured",
                    },
                    {"id": "b", "question": "无答案", "answerable": False},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    eval_set = load_eval_set(path)

    assert eval_set.questions[0].category == "enumeration"
    assert eval_set.questions[0].expected_mode == "structured"
    assert eval_set.questions[1].category == ""
    assert eval_set.questions[1].expected_mode is None


def test_repository_example_eval_set_is_valid() -> None:
    eval_set = load_eval_set(
        Path(__file__).resolve().parents[1] / "eval" / "questions.example.json"
    )

    assert eval_set.questions
    assert any(item.answerable for item in eval_set.questions)
    assert any(not item.answerable for item in eval_set.questions)
    assert any(item.expected_mode == "rag" for item in eval_set.questions)


def test_repository_structured_eval_set_and_fixture_cover_required_categories() -> None:
    root = Path(__file__).resolve().parents[1]
    eval_set = load_eval_set(root / "eval" / "questions.structured.example.json")

    categories = {item.category for item in eval_set.questions}
    assert {"enumeration", "statistics", "entity", "unanswerable"} <= categories
    assert any(item.expected_mode == "structured" for item in eval_set.questions)
    assert any(item.expected_mode == "rag" for item in eval_set.questions)
    assert any(not item.answerable for item in eval_set.questions)
    fixture = root / "eval" / "corpus" / "ranking_demo.md"
    assert fixture.exists()
    assert "| 排名 | 公司名称 | 国家/地区 | 营业收入(百万美元) | 利润(百万美元) |" in (
        fixture.read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"questions": []},
        {"questions": [{"id": "a", "question": "", "answerable": False}]},
        {
            "questions": [
                {"id": "a", "question": "q", "expected_facts": ["x"]},
                {"id": "a", "question": "q2", "answerable": False},
            ]
        },
        {"questions": [{"id": "a", "question": "q", "expected_facts": ["x"], "answerable": "yes"}]},
        {"questions": [{"id": "a", "question": "q"}]},
        {"questions": [{"id": "a", "question": "q", "expected_sources": "doc.md"}]},
        {
            "questions": [
                {
                    "id": "a",
                    "question": "q",
                    "expected_facts": ["x"],
                    "expected_mode": "sql",
                }
            ]
        },
        {
            "questions": [
                {
                    "id": "a",
                    "question": "q",
                    "expected_facts": ["x"],
                    "category": 123,
                }
            ]
        },
    ],
)
def test_invalid_eval_sets_are_rejected(tmp_path: Path, payload: dict[str, object]) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError):
        load_eval_set(path)


def test_missing_or_invalid_json_eval_set_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="无法读取"):
        load_eval_set(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        load_eval_set(bad)
