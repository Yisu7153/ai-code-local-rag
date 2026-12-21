"""RAG 效果评测：Recall@k、MRR、事实覆盖、引用与兜底指标。"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .models import RAGAnswer

VALID_EXPECTED_MODES = frozenset({"rag", "structured"})
_REFUSAL_MARKERS = (
    "根据已有资料无法回答",
    "无法回答该问题",
    "资料中未",
    "资料未提供",
    "资料不足",
)


class AskPipeline(Protocol):
    def ask(self, question: str, *, top_k: int | None = None) -> RAGAnswer: ...


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    id: str
    question: str
    answerable: bool = True
    expected_sources: tuple[str, ...] = ()
    expected_facts: tuple[str, ...] = ()
    category: str = ""
    expected_mode: str | None = None


@dataclass(frozen=True, slots=True)
class EvalSet:
    name: str
    questions: tuple[EvalQuestion, ...]


@dataclass(slots=True)
class QuestionResult:
    id: str
    question: str
    answerable: bool
    answer: str
    fallback: bool
    retrieved_sources: list[str]
    cited_sources: list[str]
    recall: float | None
    reciprocal_rank: float | None
    hit_at_1: bool | None
    fact_coverage: float | None
    cited_source_recall: float | None
    has_valid_citation: bool | None
    fallback_correct: bool | None
    category: str = ""
    mode: str = "rag"
    expected_mode: str | None = None
    mode_correct: bool | None = None


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    name: str
    total: int
    answerable_count: int
    unanswerable_count: int
    mean_recall: float | None
    mrr: float | None
    hit_at_1: float | None
    mean_fact_coverage: float | None
    mean_cited_source_recall: float | None
    citation_valid_rate: float | None
    fallback_accuracy: float | None
    expected_mode_accuracy: float | None = None
    category_counts: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class EvaluationReport:
    name: str
    results: list[QuestionResult]

    def summary(self) -> EvaluationSummary:
        answerable = [item for item in self.results if item.answerable]
        unanswerable = [item for item in self.results if not item.answerable]
        category_counts = dict(
            sorted(Counter(item.category or "未分类" for item in self.results).items())
        )
        return EvaluationSummary(
            name=self.name,
            total=len(self.results),
            answerable_count=len(answerable),
            unanswerable_count=len(unanswerable),
            mean_recall=_mean(item.recall for item in answerable),
            mrr=_mean(item.reciprocal_rank for item in answerable),
            hit_at_1=_rate(item.hit_at_1 for item in answerable),
            mean_fact_coverage=_mean(item.fact_coverage for item in answerable),
            mean_cited_source_recall=_mean(item.cited_source_recall for item in answerable),
            citation_valid_rate=_rate(item.has_valid_citation for item in answerable),
            fallback_accuracy=_rate(item.fallback_correct for item in unanswerable),
            expected_mode_accuracy=_rate(item.mode_correct for item in self.results),
            category_counts=category_counts,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "summary": asdict(self.summary()),
            "results": [asdict(item) for item in self.results],
        }


def _mean(values: Any) -> float | None:
    present = [float(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _rate(values: Any) -> float | None:
    present = [bool(value) for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lower()


def _matches_any(expected: tuple[str, ...], candidate: str) -> bool:
    normalized_candidate = _normalize_path(candidate)
    return any(_normalize_path(item) in normalized_candidate for item in expected)


def _source_metrics(
    expected: tuple[str, ...],
    retrieved: list[str],
    cited: list[str],
) -> tuple[float | None, float | None, bool | None, float | None]:
    if not expected:
        return None, None, None, None
    recall = sum(1 for item in expected if any(_matches_any((item,), c) for c in retrieved)) / len(
        expected
    )
    first_rank = next(
        (
            rank
            for rank, candidate in enumerate(retrieved, start=1)
            if _matches_any(expected, candidate)
        ),
        None,
    )
    reciprocal_rank = 1.0 / first_rank if first_rank is not None else 0.0
    hit_at_1 = bool(retrieved) and _matches_any(expected, retrieved[0])
    cited_recall = sum(
        1 for item in expected if any(_matches_any((item,), c) for c in cited)
    ) / len(expected)
    return recall, reciprocal_rank, hit_at_1, cited_recall


def _fact_coverage(expected_facts: tuple[str, ...], answer: str) -> float | None:
    if not expected_facts:
        return None
    normalized_answer = _normalize_text(answer)
    hits = sum(1 for fact in expected_facts if _normalize_text(fact) in normalized_answer)
    return hits / len(expected_facts)


def _is_explicit_refusal(answer: str) -> bool:
    normalized = _normalize_text(answer)
    return any(marker in normalized for marker in _REFUSAL_MARKERS)


def evaluate_question(question: EvalQuestion, answer: RAGAnswer) -> QuestionResult:
    retrieved = [source.source for source in answer.sources]
    cited = [
        answer.sources[index - 1].source
        for index in answer.cited_indices
        if 1 <= index <= len(answer.sources)
    ]

    if question.answerable:
        recall, reciprocal_rank, hit_at_1, cited_recall = _source_metrics(
            question.expected_sources, retrieved, cited
        )
        fact_coverage = _fact_coverage(question.expected_facts, answer.answer)
        has_valid_citation: bool | None = (not answer.fallback) and bool(cited)
        fallback_correct: bool | None = None
    else:
        recall = reciprocal_rank = hit_at_1 = cited_recall = fact_coverage = None
        has_valid_citation = None
        fallback_correct = bool(answer.fallback) or _is_explicit_refusal(answer.answer)

    mode_correct = None if question.expected_mode is None else answer.mode == question.expected_mode
    return QuestionResult(
        id=question.id,
        question=question.question,
        answerable=question.answerable,
        answer=answer.answer,
        fallback=answer.fallback,
        retrieved_sources=retrieved,
        cited_sources=cited,
        recall=recall,
        reciprocal_rank=reciprocal_rank,
        hit_at_1=hit_at_1,
        fact_coverage=fact_coverage,
        cited_source_recall=cited_recall,
        has_valid_citation=has_valid_citation,
        fallback_correct=fallback_correct,
        category=question.category,
        mode=answer.mode,
        expected_mode=question.expected_mode,
        mode_correct=mode_correct,
    )


def run_evaluation(
    pipeline: AskPipeline,
    eval_set: EvalSet,
    *,
    top_k: int | None = None,
) -> EvaluationReport:
    results = [
        evaluate_question(question, pipeline.ask(question.question, top_k=top_k))
        for question in eval_set.questions
    ]
    return EvaluationReport(name=eval_set.name, results=results)


def _string_list(raw: object, field_name: str, question_id: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise ValueError(f"问题 {question_id} 的 {field_name} 必须是非空字符串列表")
    return tuple(item.strip() for item in raw)


def load_eval_set(path: str | Path) -> EvalSet:
    eval_path = Path(path)
    try:
        raw = json.loads(eval_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"无法读取评测集 {eval_path}：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"评测集 {eval_path} 不是有效的 JSON：{exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError("评测集顶层必须是 JSON 对象")
    name = raw.get("name", eval_path.stem)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("评测集 name 必须是非空字符串")
    questions_raw = raw.get("questions")
    if not isinstance(questions_raw, list) or not questions_raw:
        raise ValueError("评测集 questions 必须是非空数组")

    questions: list[EvalQuestion] = []
    seen_ids: set[str] = set()
    for position, item in enumerate(questions_raw, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {position} 个问题必须是 JSON 对象")
        question_id = item.get("id", f"q{position}")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"第 {position} 个问题的 id 必须是非空字符串")
        question_id = question_id.strip()
        if question_id in seen_ids:
            raise ValueError(f"问题 id 重复：{question_id}")
        seen_ids.add(question_id)

        question_text = item.get("question")
        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(f"问题 {question_id} 的 question 不能为空")
        answerable = item.get("answerable", True)
        if type(answerable) is not bool:
            raise ValueError(f"问题 {question_id} 的 answerable 必须是 true 或 false")
        expected_sources = _string_list(
            item.get("expected_sources"), "expected_sources", question_id
        )
        expected_facts = _string_list(item.get("expected_facts"), "expected_facts", question_id)
        if answerable and not expected_sources and not expected_facts:
            raise ValueError(
                f"可回答问题 {question_id} 至少需要 expected_sources 或 expected_facts 之一"
            )
        category_raw = item.get("category", "")
        if not isinstance(category_raw, str):
            raise ValueError(f"问题 {question_id} 的 category 必须是字符串")
        expected_mode_raw = item.get("expected_mode")
        if expected_mode_raw is not None:
            if (
                not isinstance(expected_mode_raw, str)
                or expected_mode_raw not in VALID_EXPECTED_MODES
            ):
                raise ValueError(f"问题 {question_id} 的 expected_mode 必须是 rag 或 structured")
        questions.append(
            EvalQuestion(
                id=question_id,
                question=question_text.strip(),
                answerable=answerable,
                expected_sources=expected_sources,
                expected_facts=expected_facts,
                category=category_raw.strip(),
                expected_mode=expected_mode_raw,
            )
        )

    return EvalSet(name=name.strip(), questions=tuple(questions))


def _percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _number(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3f}"


def format_report(report: EvaluationReport) -> str:
    summary = report.summary()
    lines = [
        f"评测集：{summary.name}",
        f"问题数：{summary.total}（可回答 {summary.answerable_count}，"
        f"不可回答 {summary.unanswerable_count}）",
    ]
    if summary.category_counts:
        coverage = "，".join(
            f"{category} {count}" for category, count in summary.category_counts.items()
        )
        lines.append(f"分类覆盖：{coverage}")
    lines.extend(["", "逐题结果："])
    for item in report.results:
        if item.answerable:
            detail = (
                f"Recall@k={_percent(item.recall)} MRR={_number(item.reciprocal_rank)} "
                f"事实覆盖={_percent(item.fact_coverage)} "
                f"引用来源覆盖={_percent(item.cited_source_recall)} "
                f"有效引用={'是' if item.has_valid_citation else '否'}"
            )
        else:
            detail = f"正确兜底={'是' if item.fallback_correct else '否'}"
        mode_suffix = f" 模式={item.mode}" if item.expected_mode else ""
        category_prefix = f"[{item.category}]" if item.category else ""
        lines.append(f"- [{item.id}]{category_prefix} {item.question} → {detail}{mode_suffix}")

    lines.extend(
        [
            "",
            "汇总：",
            f"  平均 Recall@k：{_percent(summary.mean_recall)}",
            f"  MRR：{_number(summary.mrr)}",
            f"  Hit@1：{_percent(summary.hit_at_1)}",
            f"  平均事实覆盖：{_percent(summary.mean_fact_coverage)}",
            f"  引用来源覆盖率：{_percent(summary.mean_cited_source_recall)}",
            f"  有效引用率：{_percent(summary.citation_valid_rate)}",
            f"  无答案问题兜底准确率：{_percent(summary.fallback_accuracy)}",
            f"  期望回答模式准确率：{_percent(summary.expected_mode_accuracy)}",
        ]
    )
    return "\n".join(lines)
