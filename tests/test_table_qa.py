from __future__ import annotations

import hashlib

import pytest

from local_rag.table_qa import (
    TableIntent,
    answer_table_question,
    detect_intent,
    rank_tables,
)
from local_rag.tables import StructuredTable, infer_column_type


class FakeLLM:
    def __init__(self, answer: str = "SELECT 1") -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.answer


def _table(
    columns: tuple[str, ...],
    rows: list[tuple[str, ...]],
    *,
    heading: str,
    source: str = "rank.md",
    table_index: int = 0,
) -> StructuredTable:
    column_types = tuple(
        infer_column_type([row[index] for row in rows]) for index in range(len(columns))
    )
    raw = f"{source}\0{table_index}\0{heading}\0{columns}\0{rows}".encode()
    return StructuredTable(
        id=hashlib.sha256(raw).hexdigest()[:16],
        source=source,
        table_index=table_index,
        heading=heading,
        start_char=0,
        end_char=100,
        columns=columns,
        rows=tuple(rows),
        column_types=column_types,
    )


def _ranking_tables() -> list[StructuredTable]:
    full = _table(
        ("排名", "公司名称", "营业收入(百万美元)", "利润(百万美元)"),
        [
            ("1", "国家电网有限公司", "555,371.4", "11,116.2"),
            ("2", "中国石油天然气集团有限公司", "401,927", "21,159.2"),
            ("3", "亏损测试有限公司", "100,000", "-500"),
        ],
        heading="2026 中国500强 > 二、完整榜单（1—500）",
        table_index=0,
    )
    fresh = _table(
        ("排名", "公司名称", "营业收入(百万美元)", "利润(百万美元)"),
        [("87", "奇瑞汽车股份有限公司", "41,778", "2,646.1")],
        heading="2026 中国500强 > 五、新上榜公司",
        table_index=1,
    )
    return [full, fresh]


def _world_china_table() -> StructuredTable:
    return _table(
        ("排名", "公司名称", "营业收入(百万美元)", "利润(百万美元)", "地区"),
        [
            ("3", "国家电网有限公司", "555,371.4", "11,116.2", "中国大陆/香港"),
            ("10", "中国石油天然气集团有限公司", "401,927", "21,159.2", "中国大陆/香港"),
            ("23", "鸿海精密工业股份有限公司", "260,083.6", "6,077.7", "台湾地区"),
        ],
        heading="2026 世界500强 > 四、中国上榜企业（122 家，含台湾地区）",
        source="world.md",
    )


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("2026世界500强里有哪些中国企业", "list"),
        ("2026世界500强有多少家中国企业", "count"),
        ("中国500强中营业收入总额是多少", "sum"),
        ("中国500强平均利润是多少", "avg"),
        ("中国500强中营业收入最高的公司", "max"),
        ("中国500强中利润最低的公司", "min"),
        ("2026世界500强前10名公司", "top"),
        ("2026世界500强前十名公司", "top"),
        ("2026世界500强中排名第3的公司", "rank"),
        ("统计一下中国500强", "query"),
    ],
)
def test_detect_intent_recognizes_table_question_patterns(question: str, kind: str) -> None:
    intent = detect_intent(question)

    assert intent is not None
    assert intent.kind == kind
    if kind == "top":
        assert intent.limit == 10


@pytest.mark.parametrize(
    "question",
    [
        "国家电网在财富中国500和世界500榜单分别是什么情况",
        "阿里巴巴在财富中国500强排第几？",
        "深圳的区号是多少",
        "RAG 的典型流程是什么？",
        "今天北京天气怎么样？",
    ],
)
def test_detect_intent_ignores_regular_rag_questions(question: str) -> None:
    assert detect_intent(question) is None


def test_table_selection_prefers_full_ranking_over_derived_section() -> None:
    tables = _ranking_tables()

    outcome = answer_table_question("2026中国500强中营业收入最高的公司", tables)

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 1
    assert outcome.tables[0].heading.endswith("二、完整榜单（1—500）")
    assert "国家电网有限公司" in outcome.answer
    assert "555,371.4" in outcome.answer
    assert "奇瑞汽车股份有限公司" not in outcome.answer
    assert outcome.answer.rstrip().endswith("以上数据来自 [1]。")


def test_list_query_returns_all_rows_and_requested_columns() -> None:
    table = _world_china_table()

    outcome = answer_table_question(
        "2026世界500强里有哪些中国企业，他们的公司名字和营业收入各是多少",
        [table],
    )

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 3
    assert "| 公司名称 | 营业收入(百万美元) |" in outcome.answer
    assert "| 排名 |" not in outcome.answer
    for company in ("国家电网有限公司", "中国石油天然气集团有限公司", "鸿海精密工业股份有限公司"):
        assert company in outcome.answer
    assert outcome.answer.count("\n| ") >= 5


def test_count_and_sum_and_average_queries() -> None:
    table = _world_china_table()

    count = answer_table_question("2026世界500强有多少家中国企业", [table])
    total = answer_table_question("2026世界500强中国企业的营业收入总额是多少", [table])
    average = answer_table_question("2026世界500强中国企业的平均营业收入是多少", [table])

    assert count is not None and count.row_count == 3
    assert "共有 3 条" in count.answer
    assert total is not None and "1,217,382" in total.answer
    assert total.row_count == 3
    assert average is not None
    assert "405,794" in average.answer
    assert "3 条记录" in average.answer


def test_max_min_top_and_rank_queries() -> None:
    table = _world_china_table()

    highest = answer_table_question("2026世界500强中营业收入最高的公司", [table])
    lowest = answer_table_question("2026世界500强中利润最低的公司", [table])
    top = answer_table_question("2026世界500强前2名公司", [table])
    rank = answer_table_question("2026世界500强中排名第10的公司", [table])

    assert highest is not None and "国家电网有限公司" in highest.answer
    assert lowest is not None and "鸿海精密工业股份有限公司" in lowest.answer
    assert "中国石油天然气集团有限公司" not in lowest.answer
    assert top is not None and top.row_count == 2
    assert top.answer.index("国家电网有限公司") < top.answer.index("中国石油天然气集团有限公司")
    assert rank is not None and rank.row_count == 1
    assert "中国石油天然气集团有限公司" in rank.answer


def test_negative_profit_filter_and_categorical_filter() -> None:
    tables = _ranking_tables()
    world = _table(
        ("排名", "公司名称", "国家/地区", "营业收入(百万美元)", "利润(百万美元)"),
        [
            ("1", "美国甲公司", "美国", "500", "50"),
            ("2", "美国乙公司", "美国", "400", "-30"),
            ("3", "中国丙公司", "中国", "300", "30"),
        ],
        heading="2026 世界500强 > 二、完整榜单（1—500）",
        source="world.md",
    )

    losses = answer_table_question("2026世界500强中利润为负的企业有哪些", [world])
    american = answer_table_question("2026世界500强美国企业有哪些", [world])
    ranked_losses = answer_table_question("2026中国500强中亏损企业有哪些", tables)

    assert losses is not None and losses.row_count == 1
    assert "美国乙公司" in losses.answer
    assert "美国甲公司" not in losses.answer
    assert american is not None and american.row_count == 2
    assert "美国甲公司" in american.answer and "中国丙公司" not in american.answer
    assert ranked_losses is not None and "亏损测试有限公司" in ranked_losses.answer


def test_numeric_values_in_question_are_not_treated_as_categorical_filters() -> None:
    table = _world_china_table()

    outcome = answer_table_question("2026世界500强有多少家公司", [table])

    assert outcome is not None
    assert outcome.row_count == 3


def test_summary_rows_are_excluded_from_aggregate_queries() -> None:
    table = _table(
        ("国家/地区", "上榜数量", "占比"),
        [("美国", "2", "50%"), ("中国", "1", "25%"), ("合计", "3", "75%")],
        heading="2026 世界500强 > 三、国家/地区分布",
    )

    outcome = answer_table_question("2026世界500强中哪个国家的上榜企业最多", [table])

    assert outcome is not None
    assert outcome.row_count == 1
    assert "美国" in outcome.answer
    assert "合计" not in outcome.answer


def test_unsupported_comparison_uses_llm_sql_fallback() -> None:
    tables = _ranking_tables()
    llm = FakeLLM(
        'SELECT "排名", "公司名称" FROM t0 WHERE "营业收入(百万美元)" > 500000 ORDER BY "排名"'
    )

    without_llm = answer_table_question("2026中国500强中营业收入超过500000的公司有哪些", tables)
    with_llm = answer_table_question(
        "2026中国500强中营业收入超过500000的公司有哪些", tables, llm=llm
    )

    assert without_llm is None
    assert with_llm is not None
    assert with_llm.mode == "llm"
    assert with_llm.row_count == 1
    assert "国家电网有限公司" in with_llm.answer
    assert "以上数据来自 [1]。" in with_llm.answer
    assert len(llm.calls) == 1
    assert "表 t0" in llm.calls[0][1]


def test_llm_sql_code_fence_is_cleaned_and_sql_is_validated() -> None:
    table = _world_china_table()
    llm = FakeLLM(
        '```sql\nSELECT "公司名称", "营业收入(百万美元)" FROM t0 ORDER BY "排名" LIMIT 1\n```'
    )

    outcome = answer_table_question("统计2026世界500强中国企业的营业收入", [table], llm=llm)

    assert outcome is not None
    assert outcome.mode == "llm"
    assert "国家电网有限公司" in outcome.answer


@pytest.mark.parametrize(
    "bad_sql",
    [
        "NO_SQL",
        "DROP TABLE t0",
        "SELECT * FROM t0; DROP TABLE t0",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM unknown_table",
        "WITH x AS (SELECT 1) DELETE FROM t0",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA table_info(t0)",
        "SELECT load_extension('evil')",
    ],
)
def test_llm_sql_safety_rejects_non_readonly_or_unknown_queries(bad_sql: str) -> None:
    table = _world_china_table()
    llm = FakeLLM(bad_sql)

    outcome = answer_table_question("统计2026世界500强中国企业的营业收入", [table], llm=llm)

    assert outcome is None


def test_ranking_ignores_unrelated_rag_question() -> None:
    table = _ranking_tables()[0]
    intent = TableIntent(kind="list")

    ranked = rank_tables("语料很大时 FAISS 可以改用哪些近似索引？", [table], intent)
    outcome = answer_table_question("语料很大时 FAISS 可以改用哪些近似索引？", [table])
    year_only = answer_table_question("2026年有哪些科技趋势？", [table])
    company_only = answer_table_question("2026年有哪些公司？", [table])

    assert ranked == []
    assert outcome is None
    assert year_only is None
    assert company_only is None


def test_generic_who_question_is_not_treated_as_table_list_intent() -> None:
    assert detect_intent("2026年世界杯冠军是谁？") is None
