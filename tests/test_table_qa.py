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
        "深圳的区号是多少",
        "RAG 的典型流程是什么？",
        "今天北京天气怎么样？",
    ],
)
def test_detect_intent_ignores_regular_rag_questions(question: str) -> None:
    assert detect_intent(question) is None


def test_detect_intent_recognizes_entity_rank_lookup() -> None:
    intent = detect_intent("阿里巴巴在财富中国500强排第几？")

    assert intent is not None
    assert intent.kind == "lookup"
    assert intent.entity == "阿里巴巴"


@pytest.mark.parametrize(
    ("question", "kind", "group_by"),
    [
        (
            "2026财富世界500强，美国、中国、日本分别上榜多少家企业",
            "count",
            True,
        ),
        ("2026世界500强中美国、中国、日本分别有几家企业", "count", True),
        ("2026世界500强中美国、中国、日本企业数量分别是多少", "count", True),
        ("2026世界500强按国家统计上榜企业数量", "count", True),
        ("2026世界500强各国分别有多少家企业", "count", True),
        ("2026世界500强美国、中国、日本企业的利润总额分别是多少", "sum", True),
        ("2026世界500强美国、中国、日本企业的平均营业收入分别是多少", "avg", True),
        ("2026世界500强美国、中国、日本分别有哪些企业", "list", True),
        (
            "2026世界500强里有哪些中国企业，他们的公司名字和营业收入各是多少",
            "list",
            False,
        ),
        ("2026世界500强中国企业的营业收入总额是多少", "sum", False),
    ],
)
def test_detect_intent_marks_breakdown_queries(question: str, kind: str, group_by: bool) -> None:
    intent = detect_intent(question)

    assert intent is not None
    assert intent.kind == kind
    assert intent.group_by is group_by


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


def test_superlative_top_quantifier_sorts_and_limits_results() -> None:
    table = _country_table()

    outcome = answer_table_question(
        "2026世界500强中营业收入最高的两家公司，列出名称和营业收入", [table]
    )
    digit = answer_table_question(
        "2026世界500强中营业收入最高的2家公司，列出名称和营业收入", [table]
    )

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 2
    assert "| 公司名称 | 营业收入(百万美元) |" in outcome.answer
    assert "| 中国甲公司 | 600 |" in outcome.answer
    assert "| 美国甲公司 | 500 |" in outcome.answer
    assert "| 美国乙公司 |" not in outcome.answer
    assert digit is not None and digit.row_count == 2


def test_existence_query_answers_yes_or_no_without_dumping_whole_table() -> None:
    table = _country_table()

    present = answer_table_question("中国甲公司是否在2026世界500强名单里", [table])
    missing = answer_table_question("字节跳动是否在2026世界500强名单里", [table])

    assert present is not None
    assert present.mode == "rule"
    assert present.row_count == 1
    assert present.answer.startswith("是。")
    assert "中国甲公司" in present.answer
    assert missing is not None
    assert missing.mode == "rule"
    assert missing.row_count == 0
    assert missing.answer.startswith("否。")
    assert "未在" in missing.answer
    assert "字节跳动" in missing.answer
    assert "| 排名 |" not in missing.answer


def test_year_context_does_not_trigger_numeric_filter_list() -> None:
    table = _table(
        ("排名", "公司名称", "营业收入(百万美元)"),
        [
            ("3", "国家电网有限公司", "555,371.4"),
            ("86", "中国南方电网有限责任公司", "118,796.7"),
        ],
        heading="2026 世界500强 > 二、完整榜单（1—500）",
    )
    question = "国网在2026财富世界500强里的排名和营业收入是多少"

    intent = detect_intent(question)
    outcome = answer_table_question(question, [table])

    assert intent is not None
    assert intent.kind == "lookup"
    assert intent.entity == "国网"
    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 1
    assert "| 3 | 国家电网有限公司 | 555,371.4 |" in outcome.answer
    assert "中国南方电网有限责任公司" not in outcome.answer
    assert "符合条件的记录共 500 条" not in outcome.answer


def test_entity_lookup_respects_requested_list_name() -> None:
    world = _table(
        ("排名", "公司名称", "营业收入(百万美元)"),
        [("10", "中国石油天然气集团有限公司", "401,927")],
        heading="2026 年《财富》世界 500 强排行榜（完整榜单） > 二、完整榜单（1—500）",
        source="world.md",
    )
    china = _table(
        ("排名", "公司名称", "营业收入(百万美元)"),
        [("2", "中国石油天然气集团有限公司", "401,927")],
        heading="2026 年《财富》中国 500 强排行榜（完整榜单） > 二、完整榜单（1—500）",
        source="china.md",
        table_index=1,
    )

    world_out = answer_table_question(
        "中国石油天然气集团在2026财富世界500强里排第几", [world, china]
    )
    china_out = answer_table_question(
        "中国石油天然气集团在2026财富中国500强里排第几", [world, china]
    )

    assert world_out is not None
    assert "| 10 | 中国石油天然气集团有限公司 |" in world_out.answer
    assert "| 2 |" not in world_out.answer
    assert china_out is not None
    assert "| 2 | 中国石油天然气集团有限公司 |" in china_out.answer
    assert "| 10 |" not in china_out.answer


def test_multi_list_entity_lookup_routes_to_llm_sql() -> None:
    tables = [
        _table(
            ("排名", "公司名称", "营业收入(百万美元)"),
            [("81", "华为投资控股有限公司", "122,562.7")],
            heading="2026 年《财富》世界 500 强排行榜（完整榜单） > 二、完整榜单（1—500）",
            source="world.md",
        ),
        _table(
            ("排名", "公司名称", "营业收入(百万美元)"),
            [("21", "华为投资控股有限公司", "122,562.7")],
            heading="2026 年《财富》中国 500 强排行榜（完整榜单） > 二、完整榜单（1—500）",
            source="china.md",
            table_index=1,
        ),
    ]
    question = "华为在2026世界500强和中国500强中的排名分别是多少"
    llm = FakeLLM('SELECT "排名", "公司名称" FROM t0 WHERE "公司名称" LIKE \'%华为%\'')

    intent = detect_intent(question)
    outcome = answer_table_question(question, tables, llm=llm)

    assert intent is not None
    assert intent.kind == "query"
    assert intent.entity == "华为"
    assert outcome is not None
    assert outcome.mode == "llm"
    assert len(llm.calls) == 1


def test_entity_lookup_answers_rank_without_extra_unverified_claims() -> None:
    table = _table(
        ("排名", "公司名称", "营业收入(百万美元)"),
        [("10", "中国石油天然气集团有限公司", "401,927")],
        heading="2026 世界500强 > 二、完整榜单（1—500）",
    )

    outcome = answer_table_question("中国石油天然气集团在2026财富世界500强里排第几", [table])

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 1
    assert "| 10 | 中国石油天然气集团有限公司 |" in outcome.answer
    assert "第 3 位" not in outcome.answer


def test_abbreviated_company_name_matches_by_subsequence() -> None:
    table = _table(
        ("排名", "公司名称", "营业收入(百万美元)"),
        [("83", "中国海洋石油集团有限公司", "120,914.5")],
        heading="2026 世界500强 > 二、完整榜单（1—500）",
    )

    outcome = answer_table_question("中国海油是否进入2026世界500强，排名多少", [table])

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 1
    assert outcome.answer.startswith("是。")
    assert "| 排名 | 公司名称 |" in outcome.answer
    assert "| 83 | 中国海洋石油集团有限公司 |" in outcome.answer


def test_top_subset_question_filters_rank_prefix_without_dumping_table() -> None:
    table = _country_table()

    found = answer_table_question("2026世界500强前4名中有没有中国企业", [table])
    listed = answer_table_question("2026世界500强前4名中有哪些中国企业", [table])
    counted = answer_table_question("2026世界500强前4名中中国企业有多少家", [table])

    for outcome in (found, listed):
        assert outcome is not None
        assert outcome.mode == "rule"
        assert outcome.row_count == 1
        assert "| 4 | 中国甲公司 |" in outcome.answer
        assert "| 5 | 中国乙公司 |" not in outcome.answer
        assert "| 1 | 美国甲公司 |" not in outcome.answer
    assert counted is not None
    assert "共有 1 条" in counted.answer


def test_existence_plus_attribute_lookup_finds_city_and_area_code() -> None:
    city = _table(
        ("序号", "城市", "区号", "类型"),
        [
            ("1", "鹤岗市", "0468", "地级市"),
            ("2", "哈尔滨市", "0451", "地级市"),
        ],
        heading="全国地级行政区电话区号全表 > 三、各省份地级行政区明细 > 黑龙江省（13 个）",
        source="cities.md",
    )

    outcome = answer_table_question("有没有叫鹤岗市的城市，区号是多少", [city])
    name_only = answer_table_question("有没有叫鹤岗市的城市", [city])

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 1
    assert outcome.answer.startswith("是。")
    assert "| 城市 | 区号 |" in outcome.answer
    assert "| 鹤岗市 | 0468 |" in outcome.answer
    assert name_only is not None
    assert name_only.row_count == 1
    assert "鹤岗市" in name_only.answer


def test_numeric_rank_range_and_unit_conversion_filters() -> None:
    country = _country_table()
    rankings = _ranking_tables()

    ranged = answer_table_question("2026世界500强中排名在1到3名之间的公司有哪些", [country])
    unit_converted = answer_table_question(
        "2026中国500强中营业收入超过5000亿美元的公司有哪些", rankings
    )

    assert ranged is not None
    assert ranged.mode == "rule"
    assert ranged.row_count == 3
    assert "| 1 | 美国甲公司 |" in ranged.answer
    assert "| 2 | 美国乙公司 |" in ranged.answer
    assert "| 3 | 美国丙公司 |" in ranged.answer
    assert "| 4 | 中国甲公司 |" not in ranged.answer
    assert unit_converted is not None
    assert unit_converted.mode == "rule"
    assert unit_converted.row_count == 1
    assert "国家电网有限公司" in unit_converted.answer
    assert "中国石油天然气集团有限公司" not in unit_converted.answer


def test_unparsed_comparison_falls_back_to_llm_sql() -> None:
    tables = _ranking_tables()
    llm = FakeLLM(
        'SELECT "排名", "公司名称" FROM t0 '
        'WHERE "营业收入(百万美元)" > "利润(百万美元)" ORDER BY "排名"'
    )

    without_llm = answer_table_question("2026中国500强中营业收入超过利润的公司有哪些", tables)
    with_llm = answer_table_question("2026中国500强中营业收入超过利润的公司有哪些", tables, llm=llm)

    assert without_llm is None
    assert with_llm is not None
    assert with_llm.mode == "llm"
    assert with_llm.row_count == 3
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


def _country_table() -> StructuredTable:
    return _table(
        ("排名", "公司名称", "国家/地区", "营业收入(百万美元)", "利润(百万美元)"),
        [
            ("1", "美国甲公司", "美国", "500", "50"),
            ("2", "美国乙公司", "美国", "400", "-30"),
            ("3", "美国丙公司", "美国", "300", "20"),
            ("4", "中国甲公司", "中国", "600", "60"),
            ("5", "中国乙公司", "中国", "200", "40"),
            ("6", "日本甲公司", "日本", "350", "35"),
        ],
        heading="2026 世界500强 > 二、完整榜单（1—500）",
        source="world.md",
    )


def test_grouped_count_lists_each_country_instead_of_combined_total() -> None:
    table = _country_table()

    outcome = answer_table_question("2026世界500强，美国、中国、日本分别上榜多少家企业", [table])
    without_company_word = answer_table_question(
        "2026世界500强，美国、中国、日本分别有多少家", [table]
    )

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 3
    assert "| 国家/地区 | 企业数 |" in outcome.answer
    assert "| 美国 | 3 |" in outcome.answer
    assert "| 中国 | 2 |" in outcome.answer
    assert "| 日本 | 1 |" in outcome.answer
    assert "共 3 组，合计 6 条" in outcome.answer
    assert "符合条件的记录共有 6 条" not in outcome.answer
    assert without_company_word is not None
    assert "| 美国 | 3 |" in without_company_word.answer
    assert "| 中国 | 2 |" in without_company_word.answer
    assert "| 日本 | 1 |" in without_company_word.answer


def test_grouped_sum_and_average_use_grouped_aggregation() -> None:
    table = _country_table()

    summed = answer_table_question("2026世界500强美国、中国、日本企业的利润总额分别是多少", [table])
    averaged = answer_table_question(
        "2026世界500强美国、中国、日本企业的平均营业收入分别是多少", [table]
    )

    assert summed is not None
    assert "| 国家/地区 | 利润(百万美元)合计 |" in summed.answer
    assert "| 中国 | 100 |" in summed.answer
    assert "| 美国 | 40 |" in summed.answer
    assert "| 日本 | 35 |" in summed.answer
    assert averaged is not None
    assert "| 国家/地区 | 营业收入(百万美元)平均 |" in averaged.answer
    assert "| 美国 | 400 |" in averaged.answer
    assert "| 中国 | 400 |" in averaged.answer
    assert "| 日本 | 350 |" in averaged.answer


def test_grouped_count_uses_preaggregated_measure_and_skips_summary_rows() -> None:
    table = _table(
        ("国家/地区", "上榜数量", "占比"),
        [
            ("美国", "2", "40%"),
            ("中国", "2", "40%"),
            ("日本", "1", "20%"),
            ("合计", "5", "100%"),
        ],
        heading="2026 世界500强 > 三、国家/地区分布",
        source="world.md",
    )

    outcome = answer_table_question("2026世界500强按国家统计上榜数量", [table])
    filtered = answer_table_question("2026世界500强美国、中国、日本分别有多少家", [table])

    assert outcome is not None
    assert "| 国家/地区 | 数量 |" in outcome.answer
    assert "| 美国 | 2 |" in outcome.answer
    assert "| 中国 | 2 |" in outcome.answer
    assert "| 日本 | 1 |" in outcome.answer
    assert "合计 | 5" not in outcome.answer
    assert "合计 5 条" in outcome.answer
    assert filtered is not None
    assert "| 美国 | 2 |" in filtered.answer
    assert "| 中国 | 2 |" in filtered.answer
    assert "| 日本 | 1 |" in filtered.answer
    assert "合计 5 条" in filtered.answer


def test_grouped_count_uses_mentioned_measure_column_for_city_statistics() -> None:
    table = _table(
        ("省级行政区", "地级行政区数", "其中地级市", "自治州/地区/盟"),
        [
            ("广东省", "21", "21", "0"),
            ("四川省", "21", "18", "3"),
        ],
        heading="全国地级行政区电话区号全表 > 一、各省地级行政区数量",
        source="cities.md",
    )

    outcome = answer_table_question("各省分别有多少个地级市", [table])

    assert outcome is not None
    assert "| 省级行政区 | 数量 |" in outcome.answer
    assert "| 广东省 | 21 |" in outcome.answer
    assert "| 四川省 | 18 |" in outcome.answer


def test_grouped_count_prefers_full_country_table_over_china_section() -> None:
    full = _country_table()
    china_section = _table(
        ("排名", "公司名称", "营业收入(百万美元)", "利润(百万美元)", "地区"),
        [
            ("4", "中国甲公司", "600", "60", "中国大陆/香港"),
            ("5", "中国乙公司", "200", "40", "中国台湾"),
        ],
        heading="2026 世界500强 > 四、中国上榜企业（122 家，含台湾地区）",
        source="world.md",
        table_index=1,
    )

    outcome = answer_table_question("2026世界500强按国家统计上榜企业数量", [full, china_section])

    assert outcome is not None
    assert "按“国家/地区”分组" in outcome.answer
    assert "| 美国 | 3 |" in outcome.answer
    assert "按“地区”分组" not in outcome.answer


def test_grouped_max_returns_top_company_per_group() -> None:
    table = _country_table()

    outcome = answer_table_question(
        "2026世界500强美国、中国、日本分别利润最高的公司是哪家", [table]
    )

    assert outcome is not None
    assert outcome.mode == "rule"
    assert outcome.row_count == 3
    assert "| 国家/地区 | 公司名称 | 利润(百万美元) |" in outcome.answer
    assert "| 美国 | 美国甲公司 | 50 |" in outcome.answer
    assert "| 中国 | 中国甲公司 | 60 |" in outcome.answer
    assert "| 日本 | 日本甲公司 | 35 |" in outcome.answer
    assert "按“国家/地区”分组统计“利润(百万美元)”最高" in outcome.answer


def test_grouped_question_with_no_safe_rule_falls_back_to_readonly_sql() -> None:
    table = _country_table()
    question = "2026世界500强美国、中国、日本企业分别有哪些"
    llm = FakeLLM('SELECT "国家/地区", "公司名称" FROM t0 ORDER BY "国家/地区", "排名"')

    without_llm = answer_table_question(question, [table])
    with_llm = answer_table_question(question, [table], llm=llm)

    assert without_llm is None
    assert with_llm is not None
    assert with_llm.mode == "llm"
    assert "| 国家/地区 | 公司名称 |" in with_llm.answer
    assert "GROUP BY" in llm.calls[0][0]
    assert "分别" in llm.calls[0][1]


def test_llm_sql_allows_safe_window_functions_for_grouped_top() -> None:
    table = _country_table()
    llm = FakeLLM(
        'SELECT "国家/地区", "公司名称", "营业收入(百万美元)" FROM ('
        'SELECT "国家/地区", "公司名称", "营业收入(百万美元)", '
        'ROW_NUMBER() OVER (PARTITION BY "国家/地区" '
        'ORDER BY "营业收入(百万美元)" DESC) AS rn FROM t0'
        ') WHERE rn <= 2 ORDER BY "国家/地区", rn'
    )

    outcome = answer_table_question("2026世界500强美国、中国、日本分别前2名公司", [table], llm=llm)

    assert outcome is not None
    assert outcome.mode == "llm"
    assert outcome.row_count == 5
    assert "| 美国 | 美国甲公司 | 500 |" in outcome.answer
