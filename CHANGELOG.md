# Changelog

本项目的变化记录在此文件中，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased]

### Added

- Markdown 表格结构化：新增 `local_rag.tables`，从 `.md` / `.markdown` 抽取带完整数据行的表格（标题路径、列名、推断的 `TEXT`/`INTEGER`/`REAL` 类型、字符范围），持久化到索引目录的 `tables.json`，随 `ingest` 增量新增/更新/删除，并在 `ingest`/`status` 输出中统计表格数量。
- 结构化表格问答：新增 `local_rag.table_qa`，识别枚举、计数、合计、平均、最值、前 N、排名与分类/亏损筛选等意图，优先整份榜单主表并执行参数化只读 SQLite 查询；常见问题直接返回完整、带引用的确定性答案，不调用 LLM。
- 只读 LLM SQL 兜底：复杂比较、单位换算或分组统计等规则查询无法安全处理时，让 LLM 基于表结构生成单条 `SELECT`/`WITH`；通过 SQLite authorizer 仅放行只读操作与白名单函数，限制 2 秒执行时间和最多 1000 行，校验或执行失败自动回退文本 RAG。
- 新增配置 `STRUCTURED_QA_ENABLED`（默认 `true`）可整体关闭结构化路由；`ask --json` 新增 `mode` 字段（`rag` / `structured`），`status --json` 新增 `table_count`。
- 旧索引兼容：缺少 `tables.json` 时结构化路由不生效；执行一次 `ingest --rebuild` 后生成表格数据。
- 评测体系扩充：`EvalQuestion` 新增可选 `category` 与 `expected_mode`（`rag` / `structured`），报告新增分类覆盖与期望回答模式准确率；无答案问题除固定兜底外也认可模型明确拒答；示例评测集补充枚举、实体与来源覆盖，新增虚构演示语料 `eval/corpus/ranking_demo.md` 与 `eval/questions.structured.example.json`（覆盖枚举、统计、实体、普通事实和无答案问题），并补充对应单元测试。
- 收紧表格路由相关性阈值并移除过于宽泛的“是谁”意图词，避免仅因年份相同就把无关问题误路由到表格；修复评测演示集的无答案场景。
- 全库混合召回：向量候选之外，新增对全部片段（标题路径参与匹配）的字符 n-gram BM25 召回，并通过 RRF 与向量排名融合，使精确实体/关键词即使在向量 Top-K×3 之外也能被召回；新增 `FaissVectorStore.all_chunks()` 与 `similarities()` 以及 `fuse_rankings()`。
- 章节展开：对“全部/所有/列出/名单/有哪些/要点/总结”等穷举或总结类问题，自动将排名最高命中 Markdown 小节的同级片段补全到上下文，受新增配置 `SECTION_EXPANSION_MAX_CHUNKS`（默认 20，0 关闭）约束；小节超过预算时优先保留命中片段。
- 新增 `local_rag.retrieval` 单元测试覆盖全库 BM25、RRF 融合和章节展开，并补充 RAG 管道级召回与展开回归测试。

### Fixed

- 修复“国网在 2026 财富世界 500 强里的排名和营业收入是多少”被错误识别为列表查询并输出全部 500 行的问题：移除数值筛选线索中过于宽泛的“在 + 数字”匹配（如“在2026”），仅由真正的数值区间/比较条件触发。
- 修复“中国海油是否进入 2026 财富世界 500 强，排名多少”因简称与表中全称不完全一致而误答“否”的问题：实体存在性查询在精确子串未命中时支持按字符顺序的简称/缩写匹配（如“中国海油”→“中国海洋石油集团有限公司”），并返回排名、公司名称等匹配字段。
- 修复“2026 财富世界 500 强前 10 名中有没有中国企业”把“中国企业”当成实体“中国”并返回 116 行、以及“前 N 名中”被误当作 Top-N 排行的问题：存在性提取会过滤“中国企业/美国企业”等集合名词；“前 N 名中/里/内”解析为排名 ≤ N 的筛选条件，准确返回前 10 名中的 2 家中国企业。
- 修复“营收最高的 5 家中国企业”只返回 Top 1 的问题：新增“最高/最低/最多/最少等 + N 家/个/名”Top-N 量词识别，按指标排序并限制返回数量。
- 修复“字节跳动是否在 2026 财富世界 500 强名单里”因“名单”触发列表意图而输出全部 500 行的问题：新增实体存在性查询（`是否在…名单里`、`在不在`、`有没有叫…` 等），在表格中匹配实体后直接回答是/否或返回匹配行；找不到时明确回答否。
- 修复“排名在 100 到 150 名之间的中国企业”等范围/数值比较问题仅走 RAG 导致结果不完整的问题：新增数值区间与比较条件解析、列单位换算（亿/万/百万等）和空值/汇总行处理，支持列表、计数、分组等路径；无法安全解析的比较仍交给只读 LLM SQL 兜底，不再静默忽略条件。
- 修复“美国、中国、日本分别上榜多少家企业”等分组问题被多个 `LIKE ... OR` 筛选合并成单一总数（303）的缺陷：新增“分别/各/每个/按…统计/分布”分组意图识别与 `GROUP BY` 规则查询，支持按国家/地区、省份、城市、类型等维度分组计数/合计/平均/最值（含预汇总表计数列与汇总行排除），并逐组输出明细与合计；规则无法覆盖的分组前 N、分组列表等交给只读 LLM SQL，同时将 `ROW_NUMBER`/`RANK` 等安全窗口函数加入只读白名单，不再静默退化成错误总数。
- 修复 Markdown 切分在“标题/表格边界 + overlap”下产生的递减碎片：边界直接结束当前片段且下一片段从边界开始，不再回退重叠；仅含标题/分隔线的空壳片段不再入库。修复后需执行 `ingest --rebuild` 重新切分旧索引。
- 移除按 `chunk_index` 相邻跳过候选的去重规则，避免与序言/标题相邻的关键章节被误删；多文档多样性仍由 `MAX_CHUNKS_PER_DOC` 控制。
- 检索改为向量 + 关键词（字符 n-gram BM25）的 RRF 混合重排，改善大表格中具体实体行（如“阿里巴巴”）被序言/说明片段挤出的问题；`MAX_CHUNKS_PER_DOC` 默认改为 0（不限制）。

## [0.2.1] - 2026-12-18

### Fixed

- 修复 CI 中 `--help` 测试在终端着色环境下的 ANSI 转义序列断言失败：断言前先移除 ANSI 控制符。

## [0.2.0] - 2026-12-18

### Added

- 效果评测：新增 `local_rag.evaluation` 与 `scripts/evaluate.py`，支持固定评测集计算 Recall@k、MRR、Hit@1、事实覆盖、引用来源覆盖、有效引用率和兜底准确率；提供 `eval/questions.example.json` 示例集。
- Markdown 结构感知切分：按标题分节并记录标题路径，表格整块保留、超长表格按行切分；`Chunk`、`Citation`、`chunks.jsonl` 与引用输出新增可选 `heading` 字段，旧索引兼容（缺省为空字符串）。
- 检索多样性：先按 `TOP_K × 3`（上限 50）扩大候选，再限制每文档最多保留 `MAX_CHUNKS_PER_DOC`（默认 3，0 为不限）个片段并优先跳过相邻片段；多样化候选不足时用相邻片段补齐。
- 项目一致性测试：校验包版本、`pyproject.toml` 与 `CHANGELOG.md` 对齐，以及 `.env.example` 和 README 覆盖全部配置项。

### Changed

- 检索默认 `TOP_K` 从 4 调整为 8，多文档混合查询可召回更多候选片段；`ask(question, top_k=...)` 与 `--top-k` 仍可临时覆盖默认配置。
- 问答引用：解析答案中的 `[n]` 编号并校验范围，终端只展示被引用的来源；模型未标注引用时给出提示；`--json` 新增 `cited_sources`，`sources` 仍保留全部候选；越界引用写入 WARNING 日志。

### Fixed

- Windows 下 `--json` 重定向到文件或管道时固定按 UTF-8 输出，避免系统默认代码页（如 GBK）导致 JSON 无法被脚本按 UTF-8 解析。

## [0.1.0] - 2026-12-17

### Added

- 项目基线：`pyproject.toml`、`uv.lock`、`.gitignore`、`.env.example`、CI、MIT 许可证和文档骨架。
- 配置系统：`.env` / 环境变量加载、必填与可选分离、范围和跨字段校验、中文错误信息。
- 领域异常树与退出码（配置 3、文档 4、向量化 5、向量库 6、LLM 7）。
- 统一日志配置：只写 stderr，支持 DEBUG 到 ERROR 分级，`--verbose` 开启 DEBUG。
- 共享数据模型与完整的 `.env.example` 注释。
- 文档加载：递归扫描 TXT/Markdown，文件指纹（SHA-256、路径、大小、修改时间），二进制识别，UTF-8/BOM/charset-normalizer 编码兜底，权限、占用与超大文件跳过并给出原因。
- 文本切分：清洗零宽/控制字符，按段落、换行、句末标点和空格优先断句，支持 overlap；片段带稳定 ID、来源与字符起止位置。
- 本地 Embedding：懒加载 SentenceTransformer、HF 标准缓存与本地优先、下载超时/退避重试、`HF_HOME`/`HF_ENDPOINT` 在导入前生效、批量编码与归一化开关、下载/模型/内存错误分类。
- 向量库：FAISS `IndexFlatIP` + `vectors.npy` + `chunks.jsonl` + `documents.json` + `manifest.json` 持久化；按文档哈希增量新增/更新/删除，重建时忽略损坏索引；加载时校验模型、归一化设置、维度、计数和引用关系，损坏时提示 `ingest --rebuild`；使用字节序列化兼容 Windows 中文路径。
- LLM 客户端：抽象 `LLMClient` 接口与 OpenAI 兼容实现；SDK 鉴权、额度、模型不存在、限流、超时、连接失败逐类映射为中文提示；超时与重试参数透传 SDK，外层不重复重试；调试日志不记录密钥。
- RAG 流程：增量入库编排（未变复用、修改重嵌、删除清理、跳过保护）、批量嵌入与进度回调、相似度阈值过滤、外置提示词模板（`prompts/system.md`、`prompts/rag_user.md`）、编号引用（来源/片段位置/相似度）、无有效资料时返回固定兜底话术且不调用 LLM。
- CLI：`local-rag ingest / ask / status`，中文 `--help`，全局 `--verbose`，`--json` 结构化输出，分级退出码（3–7），入库批量进度条（stderr，JSON/非 TTY 自动关闭），`python -m local_rag` 入口与示例语料。
- 离线单元测试、ruff、bandit 与 CI；README、ROADMAP、CHANGELOG 和 MIT 许可证。

### Security

- 模型下载支持通过 `EMBEDDING_REVISION` 固定版本，修复 bandit B615。
- 生产代码移除 `assert`，修复 bandit B101；调试日志不记录 API 密钥。
