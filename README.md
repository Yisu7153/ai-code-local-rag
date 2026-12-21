# ai-code-local-rag

用于学习大模型应用开发的 Python + FAISS 命令行 RAG 文档问答工具。

它不用 LangChain / LlamaIndex，而是把 RAG 拆成可独立测试的模块：文档加载 → 文本切分 → 本地 Embedding → FAISS 向量库 → 检索与阈值过滤 → 提示词模板 → OpenAI 兼容 LLM → CLI。

当前版本支持：TXT / Markdown 递归加载、Markdown 标题与表格感知切分、Markdown 表格结构化抽取与只读 SQL 查询路由（枚举/计数/合计/平均/最值/前 N/排名/筛选）、全库 BM25 + 向量 RRF 混合检索、穷举类问题的章节展开、增量入库（新增/修改/删除/未变跳过）、FAISS 持久化与校验、本地 BGE 中文向量模型、OpenAI 兼容聊天接口、引用校验与来源过滤、`ingest / ask / status` 命令、JSON 输出、效果评测脚本、离线单元测试与 CI。后续方向见 [ROADMAP.md](ROADMAP.md)，当前版本不实现。

## 快速开始

以下命令都在项目根目录执行。

### 1. 安装环境

需要 [uv](https://docs.astral.sh/uv/)，Python 3.12 由 uv 按 `.python-version` 自动准备；`uv.lock` 锁定全部依赖。

```bash
uv sync --extra dev
```

### 2. 配置

```bash
cp .env.example .env
```

Windows PowerShell 可用 `Copy-Item .env.example .env`。然后在 `.env` 中填写 LLM 配置：

```dotenv
LLM_API_KEY=你的密钥
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

`LLM_BASE_URL` 可接 DeepSeek、通义千问、SiliconFlow、OpenAI，也可以指向本机 Ollama 的 `http://127.0.0.1:11434/v1`（此时 `LLM_API_KEY` 填任意非空值，例如 `ollama`）。`ingest` 和 `status` 不需要 LLM 密钥；只有 `ask` 会检查 `LLM_API_KEY` 与 `LLM_MODEL`。

### 3. 入库、查看、提问

```bash
uv run local-rag ingest examples/corpus --rebuild
uv run local-rag status
uv run local-rag ask "RAG 的典型流程是什么？"
```

第一次入库会从 Hugging Face 下载 `BAAI/bge-small-zh-v1.5`（约 100 MB）；之后的入库和提问复用本地缓存。第一次 `ask` 会调用你在 `.env` 中配置的 LLM 服务。

也可以使用 `uv run python -m local_rag ...`，效果相同。

## 命令说明

```text
local-rag [--verbose] <命令> [参数]
```

- `--verbose` / `-v`：把 DEBUG 级别日志写到 stderr；默认只输出 WARNING 及以上。调试信息不会写到 stdout。

### `ingest`

```bash
local-rag ingest PATH... [--rebuild] [--json]
```

- `PATH...`：一个或多个文件/目录；目录递归扫描，只读取 `.txt`、`.md`、`.markdown`。
- `--rebuild`：不读取旧索引，按本次传入路径全量重建；也用于修复损坏或配置不一致的索引。
- `--json`：stdout 只输出 JSON；进度条和日志不写入 stdout。
- 未变文件按内容 SHA-256 跳过，不重复嵌入；修改的文件替换旧片段；目录范围内磁盘上已不存在的旧文件会从索引移除。
- 同时从 Markdown 中抽取结构化表格（表头、列类型、全部数据行、标题路径、字符范围）并保存到索引目录的 `tables.json`；表格随文档新增/修改/删除增量同步，`--rebuild` 时全量重建。旧索引升级后需执行一次 `ingest --rebuild` 才会生成 `tables.json`。
- 单个文件无权限、被占用、超过大小上限、疑似二进制或编码无法识别时跳过并告警，不删除它已有的旧索引；只有本次传入的文件全部不可用时才以文档错误退出。
- 大批量入库时，若 stderr 是终端且未使用 `--json`，会显示向量生成进度。

### `ask`

```bash
local-rag ask "问题" [--top-k N] [--json]
```

- **结构化表格路由**（`STRUCTURED_QA_ENABLED=true` 时默认启用）：先识别枚举/统计/排名/过滤类问题（如“有哪些”“多少家”“合计”“平均”“最高”“前 10”“排名第 3”“亏损”），在 `tables.json` 中匹配最相关的表格并优先整份榜单主表，再用只读 SQLite 内存库执行参数化只读 SQL。规则可处理的常见问题直接生成确定性答案，不调用 LLM，并给出完整的行与 `[1]` 引用。
- **分组/分别统计**：问题包含“分别 / 各 / 每个 / 按……统计 / 分布”等表达时，会对国家/地区、省份、城市、类型等维度执行确定性分组计数、分组合计、分组平均或分组最值，逐组输出明细与合计（如“美国 141、中国 122、日本 40，共 3 组、合计 303 条”），不再把多个筛选值静默 OR 成一个总数。规则无法覆盖的分组前 N、分组列表等问题交给只读 LLM SQL（允许安全的 `ROW_NUMBER`/`RANK` 等窗口函数），校验失败则回退文本 RAG。
- **数量词、存在性与数值范围**：支持“营收最高的 5 家 / 利润最低的 10 家”这类 Top-N 量词；支持“字节跳动是否在……名单里”“有没有叫鹤岗市的城市，区号是多少”这类实体存在性/匹配查询，支持简称/缩写匹配（如“中国海油”→“中国海洋石油集团有限公司”、“国网”→“国家电网有限公司”），直接回答是/否或返回匹配行，不再输出整张表；“前 10 名中/里/内有没有中国企业”会解析为排名 ≤ 10 的集合筛选，而不是把“中国企业”当成实体或误当作 Top-N 排行；支持“排名在 100 到 150 名之间”“营业收入超过 3000 亿美元”等数值区间/比较条件，并按列单位自动换算亿/万/百万等单位，无法安全解析的比较交给只读 LLM SQL 兜底；支持“中国石油天然气集团在世界 500 强排第几”“国网在世界 500 强的排名和营业收入”这类实体排名/属性查询，按问题明确指定的榜单（世界 500 强 / 中国 500 强）定位匹配行并返回所需字段，同时询问两个榜单时交给多表只读 LLM SQL。
- 规则无法安全处理的数值比较、单位换算、分组统计等仍会进入只读 LLM SQL 兜底：只允许单条 `SELECT`/`WITH`，通过 SQLite authorizer 仅放行 `SELECT`/列读取/白名单函数，禁止写操作、PRAGMA、ATTACH 和系统表访问，并限制 2 秒执行时间与最多 1000 行；SQL 校验或执行失败时自动回退文本 RAG。表格路由无法确定时同样回退 RAG。
- 文本 RAG 路径：向量检索取 `TOP_K × 3`（上限 50）候选并按 `MIN_SIMILARITY` 过滤；同时在整个索引上做字符 n-gram BM25 关键词召回（标题路径参与匹配），取同样数量的关键词候选并按 `MIN_SIMILARITY` 过滤后，与向量排名做 RRF 融合（`rrf_k=60`）。即使精确词项在向量排名中落在 `Top-K × 3` 之外，也能被关键词召回救回。融合后按 `MAX_CHUNKS_PER_DOC` 限制每个文档的候选数（默认 `0` 不限制；设为 2–3 可强制多文档多样性）。`TOP_K` 默认 8，可用 `--top-k` 临时覆盖（范围 1–50）。
- 章节展开：若问题包含“全部 / 所有 / 列出 / 名单 / 有哪些 / 要点 / 总结”等穷举或总结提示，且入选片段带有 Markdown 标题路径并与最高分片段足够接近，会把排名最高的多片段小节的同级片段一并加入上下文，展开后上下文最多 `max(TOP_K, SECTION_EXPANSION_MAX_CHUNKS)` 个片段（默认 20，`0` 关闭）。小节超过预算时优先保留命中片段，再按文档顺序补齐；普通问答不展开。
- 没有片段通过阈值、且结构化表格查询也未命中时，不调用 LLM，直接回答：`根据已有资料无法回答该问题。`，退出码仍为 0。
- 有有效片段时，按 `[1] [2] ...` 编号交给模型；终端只列出答案实际引用的来源（保留原编号），并用 `--verbose` 日志提示越界引用。模型完全没有标注引用时终端会给出提示；`--json` 中 `sources` 保留全部候选，`cited_sources` 只包含被引用的来源。
- 提示词位于 `prompts/system.md` 和 `prompts/rag_user.md`，不在代码里硬编码。
- `ask --json` 的 `mode` 字段标明回答路径：`rag` 为文本 RAG，`structured` 为结构化表格查询（规则 SQL 或只读 LLM SQL）。

### `status`

```bash
local-rag status [--json]
```

只读取 `manifest.json` 和 `tables.json`，不加载 embedding 模型、不需要密钥。索引不存在时提示先执行 `ingest`，退出码为 0；`status --json` 的 `table_count` 为结构化表格数量。

## 配置说明

配置来自环境变量或项目根目录的 `.env`（环境变量优先）。完整带注释模板见 [.env.example](.env.example)；启动时会校验类型、范围和跨字段约束，错误信息会指出对应的环境变量名。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_API_KEY` | 空 | **`ask` 必填**。OpenAI 兼容接口密钥；Ollama 可填任意非空值。 |
| `LLM_BASE_URL` | 空 | 接口地址；留空使用 OpenAI SDK 默认地址。 |
| `LLM_MODEL` | 空 | **`ask` 必填**。模型名，如 `deepseek-chat`、`qwen-plus`。 |
| `LLM_TIMEOUT_SECONDS` | `60` | 单次请求超时，1–600 秒。 |
| `LLM_MAX_RETRIES` | `2` | 超时、连接失败、429 时 SDK 的重试次数，0–10；外层不再重复重试。 |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 模型名或本地模型目录。 |
| `EMBEDDING_REVISION` | 空 | 可选，固定模型版本（分支、tag 或 commit）。 |
| `EMBEDDING_BATCH_SIZE` | `32` | 每批编码条数，1–512；内存不足时调小。 |
| `EMBEDDING_NORMALIZE` | `true` | `true` 时向量 L2 归一化，内积即余弦相似度；`false` 时保留原向量（内积为点积），需重新校准 `MIN_SIMILARITY`。改这个开关后必须 `--rebuild`。 |
| `EMBEDDING_DOWNLOAD_TIMEOUT_SECONDS` | `60` | 模型下载/ETag 超时，1–600 秒。 |
| `EMBEDDING_MAX_RETRIES` | `2` | 模型下载网络错误的重试次数，0–10；本地编码不重试。 |
| `EMBEDDING_LOCAL_FILES_ONLY` | `false` | `true` 时只用本地缓存、不联网；模型缺失直接报错。 |
| `HF_HOME` | 空 | Hugging Face 缓存根目录；留空使用标准目录（Windows 为 `%USERPROFILE%\.cache\huggingface`）。 |
| `HF_ENDPOINT` | 空 | Hugging Face 下载地址；国内可设 `https://hf-mirror.com`。 |
| `CHUNK_SIZE` | `500` | 片段最大字符数，50–10000。 |
| `CHUNK_OVERLAP` | `80` | 相邻片段重叠字符数，必须小于 `CHUNK_SIZE`。 |
| `TOP_K` | `8` | 最终交给模型的候选片段数，1–50；多文档混合问题可适当调大，也可用 `--top-k` 临时覆盖。 |
| `MAX_CHUNKS_PER_DOC` | `0` | 每个文档最多保留的候选片段数，0–50；`0` 表示不限制（默认）。设为较小值可强制多文档多样性，但可能挤掉同一文档内的关键证据。 |
| `MIN_SIMILARITY` | `0.3` | 相似度阈值，0–1，按余弦相似度校准；低于阈值的片段被丢弃。 |
| `STRUCTURED_QA_ENABLED` | `true` | 对枚举、统计、排名等表格问题启用结构化表格路由与只读 SQL；`false` 时全部走文本 RAG。 |
| `SECTION_EXPANSION_MAX_CHUNKS` | `20` | 枚举/总结类问题命中带标题的小节时展开该小节，展开后上下文上限为 `max(TOP_K, 本值)`，0–100；`0` 关闭章节展开。 |
| `PROMPTS_DIR` | `prompts` | 提示词目录，必须包含 `system.md` 和 `rag_user.md`。 |
| `MAX_FILE_SIZE_MB` | `10` | 单文件大小上限，1–1024；超过则跳过。 |
| `INDEX_DIR` | `.rag/index` | 索引目录。保持默认时已被 `.gitignore` 忽略；改到别处需自行加入忽略规则。 |

提示词模板用 Python `string.Template` 语法：`rag_user.md` 必须包含 `$context` 和 `$question`，字面 `$` 写成 `$$`；`system.md` 不需要占位符。

## 退出码

| 退出码 | 含义 |
|---|---|
| `0` | 成功（包括返回固定兜底话术、`status` 发现索引不存在） |
| `1` | 未预期错误 |
| `2` | 命令行用法错误，如 `top_k` 越界、空问题、缺少参数 |
| `3` | 配置错误（`ConfigError`） |
| `4` | 文档批次无法处理（`DocumentError`） |
| `5` | 向量化失败（`EmbeddingError`） |
| `6` | 索引不存在、损坏或与当前配置不一致（`VectorStoreError`） |
| `7` | 调用大模型失败（`LLMError` 及其子类） |

`--json` 模式下，领域错误（退出码 3–7）也会在 stdout 输出 JSON，详细堆栈只在 `--verbose` 的 DEBUG 日志中。

## JSON 输出

使用 `--json` 时 stdout 只有一个 JSON 对象，适合脚本处理；日志和进度仍在 stderr 或关闭。输出到文件或管道时 JSON 固定使用 UTF-8 编码，不受 Windows 默认代码页影响。

`ingest --json`：

```json
{
  "command": "ingest",
  "status": "ok",
  "index_dir": ".rag/index",
  "files": {"added": 2, "updated": 1, "unchanged": 3, "deleted": 1, "skipped": 1},
  "chunks": {"added": 5, "removed": 2, "total": 10},
  "tables": {"added": 0, "removed": 0, "total": 0},
  "skipped_files": [{"path": "broken.bin", "reason": "疑似二进制文件"}]
}
```

`ask --json`：

```json
{
  "command": "ask",
  "status": "ok",
  "question": "RAG 的典型流程是什么？",
  "answer": "…… [1]",
  "fallback": false,
  "mode": "rag",
  "sources": [
    {
      "index": 1,
      "source": "examples/corpus/rag_intro.md",
      "chunk_index": 0,
      "start_char": 52,
      "end_char": 340,
      "score": 0.7123,
      "heading": "RAG 简介"
    }
  ],
  "cited_sources": [
    {
      "index": 1,
      "source": "examples/corpus/rag_intro.md",
      "chunk_index": 0,
      "start_char": 52,
      "end_char": 340,
      "score": 0.7123,
      "heading": "RAG 简介"
    }
  ]
}
```

结构化表格回答的 `mode` 为 `structured`，其 `sources` 指向表格所在的 Markdown 文件、标题路径及表格字符范围，答案中会直接给出完整表格或统计结果并标注 `[1]`。

`status --json` 包含 `exists`、`index_dir`、`schema_version`、`embedding_model`、`dimension`、`normalize_vectors`、`chunk_count`、`document_count`、`table_count`；索引不存在时 `exists=false`，其余清单字段为 `null`。

错误示例：

```json
{"command": "ask", "status": "error", "error_type": "llm_auth", "message": "API 密钥无效或没有权限（HTTP 401）。请检查 .env 中的 LLM_API_KEY。"}
```

`error_type` 取值包括 `config`、`document`、`embedding`、`vector_store`、`llm`、`llm_auth`、`llm_quota`、`llm_model_not_found`、`llm_timeout`、`llm_connection`、`usage`、`internal`。

## 效果评测

调参前先用固定评测集建立基线。仓库自带两套示例评测集：

- [eval/questions.example.json](eval/questions.example.json)：基于 `examples/corpus`，覆盖单文档事实、RAG 步骤枚举、实体查询、跨文档混合问题和无答案问题。
- [eval/questions.structured.example.json](eval/questions.structured.example.json)：基于虚构演示语料 [eval/corpus/ranking_demo.md](eval/corpus/ranking_demo.md)，覆盖表格枚举、统计（计数/合计/最值/分布/分组/范围/Top-N/前 N 名子集）、实体查询（含是否在榜、简称）、普通事实和无答案问题，并校验期望回答模式 `rag` / `structured`。

对已有索引运行（会真实调用 embedding 与 LLM）：

```bash
uv run python scripts/evaluate.py eval/questions.example.json
uv run python scripts/evaluate.py eval/questions.example.json --top-k 8 --json
uv run python scripts/evaluate.py 你的评测集.json --index-dir .rag/playground
```

要运行结构化演示评测集，可先用独立的索引目录入库演示语料，避免覆盖主索引：

```bash
INDEX_DIR=.rag/eval-index uv run local-rag ingest eval/corpus --rebuild
uv run python scripts/evaluate.py eval/questions.structured.example.json --index-dir .rag/eval-index
```

PowerShell 下把第一行改为 `$env:INDEX_DIR=".rag/eval-index"; uv run local-rag ingest eval/corpus --rebuild`。

评测项格式：

```json
{
  "name": "我的语料",
  "questions": [
    {
      "id": "q1",
      "category": "enumeration",
      "question": "问题文本",
      "expected_sources": ["file_a.md", "file_b.md"],
      "expected_facts": ["关键事实1", "关键事实2"],
      "expected_mode": "structured"
    },
    {"id": "q2", "category": "unanswerable", "question": "资料里没有答案的问题", "answerable": false}
  ]
}
```

- `expected_sources` 用子串匹配来源路径，用于计算 Recall@k、MRR、Hit@1 和引用来源覆盖率。
- `expected_facts` 忽略空白后做子串匹配，用于计算事实覆盖率；枚举题把全部条目名称和关键数值都写进 `expected_facts`，即可衡量是否列全；措辞变化较大时请把事实写成短语关键词，或人工复核。
- `category` 可选（如 `fact`、`enumeration`、`statistics`、`entity`、`multi_doc`、`unanswerable`），用于在报告中展示分类覆盖。
- `expected_mode` 可选，取值 `rag` 或 `structured`，用于校验问题是否走了期望的回答路径，并汇总为“期望回答模式准确率”。
- 不可回答问题不计算检索指标，检查是否走了固定兜底，或回答中明确表示“根据已有资料无法回答 / 资料中未提供”等拒答；无答案问题准确率统计两者。
- 输出包含逐题明细与汇总（平均 Recall@k、MRR、Hit@1、事实覆盖、引用覆盖率、有效引用率、兜底准确率、期望回答模式准确率、分类覆盖）；`--json` 输出机器可读报告。

## 索引与增量规则

默认索引目录 `.rag/index/`（不提交到 git）包含：

```text
.rag/index/
├── index.faiss       # IndexFlatIP，行号与 chunks.jsonl 对齐
├── vectors.npy       # 与行号对齐的向量，用于删除/更新后重建索引
├── chunks.jsonl      # 片段 ID、来源、序号、字符范围、文本
├── documents.json    # 来源 → SHA-256、大小、mtime、chunk ID 列表
├── manifest.json     # schema 版本、模型名、维度、归一化设置、片段/文档数
└── tables.json       # 可选：从 Markdown 抽取的结构化表格（列类型、行、标题路径、字符范围）
```

| 情况 | 行为 |
|---|---|
| 新文件 | 切分、嵌入、写入 |
| 内容未变（SHA-256 相同） | 跳过，不重新嵌入；仅修改时间变化不算修改 |
| 内容变化 | 只重新切分和嵌入该文件，替换它的全部旧片段；改成空白内容会移除旧片段 |
| 文件被删除 | 仅在本次传入的**目录**范围内、且磁盘上确实不存在时，移除对应文档和片段 |
| 文件仍在但读取失败 | 跳过并告警，保留它已有的旧索引，不视为删除 |
| `--rebuild` | 忽略旧索引，按本次输入全量重建；损坏的索引也能这样恢复 |
| 表格 | 只从 `.md` / `.markdown` 抽取含表头和至少一行数据的表格；随所属文档增量更新或删除；旧索引缺少 `tables.json` 时结构化路由不生效，执行一次 `--rebuild` 即可生成 |

加载索引时会校验文件完整性、schema 版本、embedding 模型、归一化设置、维度、片段/向量/索引数量以及文档与片段的引用关系；`tables.json` 会校验 schema 版本、列/行长度一致性和表格 ID 唯一性。任一不一致都会提示执行 `ingest --rebuild`。

**Markdown 结构感知**：`.md` / `.markdown` 文档会按标题层级分节切分，片段记录标题路径（例如 `榜单 > 利润`），并随引用来源一起展示和写入 `chunks.jsonl`。标题与表格是硬边界：片段不会跨越标题/表格边界重叠，只有标题或分隔线的空壳片段不会入库（标题信息保留在后续正文/表格片段的 `heading` 中）。Markdown 表格整体作为一个片段保留；表格超过 `CHUNK_SIZE` 时按行切分，不截断行，且表格片段之间不重复重叠。同时每张表会完整抽取到 `tables.json`（含标题路径、列名、推断列类型与全部数据行），供结构化查询使用。旧索引仍可正常加载（`heading` 为空）；升级切分或表格规则后需要执行 `ingest --rebuild` 才会重新生成已有文档的片段和表格。

**一期限制**：向量索引与 `tables.json` 之间没有跨文件事务，各自通过临时文件替换和清单最后写入；写入中途被中断可能留下不一致文件，下次加载会校验报错并引导重建。**不支持并发写入**，同一时间只运行一个 `ingest`。**结构化 SQL 路由的规则意图有限**（枚举、计数、合计、平均、最值、前 N、排名、分组计数/合计/平均/最值、简单分类筛选、亏损筛选，以及只读 LLM SQL 兜底）；复杂分析问题会回退文本 RAG，答案仍需人工核对。

## 常见排障

- **模型下载失败或很慢**：首次需要从 Hugging Face 下载模型。可在 `.env` 设置 `HF_ENDPOINT=https://hf-mirror.com`、调大 `EMBEDDING_DOWNLOAD_TIMEOUT_SECONDS` 与 `EMBEDDING_MAX_RETRIES`；也可以手动把模型放到本地目录，将 `EMBEDDING_MODEL` 指向该目录。离线环境可先把缓存准备好，再设 `EMBEDDING_LOCAL_FILES_ONLY=true`。需要固定版本时设置 `EMBEDDING_REVISION`。
- **缓存损坏**：模型加载报“缓存可能损坏”时，清理 `HF_HOME` 对应缓存（或 `%USERPROFILE%\.cache\huggingface`）后重试，或改用本地模型目录。
- **索引损坏 / 模型不一致 / 改了归一化开关**：报错信息会包含 `ingest --rebuild`；用原来的文档范围重新全量入库即可。不要手动混用不同模型或 `EMBEDDING_NORMALIZE` 设置的索引文件。
- **401 / 403（`llm_auth`）**：检查 `.env` 中的 `LLM_API_KEY` 是否正确、是否有权限；Ollama 需要任意非空值。
- **402 或 429 `insufficient_quota`（`llm_quota`）**：服务商账户余额/配额不足。
- **429（`llm`）**：请求过于频繁，SDK 已按 `LLM_MAX_RETRIES` 重试过；稍后再试或降低调用频率。
- **404（`llm_model_not_found`）**：检查 `LLM_MODEL` 和 `LLM_BASE_URL` 是否匹配对应服务商。
- **超时 / 连接失败（`llm_timeout` / `llm_connection`）**：检查网络与 `LLM_BASE_URL`；可调大 `LLM_TIMEOUT_SECONDS`。
- **模型回答“根据已有资料无法回答该问题。”**：说明检索片段全部低于 `MIN_SIMILARITY`，或索引为空。确认文档已入库，再根据所用模型观察分数后调整阈值；不要把阈值调得过低来强行编造答案。
- **某些文件被跳过**：查看输出或 `--json` 的 `skipped_files[].reason`，常见原因有二进制、编码无法识别、超过 `MAX_FILE_SIZE_MB`、无权限、Windows 下文件被其他程序占用。关闭占用程序后重试即可；旧索引会保留。
- **提示词模板报错**：检查 `PROMPTS_DIR` 下两个文件是否存在，`rag_user.md` 是否同时包含 `$context` 与 `$question`，以及字面 `$` 是否写成 `$$`。

## 风险与降级

| 风险 | 表现 | 降级/处理 |
|---|---|---|
| 索引损坏或写入中断 | 加载时报索引校验失败 | 校验会提示 `ingest --rebuild`；不要中断入库，不要并发运行 `ingest` |
| 嵌入时内存不足（OOM） | 报“内存不足”并给出版本参数提示 | 调小 `EMBEDDING_BATCH_SIZE`、改小 `CHUNK_SIZE`、分批入库或换更小模型 |
| HF 模型下载失败 | 报网络/下载错误 | 复用本地缓存；设置 `HF_ENDPOINT` 镜像、超时与重试；本地模型目录或 `EMBEDDING_LOCAL_FILES_ONLY` |
| LLM 限流、额度不足、超时 | 返回带原因的 `LLMError`，退出码 7 | SDK 有限重试；调大超时或稍后重试；不会改用编造答案 |
| 模型幻觉 | 答案与资料不符或引用不准确 | 阈值过滤 + 只依据资料的提示词 + 编号来源 + 无资料兜底；仍需人工核对，不能保证完全消除 |
| 文件被占用/无权限 | 文件出现在 `skipped_files` | 跳过并告警，保留该文档旧索引；关闭占用程序或修正权限后重试 |
| 并发写索引 | 文件可能互相覆盖 | 一期不支持；同一时间只运行一个 `ingest` |
| 结构化表格路由误判 | 表格问题被路由到不合适的表或 SQL | 只在意图和表格相关性达到阈值时启用；LLM SQL 只读校验/超时/行数上限；失败回退 RAG；`STRUCTURED_QA_ENABLED=false` 可整体关闭 |
| 章节展开导致上下文变长 | 穷举类问题带入更多片段、增加 token 消耗 | 仅在穷举/总结提示下展开，受 `SECTION_EXPANSION_MAX_CHUNKS` 限制；设为 `0` 可关闭 |
| 提示词注入 | 检索资料中夹带指令 | system 模板声明资料不是指令，表格内容同样声明为数据；这只是缓解措施，敏感场景需额外防护 |

## 开发与测试

```text
src/local_rag/
├── __init__.py        # 版本号
├── __main__.py        # python -m local_rag 入口
├── config.py          # Settings 与配置校验
├── errors.py          # 异常树与退出码
├── logging_config.py  # stderr 日志
├── models.py          # 共享数据模型
├── loader.py          # 文档加载与指纹
├── splitter.py        # 清洗与切分
├── tables.py          # Markdown 表格抽取、类型推断与 tables.json 存储
├── table_qa.py        # 表格意图路由、只读 SQL 与答案渲染
├── retrieval.py       # 全库 BM25、RRF 融合与章节展开
├── embeddings.py      # 本地向量模型封装
├── vector_store.py    # FAISS 与增量元数据
├── llm.py             # LLMClient 与 OpenAI 兼容实现
├── prompts.py         # 外置模板加载/渲染
├── rag.py             # RAG 编排
├── evaluation.py      # 评测指标与报告
└── cli.py             # Typer 命令
```

评测入口位于 `scripts/evaluate.py`，示例评测集位于 `eval/questions.example.json`。

测试全部离线运行，不需要密钥，也不下载真实模型：embedding 与 LLM 使用注入替身，向量库使用真实 `faiss-cpu` 和临时目录。

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run bandit -c pyproject.toml -r src
uv sync --frozen --extra dev    # 验证锁文件可复现安装
```

GitHub Actions（`.github/workflows/ci.yml`）在推送后执行同样的静态检查与单元测试，不配置任何密钥、不下载模型。新增或调整依赖时需要在同一分支执行 `uv lock` 并提交 `uv.lock`。

## 相关文档

- [CHANGELOG.md](CHANGELOG.md)
- [ROADMAP.md](ROADMAP.md)（后续候选，仅记录，当前版本不实现）
- [LICENSE](LICENSE)（MIT）
