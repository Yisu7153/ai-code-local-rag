# ai-code-local-rag

用于学习大模型应用开发的 Python + FAISS 命令行 RAG 文档问答工具。

> 当前处于开发阶段：完整安装、配置与用法文档将在 0.1.0 发布时补齐。

## 快速使用（开发版）

```bash
cp .env.example .env          # 填入 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
uv run local-rag ingest examples/corpus --rebuild
uv run local-rag status
uv run local-rag ask "RAG 的典型流程是什么？"
```

完整的安装、配置、排障和风险说明将在 0.1.0 发布时补齐。

## 配置

复制 `.env.example` 为 `.env` 后按需填写，全部变量及说明见该文件。必填项只有执行 `ask` 时的 `LLM_API_KEY`、`LLM_MODEL`；`ingest` 与 `status` 不需要密钥。配置在启动时校验，取值非法会直接指出对应环境变量。

## 文档

- [CHANGELOG.md](CHANGELOG.md)
- [ROADMAP.md](ROADMAP.md)（二期候选，仅记录，不在本期实现）
- [LICENSE](LICENSE)（MIT）
