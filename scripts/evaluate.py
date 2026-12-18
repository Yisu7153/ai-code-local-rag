"""运行 RAG 评测集：uv run python scripts/evaluate.py eval/questions.example.json。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from local_rag.cli import build_pipeline
from local_rag.config import load_settings
from local_rag.errors import RAGError
from local_rag.evaluation import EvalSet, format_report, load_eval_set, run_evaluation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 RAG 评测集并输出检索与回答指标。")
    parser.add_argument("eval_file", type=Path, help="评测集 JSON 文件路径")
    parser.add_argument("--top-k", type=int, default=None, help="临时覆盖配置的 TOP_K")
    parser.add_argument("--index-dir", type=Path, default=None, help="临时覆盖 INDEX_DIR")
    parser.add_argument("--limit", type=int, default=None, help="只执行前 N 个问题")
    parser.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 报告")
    args = parser.parse_args(argv)

    try:
        eval_set = load_eval_set(args.eval_file)
        if args.limit is not None:
            if args.limit < 1:
                raise ValueError("--limit 必须大于 0")
            eval_set = EvalSet(name=eval_set.name, questions=eval_set.questions[: args.limit])
        settings = load_settings()
        if args.index_dir is not None:
            settings = settings.model_copy(update={"index_dir": args.index_dir})
        settings.require_llm()
        pipeline = build_pipeline(settings, need_llm=True)
        report = run_evaluation(pipeline, eval_set, top_k=args.top_k)
    except (RAGError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    if args.json_output:
        # 评测报告数据可能包含中文；ensure_ascii=True 保证任何 Windows 代码页下都可解析。
        print(json.dumps(report.to_dict(), ensure_ascii=True, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
