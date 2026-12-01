"""命令行：ingest / ask / eval / serve。"""
import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .evaluate import load_eval_set, run_eval, to_markdown
from .pipeline import RagPipeline

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
EVAL = ROOT / "data" / "eval_set.jsonl"
REPORTS = ROOT / "reports"


def load_corpus() -> dict:
    docs = {}
    for p in sorted(CORPUS.glob("*.md")):
        docs[p.stem] = p.read_text(encoding="utf-8")
    if not docs:
        raise SystemExit(f"语料为空：{CORPUS}")
    return docs


def cmd_ask(args):
    pipe = RagPipeline(Config(), load_corpus())
    ans = pipe.ask(args.question, top_k=args.top_k)
    print(f"\n问：{args.question}\n")
    print(ans.text)
    print("\n引用：")
    for c in ans.citations:
        print(f"  [{c['marker']}] {c['doc']} / {c['heading']}  ({c['id']})")
    print(f"\n检索命中 {len(ans.retrieved)} 条，耗时 {ans.latency_ms:.0f} ms，接地={'是' if ans.grounded else '否'}")
    if not ans.grounded:
        for s in ans.ungrounded_claims:
            print(f"  ⚠️ 无支撑：{s}")
    if args.json:
        print(json.dumps(ans.__dict__, ensure_ascii=False, indent=2, default=str))


def cmd_eval(args):
    pipe = RagPipeline(Config(), load_corpus())
    rows = load_eval_set(str(EVAL))
    res = run_eval(pipe, rows, k=args.top_k)
    md = to_markdown(res, pipe.cfg.describe())
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / "eval-report.md"
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"报告已写入 {out}")


def cmd_serve(args):
    from .serve import serve
    serve(port=args.port)


def main(argv=None):
    # Windows 控制台默认 GBK，中文会乱码：显式改成 UTF-8
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    p = argparse.ArgumentParser("rag-mini")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="问一个问题")
    a.add_argument("question")
    a.add_argument("--top-k", type=int, default=4)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="跑评测集并出报告")
    e.add_argument("--top-k", type=int, default=4)
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("serve", help="起一个 HTTP 服务")
    s.add_argument("--port", type=int, default=7860)
    s.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
