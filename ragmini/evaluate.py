"""评测：检索召回、引用准确、接地率、拒答、延迟，输出 Markdown 报告。"""
import json
import statistics
from typing import List

from .pipeline import RagPipeline


def load_eval_set(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_eval(pipe: RagPipeline, rows: List[dict], k: int = 4) -> dict:
    stats = {
        "n": 0, "doc_hit": 0, "chunk_hit": 0,
        "citation_ok": 0, "grounded": 0, "abstain_ok": 0, "abstain_n": 0,
        "keyword_hit": 0, "latencies": [], "details": [],
    }
    for row in rows:
        ans = pipe.ask(row["question"], top_k=k)
        stats["n"] += 1
        stats["latencies"].append(ans.latency_ms)

        got_docs = [r["doc"] for r in ans.retrieved]
        want_doc = row.get("expect_doc")
        if want_doc:
            if want_doc in got_docs:
                stats["doc_hit"] += 1
            if row.get("must_have"):
                if any(row["must_have"] in r["_text"] for r in ans.retrieved):
                    stats["chunk_hit"] += 1
            if ans.citations and any(c["doc"] == want_doc for c in ans.citations):
                stats["citation_ok"] += 1
        else:
            stats["abstain_n"] += 1
            if ans.abstained:
                stats["abstain_ok"] += 1

        if ans.grounded:
            stats["grounded"] += 1
        if any(kw in ans.text for kw in row.get("gold_keywords", [])):
            stats["keyword_hit"] += 1

        stats["details"].append(
            {
                "q": row["question"],
                "expect_doc": want_doc,
                "top1": got_docs[0] if got_docs else None,
                "ok": (want_doc in got_docs) if want_doc else ans.abstained,
                "grounded": ans.grounded,
                "latency_ms": round(ans.latency_ms, 1),
                "cited": [c["id"] for c in ans.citations],
            }
        )

    in_scope = stats["n"] - stats["abstain_n"]
    lat = stats["latencies"]
    return {
        "n": stats["n"],
        "in_scope": in_scope,
        "recall_doc@k": round(stats["doc_hit"] / max(1, in_scope), 3),
        "recall_chunk@k": round(stats["chunk_hit"] / max(1, in_scope), 3),
        "citation_accuracy": round(stats["citation_ok"] / max(1, in_scope), 3),
        "grounded_rate": round(stats["grounded"] / stats["n"], 3),
        "abstain_accuracy": round(stats["abstain_ok"] / max(1, stats["abstain_n"]), 3),
        "keyword_coverage": round(stats["keyword_hit"] / stats["n"], 3),
        "latency_p50_ms": round(statistics.median(lat), 1),
        "latency_max_ms": round(max(lat), 1),
        "details": stats["details"],
    }


def to_markdown(res: dict, cfg_desc: str) -> str:
    lines = [
        "# RAG 评测报告",
        "",
        f"- 配置：{cfg_desc}",
        f"- 样本数：{res['n']}（其中范围外问题 {res['n'] - res['in_scope']} 条）",
        "",
        "## 指标",
        "",
        "| 指标 | 数值 | 说明 |",
        "| --- | --- | --- |",
        f"| 文档召回 recall@k | **{res['recall_doc@k']}** | 正确文档进 top-k 的比例 |",
        f"| 片段召回 recall_chunk@k | {res['recall_chunk@k']} | 含关键事实的片段进 top-k 的比例 |",
        f"| 引用准确率 | {res['citation_accuracy']} | 引用编号对应的文档是否就是正确答案来源 |",
        f"| 接地率 grounded | {res['grounded_rate']} | 回答里的句子能在被引片段中找到支撑 |",
        f"| 拒答准确率 | {res['abstain_accuracy']} | 范围外问题是否回答「资料里没有提到」 |",
        f"| 关键词覆盖 | {res['keyword_coverage']} | 标准答案关键要素被覆盖的比例 |",
        f"| 延迟 p50 / max | {res['latency_p50_ms']} / {res['latency_max_ms']} ms | 端到端（检索+生成） |",
        "",
        "## 明细",
        "",
        "| 问题 | 期望来源 | top-1 | 命中 | 接地 | 延迟 ms |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for d in res["details"]:
        lines.append(
            f"| {d['q']} | {d['expect_doc'] or '（范围外）'} | {d['top1'] or '-'} | "
            f"{'✅' if d['ok'] else '❌'} | {'✅' if d['grounded'] else '❌'} | {d['latency_ms']} |"
        )
    return "\n".join(lines) + "\n"
