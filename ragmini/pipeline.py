"""问答主流程：检索 → 拼上下文 → 生成 → 引用回链 → 接地校验。"""
import os
import re
import time
from dataclasses import dataclass, field
from typing import List

from .chunk import Chunk, chunk_document
from .config import Config
from .embed import APIEmbedder, HashEmbedder, VectorIndex
from .llm import ChatLLM, ExtractiveLLM
from .store import BM25Index

# 拒答闸门用：这些词在中文问句里几乎不携带信息，算覆盖率时剔掉
_STOP = {
    "什么", "多少", "哪个", "哪些", "怎么", "如何", "为什么", "是否", "有没有",
    "这个", "那个", "一下", "请问", "知道", "告诉", "他的", "她在", "的是",
}


def query_terms(q: str) -> set:
    """抽「内容词」：英文词 + 中文二字组，去掉停用词与单字。"""
    import re as _re
    terms = set(_re.findall(r"[a-zA-Z][a-zA-Z0-9_+.]{2,}", q))
    cjk = _re.findall(r"[\u4e00-\u9fff]", q)
    terms |= {a + b for a, b in zip(cjk, cjk[1:]) if (a + b) not in _STOP}
    return {t.lower() for t in terms}


@dataclass
class Answer:
    question: str
    text: str
    citations: List[dict] = field(default_factory=list)
    retrieved: List[dict] = field(default_factory=list)
    latency_ms: float = 0.0
    grounded: bool = True
    ungrounded_claims: List[str] = field(default_factory=list)
    abstained: bool = False


def _make_llm(cfg: Config):
    if cfg.llm_provider == "stub":
        return ExtractiveLLM()
    return ChatLLM(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model, cfg.timeout)


def _make_retriever(cfg: Config):
    if cfg.retriever == "embedding":
        if cfg.embed_base_url and cfg.embed_api_key:
            emb = APIEmbedder(cfg.embed_base_url, cfg.embed_api_key, cfg.embed_model, cfg.timeout)
        else:
            emb = HashEmbedder()
        return VectorIndex(emb)
    return BM25Index()


class RagPipeline:
    def __init__(self, cfg: Config = None, corpus: dict = None):
        self.cfg = cfg or Config()
        self.retriever = _make_retriever(self.cfg)
        self.llm = _make_llm(self.cfg)
        self.chunks: List[Chunk] = []
        if corpus:
            self.ingest(corpus)

    def ingest(self, corpus: dict) -> "RagPipeline":
        self.chunks = []
        for doc_id, text in corpus.items():
            self.chunks.extend(
                chunk_document(doc_id, text, self.cfg.max_chars, self.cfg.overlap)
            )
        self.retriever.add(self.chunks)
        return self

    def ask(self, question: str, top_k: int = None) -> Answer:
        t0 = time.perf_counter()
        k = top_k or self.cfg.top_k
        raw = self.retriever.search(question, k)
        hits = []
        by_id = {c.id: c for c in self.chunks}
        for meta, score in raw:
            c = by_id[meta["id"]]
            hits.append(({**meta, "_text": c.text, "_score": score}, score))

        # 拒答闸门：问题里的内容词在检索到的片段里覆盖率太低，就不让模型开口。
        # 不做这一步，模型会挑一句「看起来相关」的话硬答（比如问密码答出数据库配置）。
        cov = 0.0
        terms = query_terms(question)
        if terms and hits:
            pool = "".join(h[0]["_text"] + h[0]["heading"] for h in hits).lower()
            cov = sum(1 for t in terms if t in pool) / len(terms)
        gate = float(os.environ.get("RAG_GATE", "0.15"))
        if terms and cov < gate:
            latency = (time.perf_counter() - t0) * 1000
            return Answer(
                question=question,
                text="资料里没有提到。",
                retrieved=[h[0] for h in hits],
                latency_ms=latency,
                abstained=True,
                grounded=True,
            )

        text = self.llm.answer(question, hits)
        latency = (time.perf_counter() - t0) * 1000

        cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
        citations = []
        for n in sorted(set(cited)):
            if 1 <= n <= len(hits):
                meta = hits[n - 1][0]
                citations.append(
                    {"marker": n, "id": meta["id"], "doc": meta["doc"], "heading": meta["heading"]}
                )

        grounded, bad = _check_grounding(text, hits)
        return Answer(
            question=question,
            text=text,
            citations=citations,
            retrieved=[h[0] for h in hits],
            latency_ms=latency,
            grounded=grounded,
            ungrounded_claims=bad,
            abstained=("没有提到" in text),
        )


def _check_grounding(text: str, hits: List[tuple]):
    """接地校验：每句话里长度>=10 的中文片段，必须能在被引用的片段里找到。

    这是最粗但有效的自检：答非所引、或引了却没内容支撑，都会被标出来。
    """
    cited_idx = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    pool = "".join(hits[i - 1][0]["_text"] for i in cited_idx if 1 <= i <= len(hits))
    bad = []
    for sent in re.split(r"[。；\n]", text):
        sent = re.sub(r"\[\d+\]", "", sent).strip(" -·*")
        if len(sent) < 12:
            continue
        grams = [sent[i : i + 10] for i in range(0, max(1, len(sent) - 9), 5)]
        if not any(g in pool for g in grams):
            bad.append(sent)
    return (not bad), bad
