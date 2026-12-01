"""检索：倒排 + BM25（离线可用，不依赖向量库）。

中文没有分词器也能跑：把 CJK 字符切成「单字 + 相邻二字」，英文按词切。
对中文短文档，二字 + BM25 的效果已经够用来做基线，而且完全可解释。
"""
import math
import re
from collections import Counter, defaultdict
from typing import List, Tuple

_ASCII = re.compile(r"[a-zA-Z0-9_+.]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    text = text.lower()
    tokens = _ASCII.findall(text)
    chars = _CJK.findall(text)
    tokens.extend(chars)                                  # 单字：兜底
    tokens.extend(a + b for a, b in zip(chars, chars[1:]))  # 二字：主要信号
    return tokens


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: List[str] = []          # 每条 = 一个 chunk 的全文
        self.meta: List[dict] = []
        self.tf: List[Counter] = []
        self.df: Counter = Counter()
        self.avg_len: float = 0.0

    def add(self, chunks) -> None:
        for c in chunks:
            toks = tokenize(c.heading + " " + c.text)
            self.docs.append(c.text)
            self.meta.append({"id": c.id, "doc": c.doc, "heading": c.heading})
            self.tf.append(Counter(toks))
            for t in set(toks):
                self.df[t] += 1
        total = sum(sum(tf.values()) for tf in self.tf)
        self.avg_len = total / max(1, len(self.tf))

    def _idf(self, term: str) -> float:
        n = len(self.docs)
        df = self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 4) -> List[Tuple[dict, float]]:
        q = tokenize(query)
        scores = defaultdict(float)
        for term in q:
            idf = self._idf(term)
            if idf <= 0:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if not f:
                    continue
                dl = sum(tf.values())
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
                scores[i] += idf * f * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.meta[i], s) for i, s in ranked]
