"""向量化：两个后端，同一接口。

- HashEmbedder  离线基线：字符 n-gram 哈希到固定维度再 L2 归一化。
                没有语义泛化能力，但能跑、可复现、零依赖，用来验证整条链路。
- APIEmbedder   在线：任何 OpenAI 兼容的 /embeddings（OpenAI、智谱、方舟、vLLM…）。
"""
import hashlib
import json
import urllib.request
from typing import List

import numpy as np


class HashEmbedder:
    name = "hash-ngram-512"

    def __init__(self, dim: int = 512, n: int = 3):
        self.dim, self.n = dim, n

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        text = text.lower()
        for size in (2, 3):
            for i in range(max(1, len(text) - size + 1)):
                gram = text[i : i + size]
                h = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16)
                v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])


class APIEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60):
        self.url = base_url.rstrip("/") + "/embeddings"
        self.key, self.model, self.timeout = api_key, model, timeout
        self.name = f"api-{model}"

    def embed(self, texts: List[str]) -> np.ndarray:
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        vecs = np.array([d["embedding"] for d in data["data"]], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


class VectorIndex:
    """极简向量索引：矩阵乘法 + argsort，够几千条用。"""

    def __init__(self, embedder):
        self.embedder = embedder
        self.meta, self.mat = [], None

    def add(self, chunks) -> None:
        if not chunks:
            return
        self.meta = [{"id": c.id, "doc": c.doc, "heading": c.heading} for c in chunks]
        self.mat = self.embedder.embed([c.heading + " " + c.text for c in chunks])

    def search(self, query: str, k: int = 4):
        if self.mat is None:
            return []
        q = self.embedder.embed([query])[0]
        sims = self.mat @ q
        order = np.argsort(-sims)[:k]
        return [(self.meta[i], float(sims[i])) for i in order]
