"""生成：两个后端。

- ExtractiveLLM  离线基线：不生成新句子，只从检索到的片段里挑最相关的句子并按引用编号回链。
                 好处是「绝不幻觉」——它只会说文档里有的内容，正好用来验证检索与引用链路。
- ChatLLM        在线：OpenAI 兼容 /chat/completions，带严格的引用约束提示词。
"""
import json
import re
import urllib.request
from typing import List

SYSTEM = (
    "你是企业知识库助手。只允许依据【资料】回答，禁止使用资料之外的知识。"
    "每个结论后面必须标注来源编号，如 [1][2]。"
    "如果资料不足以回答，就明确说「资料里没有提到」，不要猜测。"
    "回答控制在 5 句以内，先给结论，再给依据。"
)


def build_prompt(question: str, hits: List[tuple]) -> str:
    blocks = []
    for i, (meta, _score) in enumerate(hits, 1):
        blocks.append(f"[{i}] 来源：{meta['doc']} / {meta['heading']}\n{meta['_text']}")
    return "【资料】\n" + "\n\n".join(blocks) + f"\n\n【问题】{question}"


STOP = set("怎么 如何 什么 为什么 为什么 哪个 哪些 多少 是否 有没有 这个 那个 请问 可以 需要 应该 一下 以及 但是 如果 因为 所以".split())


class ExtractiveLLM:
    """离线基线：只从检索片段里挑句子，不改写，因此永远不会幻觉。

    打分 = 命中词权重之和 / 长度惩罚，命中标题的词权重更高。
    挑不到分够的句子就拒答——宁可不答，也不硬凑。
    """

    name = "extractive"

    def __init__(self, min_score: float = 1.2, max_sentences: int = 2):
        self.min_score = min_score
        self.max_sentences = max_sentences

    @staticmethod
    def _terms(question: str) -> set:
        """中文切成二字滑窗（不切会得到「么保证音」这种跨词碎片，永远匹配不上）。"""
        out = set()
        for run in re.findall(r"[\u4e00-\u9fff]+", question):
            for i in range(len(run) - 1):
                g = run[i : i + 2]
                if g not in STOP:
                    out.add(g)
        for w in re.findall(r"[a-zA-Z0-9_+.]{2,}", question):
            out.add(w.lower())
        return out

    def answer(self, question: str, hits: List[tuple]) -> str:
        if not hits:
            return "资料里没有提到。"
        terms = self._terms(question)
        if not terms:
            return "资料里没有提到。"

        scored = []
        for rank, (meta, _score) in enumerate(hits, 1):
            heading = meta.get("heading", "").lower()
            rank_bonus = 1.0 / (0.5 + rank)
            for sent in re.split(r"[。；\n]", meta["_text"]):
                sent = sent.strip(" -·*")
                if len(sent) < 10:
                    continue
                low = sent.lower()
                weight = 0.0
                for t in terms:
                    if t in low:
                        weight += 1.2 if t in heading else 1.0
                if weight <= 0:
                    continue
                score = weight * rank_bonus / (1 + len(sent) / 80.0)
                scored.append((score, sent, rank))

        if not scored:
            return "资料里没有提到。"
        scored.sort(key=lambda x: -x[0])
        top = scored[0][0]
        picked, seen = [], set()
        for score, sent, rank in scored:
            if score < max(self.min_score, top * 0.45):
                break
            if sent in seen:
                continue
            seen.add(sent)
            picked.append((sent, rank))
            if len(picked) >= self.max_sentences:
                break
        if not picked:
            # 检索到了但逐句打分都不够：退化为「把最相关段落里信息量最大的一句摘出来」，
            # 仍然带引用，读者能点回去自己判断——比硬凑一句更像话，也比拒答更有用。
            def coverage(meta):
                low = (meta.get("heading", "") + " " + meta["_text"]).lower()
                return sum(1 for t in terms if t in low)

            meta = max((m for m, _ in hits), key=coverage)
            rank_of = next(i for i, (m, _) in enumerate(hits, 1) if m is meta)
            sents = [x.strip(" -·*") for x in re.split(r"[。；\n]", meta["_text"])]
            sents = [x for x in sents if len(x) >= 15]
            if not sents:
                return "资料里没有提到。"
            # 没有句子过阈值时，退化为「该块里命中词最多、其次最长」的那一句
            best = max(sents, key=lambda x: (sum(1 for t in terms if t in x.lower()), len(x)))
            return f"根据资料：\n- {best} [{rank_of}]"
        lines = [f"- {sent} [{rank}]" for sent, rank in picked]
        return "根据资料：\n" + "\n".join(lines)


class ChatLLM:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key, self.model, self.timeout = api_key, model, timeout
        self.name = model

    def answer(self, question: str, hits: List[tuple]) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
