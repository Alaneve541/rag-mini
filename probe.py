import io, re, sys
sys.path.insert(0, r"C:\Users\alane\Desktop\rag-mini")
from ragmini.config import Config
from ragmini.cli import load_corpus
from ragmini.pipeline import RagPipeline
from ragmini.llm import ExtractiveLLM

out = io.open(r"C:\Users\alane\Desktop\rag-mini\reports\probe.txt", "w", encoding="utf-8")

p = RagPipeline(Config(), load_corpus())
q = "音游里怎么保证音画同步？"
ans = p.ask(q)
terms = ExtractiveLLM._terms(q)
out.write(f"question={q}\nterms={sorted(terms)}\nretrieved={len(ans.retrieved)}\n\n")

scored = []
for rank, meta in enumerate(ans.retrieved, 1):
    h = meta.get("heading", "").lower()
    out.write(f"[rank {rank}] {meta['doc']} / {meta['heading']}\n")
    for sent in re.split(r"[。；\n]", meta["_text"]):
        sent = sent.strip(" -·*")
        if len(sent) < 10:
            continue
        w = 0.0
        for t in terms:
            if t in sent.lower():
                w += 1.5 if t in h else 1.0
        if w > 0:
            scored.append((w / (1 + len(sent) / 80.0) / (0.5 + rank), sent, rank, w))

scored.sort(key=lambda x: -x[0])
out.write("\n--- scored top ---\n")
for s in scored[:8]:
    out.write(f"{s[0]:.2f} rank{s[2]} w={s[3]} | {s[1][:60]}\n")
out.write(f"\ntotal scored={len(scored)}\n")
out.close()
print("done")
