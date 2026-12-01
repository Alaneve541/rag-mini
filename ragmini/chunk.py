"""切分：先按 Markdown 标题切段，再按字数窗口二次切分，带重叠。"""
from dataclasses import dataclass, asdict
from typing import List


@dataclass
class Chunk:
    id: str
    doc: str
    heading: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_by_heading(text: str) -> List[tuple]:
    """返回 [(heading, body)]，heading 记录层级路径便于引用时展示。"""
    out, stack, buf = [], [], []

    def flush():
        body = "".join(buf).strip()
        if body:
            out.append((" / ".join(x for x in stack if x), body))
        buf.clear()

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            title = line.strip("# ").strip()
            stack = stack[: level - 1] + [title]
        else:
            buf.append(line + "\n")
    flush()
    return out


def _window(body: str, max_chars: int, overlap: int) -> List[str]:
    if len(body) <= max_chars:
        return [body]
    parts, start = [], 0
    step = max(1, max_chars - overlap)
    while start < len(body):
        parts.append(body[start : start + max_chars])
        start += step
    return parts


def chunk_document(doc_id: str, text: str, max_chars: int = 600, overlap: int = 80) -> List[Chunk]:
    chunks: List[Chunk] = []
    for heading, body in _split_by_heading(text):
        for i, piece in enumerate(_window(body, max_chars, overlap)):
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{len(chunks):03d}",
                    doc=doc_id,
                    heading=heading or doc_id,
                    text=piece.strip(),
                )
            )
    return chunks
