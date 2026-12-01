"""配置：全部从环境变量读，代码里不写死任何 key。"""
import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Config:
    # 生成侧：stub（离线抽取式）/ openai（任何 OpenAI 兼容接口：DeepSeek、智谱、方舟、vLLM…）
    llm_provider: str = field(default_factory=lambda: _env("RAG_LLM_PROVIDER", "stub"))
    llm_base_url: str = field(default_factory=lambda: _env("RAG_LLM_BASE_URL"))
    llm_api_key: str = field(default_factory=lambda: _env("RAG_LLM_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "gpt-4o-mini"))

    # 检索侧：bm25（离线）/ embedding（在线向量）
    retriever: str = field(default_factory=lambda: _env("RAG_RETRIEVER", "bm25"))
    embed_base_url: str = field(default_factory=lambda: _env("RAG_EMBED_BASE_URL"))
    embed_api_key: str = field(default_factory=lambda: _env("RAG_EMBED_API_KEY"))
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", "text-embedding-3-small"))

    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "4")))
    max_chars: int = field(default_factory=lambda: int(_env("RAG_MAX_CHARS", "600")))
    overlap: int = field(default_factory=lambda: int(_env("RAG_OVERLAP", "80")))
    timeout: float = field(default_factory=lambda: float(_env("RAG_TIMEOUT", "60")))

    def describe(self) -> str:
        return (
            f"retriever={self.retriever} top_k={self.top_k} "
            f"llm={self.llm_provider}:{self.llm_model if self.llm_provider != 'stub' else 'extractive'}"
        )
