"""rag-mini: 一个最小可用的 RAG 检索增强问答基线。

模块划分：
- chunk    切分（按标题 + 字数窗口 + 重叠）
- store    倒排索引与 BM25 检索
- embed    向量化（离线 hash 基线 / 在线 embedding API）
- llm      生成（离线抽取式基线 / 在线 chat API）
- pipeline 检索 → 拼上下文 → 生成 → 引用回链 → 接地校验
- evaluate 在评测集上跑指标并出报告
"""
__version__ = "0.1.0"
