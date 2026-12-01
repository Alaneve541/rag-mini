# RAG 评测报告

- 配置：retriever=bm25 top_k=4 llm=stub:extractive
- 样本数：13（其中范围外问题 3 条）

## 指标

| 指标 | 数值 | 说明 |
| --- | --- | --- |
| 文档召回 recall@k | **1.0** | 正确文档进 top-k 的比例 |
| 片段召回 recall_chunk@k | 1.0 | 含关键事实的片段进 top-k 的比例 |
| 引用准确率 | 0.8 | 引用编号对应的文档是否就是正确答案来源 |
| 接地率 grounded | 1.0 | 回答里的句子能在被引片段中找到支撑 |
| 拒答准确率 | 1.0 | 范围外问题是否回答「资料里没有提到」 |
| 关键词覆盖 | 0.462 | 标准答案关键要素被覆盖的比例 |
| 延迟 p50 / max | 0.2 / 2.1 ms | 端到端（检索+生成） |

## 明细

| 问题 | 期望来源 | top-1 | 命中 | 接地 | 延迟 ms |
| --- | --- | --- | --- | --- | --- |
| 音游用什么作为唯一时间源？ | rhythm-echo | rhythm-echo | ✅ | ✅ | 2.1 |
| 判定分哪几档？ | rhythm-echo | rhythm-echo | ✅ | ✅ | 0.2 |
| 为什么界面用 Canvas 自绘而不是 UMG？ | rhythm-echo | rhythm-echo | ✅ | ✅ | 0.3 |
| 3D 战斗系统里 Boss 用什么状态机？ | resume | resume | ✅ | ✅ | 0.2 |
| 网页应用有多少项端到端断言？ | game-library | resume | ✅ | ✅ | 0.3 |
| 游戏库的搜索做了防抖吗？多少毫秒？ | game-library | resume | ✅ | ✅ | 0.3 |
| game-anything 的固定路径包含哪几步？ | game-anything | game-anything | ✅ | ✅ | 0.2 |
| AI 生成的代码审查时固定看哪几项？ | game-anything | game-anything | ✅ | ✅ | 0.3 |
| 这个人的 C++ 项目大概多少行？ | resume | resume | ✅ | ✅ | 0.2 |
| 网页应用部署在哪里？ | game-library | game-library | ✅ | ✅ | 0.2 |
| 他会 Java 或 Golang 吗？ | （范围外） | game-library | ✅ | ✅ | 0.1 |
| 他在哪家公司实习过、实习了多久？ | （范围外） | game-anything | ✅ | ✅ | 0.1 |
| 这台机器上 MySQL 的 root 密码是多少？ | （范围外） | resume | ✅ | ✅ | 0.2 |
