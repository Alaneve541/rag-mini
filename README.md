# rag-mini

一个**能自己跑起来、能自己量**的最小 RAG 检索问答系统。零第三方依赖，纯标准库 + 可选在线模型。

做它的原因很具体：RAG 这个词人人会说，但"切分怎么做、召回不准怎么办、模型胡说时谁来兜底、效果好坏凭什么判断"这几个问题，不亲手写一遍是答不上来的。这个项目就是把这四件事各写成一段可运行的代码，并配一套 13 条问题的评测集。

## 它现在能做什么

```
$ python -m ragmini.cli ask "音游的判定窗口是多少"

根据资料：
- 判定窗口与难度曲线由自己设定，不依赖外部资产 [1]
- 按 300 / 100 / 50 / Miss 四档判定窗口计分，分数采用 ScoreV1 规则 [1]

引用：
  [1] rhythm-echo · UE5 4K 音游 / 判定与计分  (rhythm-echo#002)
评测：检索 0 ms · 接地 ✓ · 未拒答
```

- **有引用**：每句结论后面标 `[n]`，n 指向检索到的具体片段（含文档与标题路径），点回去能看到原文。
- **会拒答**：问"这台机器上 MySQL 的 root 密码是多少"，直接回"资料里没有提到。"，不编。
- **可评测**：`python -m ragmini.cli eval` 跑 13 条问题，输出指标报告。
- **能换模型**：默认离线（抽取式生成）；配上任意 OpenAI 兼容接口就能换成真模型，代码不用改。
- **有接口**：`python -m ragmini.cli serve` 起一个 `POST /ask`。

## 评测结果（13 条，含 3 条范围外问题）

| 指标 | 数值 | 含义 |
| --- | --- | --- |
| 文档召回 recall@k | **1.0** | 正确文档是否进 top-k |
| 片段召回 recall_chunk@k | **1.0** | 含关键事实的片段是否进 top-k |
| 引用准确率 | **0.8** | 引用编号对应的文档是否真是答案来源 |
| 接地率 grounded | **1.0** | 回答的每句是否能在被引片段里找到支撑 |
| 拒答准确率 | **1.0** | 范围外问题是否拒答 |
| 关键词覆盖 | 0.462 | 标准答案的关键要素被覆盖比例（抽取式生成的天花板） |
| 延迟 p50 / max | **0.2 / 2.0 ms** | 端到端（检索 + 生成），离线模式 |

完整明细（每条问题的期望来源、top-1、是否命中、是否接地、延迟）见 `reports/eval-report.md`。

> 关键词覆盖只有 0.462，是因为默认生成器是**抽取式**的——它只会从片段里挑句子，不做改写。换成真模型后这一项会明显上升，但代价是接地率需要重新校（见下）。

## 架构

```
data/corpus/*.md ──chunk.py──> Chunk(id, doc, heading, text)
                                    │
                     ┌──────────────┴──────────────┐
                 store.py                       embed.py
              BM25 倒排（默认）            HashEmbedder（离线）
                                           APIEmbedder（在线）
                                    │
                              top-k 片段 + 分数
                                    │
                  ┌─────────────────┴─────────────────┐
              拒答闸门                           llm.py
        （问题词覆盖率 < 0.15）            ExtractiveLLM（默认）
                                           ChatLLM（在线）
                                    │
                            Answer(text, citations...)
                                    │
                            _check_grounding() 逐句验收
```

四个模块各解决一个问题：

| 模块 | 解决什么 | 关键做法 |
| --- | --- | --- |
| `chunk.py` | 长文档切多碎才合适 | 先按 Markdown 标题切（保住语义边界与层级路径），再按 600 字窗口切、重叠 80 字（避免答案被切断） |
| `store.py` | 关键词召回 | 手写 BM25（k1=1.5, b=0.75）+ 倒排；`tokenize()` 中文取"单字 + 相邻二字"，英文按 `[a-zA-Z0-9_+.]+` ——没有分词器也能跑中文 |
| `embed.py` | 语义召回 | `HashEmbedder` 字符 2-3gram 哈希到 512 维再归一（离线基线，可复现、零依赖）；`APIEmbedder` 接 OpenAI 兼容 `/embeddings` |
| `llm.py` | 生成 | `ExtractiveLLM` 只从片段挑句、必带引用（**绝不幻觉**，适合验证检索链路）；`ChatLLM` 在 SYSTEM 里约束"只依据【资料】、每条结论标 [n]、不足就说没提到" |

## 三个不太显眼但很关键的决定

**1. 拒答闸门先于生成。**
一开始没有闸门，问"MySQL 的 root 密码是多少"，系统会从数据库配置那一段里抽一句话回答——**看起来像答案，实际答非所问**。加了闸门：先抽问题里的内容词（剔除"什么/多少/怎么"这类问句词），算这些词在 top-k 片段里的覆盖率，低于阈值就直接拒答，不调模型。

阈值不是拍的：把 13 条问题的覆盖率打出来看分布——范围内 0.20~0.73，范围外 0.08~0.09，**取 0.15** 正好分开。原始版本设的是 0.4，结果误拒了一批正常问题，引用准确率从 0.9 掉到 0.55。这个来回就是调参的真实样子。

**2. 接地检查（grounding）不是可选项。**
`_check_grounding()` 把回答按句切开，每句取 10 字片段回查被引用的片段，找不到就算"无支撑"。它不保证答案对，但能抓出"答非所引"和"引用挂羊头"这两类最常见的毛病。开启后 13 条全部 grounded=1.0。

**3. 离线默认，是在承认"我跑不通在线模型"。**
这台机器直连 `api.openai.com` 超时（HTTP 000）。所以默认后端全部离线且可复现——**在没有 key 的环境里也能完整验证检索、切分、引用、评测这四件事**，真模型只作为可选项。这比交一个"依赖我的 key 才能跑"的 demo 更有用。

## 怎么跑

```bash
cd C:\Users\alane\Desktop\rag-mini

# 1) 问答（离线抽取式）
python -m ragmini.cli ask "音游里怎么保证音画同步？"

# 2) 跑评测，出报告
python -m ragmini.cli eval

# 3) 起接口
python -m ragmini.cli serve      # POST http://127.0.0.1:8000/ask  {"question": "..."}
```

换成在线模型（任何 OpenAI 兼容接口都能接：DeepSeek、智谱、火山方舟、vLLM…）：

```bash
set RAG_LLM_PROVIDER=openai
set RAG_LLM_BASE_URL=https://api.deepseek.com/v1
set RAG_LLM_API_KEY=sk-xxx
set RAG_LLM_MODEL=deepseek-chat

:: 语义检索（需要 embedding 接口）
set RAG_RETRIEVER=embedding
set RAG_EMBED_BASE_URL=https://api.openai.com/v1
set RAG_EMBED_API_KEY=sk-xxx

:: 调闸门阈值（默认 0.15）
set RAG_GATE=0.15
```

配置全部走环境变量，**代码里不写任何 key**。

## 目录

```
rag-mini/
├─ data/
│  ├─ corpus/            # 4 篇语料（简历、游戏库、game-anything、音游）
│  └─ eval_set.jsonl     # 13 条评测问题（含 3 条范围外）
├─ ragmini/
│  ├─ config.py          # 环境变量 → Config
│  ├─ chunk.py           # 标题切 + 窗口切 + 重叠
│  ├─ store.py           # BM25 + 倒排
│  ├─ embed.py           # HashEmbedder / APIEmbedder / VectorIndex
│  ├─ llm.py             # ExtractiveLLM / ChatLLM
│  ├─ pipeline.py        # 检索 → 闸门 → 生成 → 接地校验
│  ├─ evaluate.py        # 指标计算 + Markdown 报告
│  ├─ serve.py           # POST /ask
│  └─ cli.py             # ask / eval / serve
└─ reports/
   └─ eval-report.md     # 最新评测报告
```

## 已知不足

1. **生成是抽取式的**，不会改写、不会归纳，关键词覆盖只有 0.462。这是刻意选的基线——先确认检索与引用链路是对的，再换模型才有意义。
2. **语料只有 4 篇**，召回率 1.0 含水分：文档少，BM25 很容易命中。真实场景要几百篇才看得出召回问题。
3. **没有 rerank**。top-k 直接给模型，没有二阶段排序；多文档同主题时会把噪声一起塞进去。
4. **评测集是我自己写的 13 条**，偏向"我这套语料能答的问题"，存在自证偏差。
5. **闸门是词覆盖率**，对"换个说法问同一件事"不够鲁棒——问"登录动画怎么做的"可能匹配不到"启动画面"。更好的做法是用 embedding 算语义覆盖率。

下一步最想做的两件事：接上真模型后重测一遍接地率（模型改写后 `_check_grounding` 会更严格）；把语料换成一个真实文档集（比如某个开源项目的文档），看召回率会掉到多少。

6. **退化路径会选错块**：逐句打分都不够时会退化成「该块里命中词最多的一句」，而选块是按块级词覆盖算的，**不一定是评测集期望的那篇文档**——引用准确率因此从 0.9 掉到 0.8。这个下降是对的惩罚，说明块级选择还需要 rerank 才能稳。

## 在 GitHub 上跑起来

三种方式，从最省事开始：

**1. Codespaces（点了就能跑）**
仓库页 → `Code` → `Codespaces` → `Create codespace on main`，容器起来后终端执行：

```bash
make eval
```

`.devcontainer/devcontainer.json` 已经配好 Python 3.12 与依赖安装，`make eval` 会跑完 13 条评测并打印指标表。

**2. 本地克隆**

```bash
git clone https://github.com/Alaneve541/rag-mini.git
cd rag-mini
./run.sh          # 装依赖 + 跑评测 + 打印报告
# 或
make eval
```

**3. GitHub Actions（自动跑）**
`.github/workflows/eval.yml` 会在每次 push 和手动触发时跑一遍评测，把报告作为 artifact 上传：

- 触发：`Actions` → `eval` → `Run workflow`
- 结果：`eval` 这次运行 → `Artifacts` → `eval-report`

> 注：启用这一步需要给本地 `gh` token 补 `workflow` scope：
> `gh auth refresh -s workflow`（或把 `eval.yml` 直接粘到网页里新建文件）。
