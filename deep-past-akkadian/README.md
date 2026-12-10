# Deep Past Challenge — Translate Akkadian to English (Bronze · Top 5.3%)

> **Standing**: **Rank 141 / 2,674 (Top 5.3% · Kaggle Bronze Medal)** · `2026.03`  
> **Competition**: [Deep Past Challenge - Translate Akkadian to English](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)  
> **Metric**: Geometric mean of corpus BLEU and chrF++ — $\text{Score} = \sqrt{\text{BLEU} \times \text{chrF++}}$

---

## 1. 任务背景与为何选择 ByT5

赛题要求将约 4,000 年前的古亚述（Old Assyrian）楔形文字泥板拉丁转写文本翻译为英文。相较常规神经机器翻译，该任务具有三个强领域特征：

1. **高密度附加符号与苏美尔语意符**：转写中频繁出现 `š, ṣ, ṭ, ḫ, á, à, ₂, ₃`、苏美尔语意符（如 `KÙ.BABBAR` 表示白银）、限定符 `{d}` / `(ki)` 与残缺标记 `<gap>`。传统 BPE / SentencePiece 子词分词器会把罕见符号切碎并破坏构词规律。
2. **闪米特语族（Semitic）非连续辅音词根形态**：阿卡德语依赖三辅音词根内部元音屈折变化表示时态与语态。**ByT5（Byte-level T5）直接在 UTF-8 字节序列上建模（词表仅 256 字节 + 特殊 token）**，无需固定子词表，天然对变音符号、拼写变体和转写噪声极度鲁棒。
3. **字节序列长度带来的推理算力约束**：UTF-8 字节长度通常是子词长度的 3–4 倍，Self-Attention 的 $O(L^2)$ 计算量使多候选解码很容易撞上 Kaggle 断网单卡 T4 的 **9 小时硬红线**。

---

## 2. 方案总览与权重透明声明

> **开源权重致谢（Transparent Attribution）**：受限于时间与训练算力，本方案底层两个 `ByT5-Base`（~582M 参数）权重直接复用自社区公开微调 checkpoint，未从零自训底层权重：
> - **Model A**: `assiaben/final-byt5/byt5-akkadian-optimized-34x`
> - **Model B**: `mattiaangeli/byt5-akkadian-mbr-v2`
>
> 本人核心工作集中在 **`v3 → v6.2 → v6.3` 的推理集成重构、对齐赛评指标的几何均值 MBR 选优、T4 9h 算力预算治理与断网依赖排障，以及 7 项古亚述语领域后处理规则修复（`FIX-1~7`）**。

```mermaid
flowchart LR
    A["Old Assyrian Transliteration"] --> B["OptimizedPreprocessor<br/>diacritics / determinatives / fractions / &lt;gap&gt;"]
    B --> C1["Phase 1: Model A (ByT5-Base)<br/>beam=4 + 5 temps × 2 = 14 cands<br/>BF16 AMP · 6-Bucket Batching"]
    C1 --> U1["Unload GPU (~15.6 GB free)"]
    U1 --> C2["Phase 2: Model B (ByT5-Base)<br/>beam=4 + 5 temps × 2 = 14 cands<br/>BF16 AMP · 6-Bucket Batching"]
    C2 --> D["Phase 3: OldAssyrianPostprocessor<br/>FIX-1~7 domain normalization<br/>(28 candidates / sample)"]
    D --> E["Phase 4: GeometricMBRSelector<br/>Dedup → Length Filter [med/3, 3×med]<br/>Pairwise √(BLEU × chrF++) Consensus"]
    E --> F["submission.csv<br/>(ckpt every 200 rows)"]
```

---

## 3. 从 `v3` 到 `v6.3` 的关键实验迭代与排障

| 迭代维度 | 早期基线 (`v3`, `2026-03-10`) | 中间试错 (`v6.2`) | 最终提交 (`v6.3`, `2026-03-20`) | 根因与工程结论 |
| :--- | :--- | :--- | :--- | :--- |
| **MBR 效用函数** | 线性加权（`0.55·chrF + 0.25·BLEU + 0.20·Jaccard + length`） | 纯几何均值 $\sqrt{\text{BLEU}\times\text{chrF++}}$（`w=0.0`） | **纯几何均值 $\sqrt{\text{BLEU}\times\text{chrF++}}$** + 长度比预过滤 `[median/3, median×3]` | 线性加权会偏爱高 chrF++ 但词级冗长失真的译文，与赛题几何均值指标错位；对齐指标后必须过滤极端长度离群候选。 |
| **Beam 宽度排障** | `beam=4` + `diverse_beam=4` | 试探 `beam=5`（掉至 `35.7`） | **精准回退 `beam=4`**（`num_beams=8` 搜索，取 Top-4） | 实证发现 `beam=5` 比 `beam=4` 反降 `0.2`：纯几何均值对偏科/弱质量的第 5 条 beam 惩罚极重，会拉低全池共识分。 |
| **候选多样性配方** | `diverse_beam=4` + 4 温度 × 3 | 关闭 `diverse_beam` 与 `contrastive_search` | **`beam=4` + 5 温度 `[0.50, 0.65, 0.80, 1.00, 1.20]` × 2（`top_p=0.92`）→ 14/模型 = 28 候选** | 定位 `diverse_beam` 和 `contrastive_search` 为 9h 超时主因；把预算转投 5 档温度谱覆盖保守到激进的词汇/句式多样性，候选多样性较 20 候选基线提升 +40%。 |
| **T4 9h 时长治理** | 容易逼近或触发 9h 超时 | 实测单次 `generate()` ≈ `4s / 样本` | **6 次 `generate()`/样本/模型**（1 beam + 5 temps）≈ `5.3h`（稳低于 9h 红线） | 叠加 `BucketBatchSampler`（6 桶按词长分组减 padding）、自适应 beam（短句 `<100` token 减半）、BF16 AMP、双模型串行加载/释放防 15.6GB 显存 OOM，每 200 行落盘 checkpoint。 |
| **离线环境与排障** | 自建 `sacrebleu-wheels`（`sacrebleu 2.6.0`） | 自建 `optimum-wheels`（`optimum 2.1.0`）+ 热修 `contrastive-search` | 保留离线 `sacrebleu` 安装；`BetterTransformer` 在 `optimum 2.1 / PyTorch 2.9` 下优雅回退至原生 SDPA + BF16 | 在排查 `contrastive-search` 时手写热补丁修复了 `transformers 5.2` 下的 `model._get_initial_cache_position(cur_length, ...)` → `cur_len` typo；确认超时后关闭该路解码。 |

---

## 4. 七项古亚述语领域后处理修复（`FIX-1 ~ FIX-7`）

在早期公开后处理脚本的逐项核查中，我们发现若干会直接损伤 BLEU / chrF++ 甚至导致数值错误的规则缺陷，并在 `v6.3` 中完成系统修复（详见 [`src/akkadian_mbr.py`](./src/akkadian_mbr.py) 与 [`tests/test_akkadian_mbr.py`](./tests/test_akkadian_mbr.py)）：

| 编号 | 修复项 | 问题现象（旧脚本） | `v6.3` 修复实现 | 转换示例 |
| :--- | :--- | :--- | :--- | :--- |
| **FIX-1** | 商贸专名前缀补全 | `-(gold\|tax\|textiles)\b` 无前瞻边界，会误伤正常连字符复合词 | 增加空白前瞻 `(?<=\s)-(gold\|tax\|textiles)\b` | `10 minas -gold` → `10 minas pašallum gold` |
| **FIX-2** | 古亚述度量衡算术 Bug | 错误将 `5/12 shekel` 替换为 **`⅔ shekel 15 grains`** | 修正为 **`⅓ shekel 15 grains`**（1 shekel = 180 grains，$5/12 = 4/12 + 1/12 = \frac{1}{3} + 15\text{ grains}$） | `5/12 shekel` → `⅓ shekel 15 grains` |
| **FIX-3** | 弯引号标准化 | 将弯引号 `“”‘’` 直接删空，破坏古亚述书信直接引语结构 | 标准化为 ASCII `"` 与 `'` | `“Thus speaks PN”` → `"Thus speaks <gap>"` |
| **FIX-4** | 斜杠备选注释清洗 | 粗暴清洗会误删 `1/2`、`5/12` 等分数，保守模式又彻底跳过 | 负向环视正则 `(?<![0-9/])\s+/\s+(?![0-9])\S+` 仅清词条注释、保护数字分数 | `silver / payment of 1/2 mina` → `silver of 1/2 mina` |
| **FIX-5** | `<gap>` 哨兵保护与符号清洗 | 全量删除 `<>` 与括号会破坏 `<gap>` 与有效括号注释 | 先折叠连续 `<gap>` 并用 `\x00GAP\x00` 哨兵保护，仅剔除 `——<>⌈⌋⌊[]+ʾ;` 与杂散 `<<...>>`/`..+`/`xx+`，保留 `()` | `[broken] <gap> <gap> (Kanesh)` → `broken <gap> (Kanesh)` |
| **FIX-6** | 变音字符对齐 | 残留 `ḫ / Ḫ` 与参考译文字符集口径不一致 | 统一映射 `ḫ → h`、`Ḫ → H` | `ḫurāṣum` → `hurāṣum` |
| **FIX-7** | 字节级复读去重与月份规范 | ByT5 偶发 2–4 词短语循环复读；罗马月份格式不统一 | 参数化 1–4-gram 循环折叠（`ngram_dedup_max=4`）+ `Month I–XII → Month 1–12` + 标点空格规范化 | `to the city to the city in Month IV` → `to the city in Month 4` |

---

## 5. 代码文件与本地自检

- **Kaggle 提交版 Notebook**：[`notebooks/dual-byt5-geometric-mbr-v6.3.ipynb`](./notebooks/dual-byt5-geometric-mbr-v6.3.ipynb)（清理输出后的真实 `v6.3` T4 断网推理代码）
- **独立可复用模块**：[`src/akkadian_mbr.py`](./src/akkadian_mbr.py)（零重依赖，支持优先调用 `sacrebleu` 并在无 `sacrebleu` 环境下自动回退纯 Python BLEU/chrF++ 评分）
- **单元测试**：[`tests/test_akkadian_mbr.py`](./tests/test_akkadian_mbr.py)

```bash
python -m unittest discover -s deep-past-akkadian/tests -v
```

---

## 6. 赛后复盘与上限剖析（对照金牌方案）

> **声明**：以下内容为赛后学习社区金牌 Write-up 的系统复盘总结，并非本人赛中实现。

推理侧的双 `ByT5-Base` 几何均值 MBR + 7 项后处理已经把固定开源权重压榨到 **~36 分段（Top 5.3% 铜牌）**；而前 3 名金牌分数达到了 **41.5 – 42.9**。逐一对照后结论非常明确——**全场主干几乎清一色是 ByT5，决定 6–7 分代差的 100% 是上游数据工程与模型尺度**：

1. **1st（DataTech Club，Private LB `~42.895`）**：针对官方仅 ~1.56k 篇文档级平行语料且存在长短文偏移的瓶颈，搭建 3 套 PDF-OCR / 前沿 LLM 解析清洗管线挖掘官方附带的亚述学出版物（`publications.csv`），构建 6 份扩展训练集，微调 **11 个 `ByT5-XL`（3.7B）** 模型，再用 **CTranslate2** 加速推理并结合 MBR 共识选优。
2. **2nd（KE WU，Private LB `~41.931`）**：“数据对齐胜过盲目堆叠模型”的典范——**仅靠单个 `ByT5-Large`** 即拿下全场第 2。其核心是结合 OARE 词典词索引作为锚点的双 LLM 管线（*Breaker* 将 1,558 篇文档精准切分为 9,378 条句对，*Fixer* 修复错位残片得到 11,302 条句对），并实验证伪了凭空合成伪译文的负收益。
3. **3rd（Raja Biswas & darraghdog，Private LB `~41.509`）**：围绕古亚述语词法与语法套语构造 ~35 万条合成语料先做持续预训练（CPT），再在高质量平行句对上做 SFT。

**核心复盘收获**：在低资源专业翻译中，推理侧 MBR 与领域规则能稳定兜底并榨干既有权重潜力，但无法突破训练集规模与长短文分布偏移的天花板；面对同类任务，应优先把算力与工程精力投入「多模态/LLM 文献抽取 → 词典锚定句子对齐 → 更大尺度 ByT5 + CTranslate2 量化部署」。
