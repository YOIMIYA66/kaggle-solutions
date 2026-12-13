[← Kaggle Solutions](../README.md) · Machine Translation · `2026.03`

# Deep Past Challenge — 古亚述语翻译与 MBR 选句工程复盘

> **Standing**: 🥉 **Rank 141 / 2,674 (Top 5.3% · Kaggle Bronze)**（对应赛时存档 [`v6.3`](notebooks/dual-byt5-geometric-mbr-v6.3.ipynb)）  
> **Competition**: [Deep Past Challenge - Translate Akkadian to English](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)  
> **Official Metric**: Corpus-level geometric mean $\text{Score} = \sqrt{\text{BLEU} \times \text{chrF++}}$  
> **Quick Links**: [v6.3 赛时存档](notebooks/dual-byt5-geometric-mbr-v6.3.ipynb) · [v6.4 赛后修订版](notebooks/dual-byt5-replay-v6.4.ipynb) · [核心源码](src/akkadian_mbr.py) · [离线回放脚本](examples/replay.py)

> **透明归属声明（Transparent Attribution）**：受限于训练算力与赛程，本方案底层两个 `ByT5-Base`（~582M）权重复用自社区公开检查点——**Model A** [`assiaben/final-byt5/byt5-akkadian-optimized-34x`](https://www.kaggle.com/datasets/assiaben/final-byt5) 与 **Model B** [`mattiaangeli/byt5-akkadian-mbr-v2`](https://www.kaggle.com/models/mattiaangeli/byt5-akkadian-mbr-v2)。本人工作聚焦于 `v3 → v6.3` 双模型推理集成、T4 9h 算力治理、离线依赖排障与 7 组领域后处理修复；下文的零分回退实验、数字/月份边界修复、单元测试与 `v6.4` 候选缓存流水线均为**赛后验证与修订**（未重新提交线上榜单）。

---

## 1. 任务特征与系统架构（为何选择 ByT5）

赛题要求将约 4,000 年前的古亚述（Old Assyrian）商贸泥板拉丁转写译为英文。这类文本有三个强领域特征，直接决定了模型与推理架构：

1. **高密度附加符号与混合记号**：转写中混杂变音字符（`š, ṣ, ṭ, ḫ, á, à, ₂, ₃`）、苏美尔语意符（如 `KÙ.BABBAR` 表示白银）、限定符 `{d}` / `(ki)`、残缺标记 `<gap>` 以及精确度量衡分数。常规 BPE / SentencePiece 子词表会把低频符号切碎并破坏构词规律。
2. **闪米特语族（Semitic）非连续辅音词根形态**：阿卡德语通过三辅音词根内部元音屈折变化表达时态与语态。**ByT5 直接在 UTF-8 字节序列上建模（256 字节 + 特殊 token）**，无需固定子词表，天然对变音符号与转写噪声鲁棒。
3. **逐字节解码的算力代价**：UTF-8 字节长度通常是子词的 3–4 倍，Self-Attention 的 $O(L^2)$ 开销与长自回归步数让多候选集成很容易撞上 Kaggle 断网单卡 T4 的 **9 小时硬红线**。

```mermaid
flowchart LR
    A["Old Assyrian Transliteration"] --> B["OptimizedPreprocessor<br/>diacritics / determinatives / fractions / &lt;gap&gt;"]
    B --> C1["Phase 1: Model A (ByT5-Base)<br/>beam=4 + 5 temps × 2 = 14 cands<br/>Sequential GPU · Bucket Batching"]
    C1 --> U1["Unload GPU (~15.6 GB VRAM)"]
    U1 --> C2["Phase 2: Model B (ByT5-Base)<br/>beam=4 + 5 temps × 2 = 14 cands<br/>Sequential GPU · Bucket Batching"]
    C2 --> D["Phase 3: OldAssyrianPostprocessor<br/>FIX-1~7 domain normalization<br/>(28 candidates / sample)"]
    D --> E["Phase 4: GeometricMBRSelector<br/>Dedup → Length Filter [med/3, 3×med]<br/>Pairwise Sentence Utility Consensus"]
    E --> F["submission.csv"]
```

---

## 2. 赛后关键发现：MBR 零分回退如何改变量词单位

在早期记录中，我把 `v6.3` 的选句函数简称为“纯几何均值 MBR”。赛后逐行审计源码时发现，代码里实际存在一个**零分回退分支**，且候选间句级共识与赛题全语料指标并不等价：

- 当某对候选的句级 BLEU 或 chrF++ 有一项为 `0` 时，`v6.3` 并没有输出 `0`，而是回退到 `0.5 * max(BLEU, chrF++)`。
- 构造一条古亚述商贸短句的合成候选池 `["five minas", "five shekels", "one mina"]`，固定 SacreBLEU `2.6.0`、去重与长度过滤，只切换零分分支：

![三条候选的平均效用：strict 模式选择 five shekels，v6.3 回退模式选择 five minas。](../assets/mbr.svg)

| 候选译文 | 严格句级几何均值 (`strict`) | `v6.3` 零分回退 (`v6.3`) |
| :--- | :---: | :---: |
| `five minas` | `16.06` | **`24.21` (WIN)** |
| `five shekels` | **`16.86` (WIN)** | `17.66` |
| `one mina` | `0.00` | `7.30` |

6 个有向候选对里有 4 对触发了零分分支。加入回退后，`five minas` 从 `one mina` 额外分得了字符级 chrF++ 相似度，反超 `five shekels`——**仅改变一行零分分支，就把“五舍客勒”选成了“五米那”**。需要强调的是，这组人工样例没有参考译文，它证明的是**效用函数对计量单位的决策敏感性**，而两种策略在真实验证集上的净收益必须通过缓存候选做离线对照来判定（见第 5 节）。

<details>
<summary>展开评分公式与选择器实现细节</summary>

[官方评分](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/overview/timeline)先汇总全语料统计量再算 $\sqrt{\mathrm{BLEU}\times\mathrm{chrF++}}$；推理阶段缺少真实参考译文，只能用候选池内其他译文互作参考：

$$
\hat{y} = \arg\max_{y \in C} \frac{1}{|C|-1}\sum_{z \in C,\ z \ne y} u(y, z)
$$

令 $b$、$c$ 分别为 SacreBLEU 的句级 `BLEU(effective_order=True)` 与 `CHRF(word_order=2)`：
- `zero_policy="strict"`：$u_{\text{strict}}(y, z) = \sqrt{bc}$。
- `zero_policy="v6.3"`（默认，兼容赛时行为）：当 $b > 0 \land c > 0$ 时取 $\sqrt{bc}$，否则取 $\frac{1}{2}\max(b, c)$。

实现约定（见 [`src/akkadian_mbr.py`](src/akkadian_mbr.py)）：
- 超过 2 条候选时保留词数位于 $[\text{median}/3,\ 3\times\text{median}]$ 内的项，剔除极端截断或冗长幻觉。
- 去重后每条唯一候选权重相同（重复生成频次当前不加权，这是值得后续单独消融的假设），平局保留先出现者。
- 28 条互异候选最多评估 $28 \times 27 = 756$ 次有向句对；无 `sacrebleu` 环境下自动回退纯 Python 近似评分供基础单测使用，正式回放强制使用 `sacrebleu`。

</details>

---

## 3. 赛时迭代、算力治理与排障记录（`v3 → v6.3`）

| 迭代维度 | 早期基线 (`v3`, `2026-03-10`) | 中间试错 (`v6.2`) | 最终提交 (`v6.3`, `2026-03-20`) | 工程判断与事后审视 |
| :--- | :--- | :--- | :--- | :--- |
| **MBR 效用函数** | 线性加权（`0.55·chrF + 0.25·BLEU + 0.20·Jaccard + length`） | 改为几何均值 + 零分回退（`w=0.0`） | 沿用 `w=0.0` 分段效用 + `[med/3, 3×med]` 长度过滤 | 线性组合难以归因且与几何均值错位；赛后明确需把 `strict` 与 `v6.3` 回退拆分对照。 |
| **Beam 数量选择** | `beam=4` + `diverse_beam=4` | 试探 `beam=5`（赛时笔记记为 `35.7`） | 回退 `beam=4`（`num_beams=8`，短句自适应降至 `4`） | **诚实标注**：赛时笔记里 `35.9`（`beam=4`）与 `35.7`（`beam=5`）同时存在 MBR 配置差异，不能仅凭这两次提交把 `0.2` 波动单因子归因于第 5 条 beam，需通过 `v6.4` 候选缓存做隔离复验。 |
| **候选池配方** | `diverse_beam=4` + 4 温度 × 3 | 关闭 `diverse_beam` 与 `contrastive_search` | **`beam=4` + 5 温度 `[0.50, 0.65, 0.80, 1.00, 1.20]` × 2（`top_p=0.92`）→ 14/模型 = 28 条** | 相比 20 条基线，**原始候选数增加 40%**；但真正的多样性增量需统计去重后剩余条数及候选间平均相似度。 |
| **T4 9h 预算治理** | 容易逼近或触发 9h 超时 | 实测每样本 4 次调用约 `16s` | 6 次 `generate()`/批/模型 + 6 桶分组 + 双模型串行加载/卸载释放显存 | 日志里的 `~5.3h` 来自 `6 × 4s × 400 × 2 / 3600` 的**调用次数估算**（未计入模型加载、批长分布与后处理）；且 `v6.3` 每 200 行写盘仅覆盖最后 MBR 阶段，无法断点续跑 GPU 生成。 |
| **离线环境排障** | 自建 `sacrebleu-wheels`（`2.6.0`） | 自建 `optimum-wheels`（`2.1.0`）+ 热修 `contrastive-search` | 保留 `sacrebleu` 离线包；`BetterTransformer` 在新栈下优雅回退原生 SDPA | 排查 `contrastive-search` 时手写热补丁修复了 `transformers 5.2` 下的 `cur_length → cur_len` typo；确认超时后关闭该路径，`v6.4` 已清理未使用补丁。 |

### What Didn't Work & What I Got Wrong

- **高开销多样性解码（`diverse_beam` / `contrastive_search`）**：在逐字节解码的 ByT5 上耗时过高，极易触发 T4 9h 断网超时；在时间受限时不如把预算给固定宽度的多温度采样。
- **把“候选数 +40%”与混淆对比当成确定结论**：赛中忙于冲刺提交，没有按样本缓存候选池，导致事后无法在 CPU 上对 `beam=4 vs 5`、规则开关和效用函数做零成本单因子消融。
- **只测正向样例，漏测保留边界**：`v6.3` 的后处理规则在正常样例上都工作良好，却在 `10.5 shekels`、`11/12 shekel`、`Month X` 等边界样例上静默出错（详见下节）。

---

## 4. 古亚述语领域后处理（`FIX-1 ~ FIX-7`）与赛后边界修复

### 赛时确立的七组领域规则（`FIX-1 ~ FIX-7`）

| 编号 | 规则项 | 期望行为 | 必须守住的反例边界 |
| :--- | :--- | :--- | :--- |
| **FIX-1** | 商贸专名前缀补全 | `10 minas -gold` → `10 minas pašallum gold`（含 `-tax` / `-textiles`） | 正常连字符词 `high-gold` 原样保留（依赖空白前瞻 `(?<=\s)`） |
| **FIX-2** | 古亚述度量衡换算 | `5/12 shekel` → `⅓ shekel 15 grains`（1 shekel = 180 grains，修掉旧脚本误写 `⅔` 的算术 Bug） | `11/12 shekel`、`1/12 mina`、裸 `1/12` 不得误触 |
| **FIX-3** | 弯引号标准化 | `“Thus speaks PN”` → `"Thus speaks <gap>"` | 保留直接引语结构，且 `<gap>` 前后不向引号内侧多塞空格 |
| **FIX-4** | 斜杠备选注释清洗 | 删除 `silver / payment` 中的词条备选 `/ payment` | 负向环视严格保留 `1/2`、`3/4` 等数字分数 |
| **FIX-5** | `<gap>` 哨兵保护与残缺符号清洗 | 折叠连续 `<gap>`，剔除 `——<>⌈⌉⌋⌊[]+ʾ;` 与杂散标记 | 保留 `(Kanesh)` 等正文括注（同时补齐了 `v6.3` Notebook 漏删右括号 `⌉` 的差异） |
| **FIX-6** | 变音字符对齐 | `ḫ → h`、`Ḫ → H` 统一口径 | 仅转换约定映射，不误改其他拉丁附加符 |
| **FIX-7** | 字节级复读折叠与月份规范 | 折叠连续 1–4 词复读片段；`Month I–XII` → `Month 1–12` | `Month X` 必须先于 `<gap>` 规则执行，同时保留独立 `x → <gap>` |

### 赛后代码审计修复的 6 类真实边界 Bug

在独立模块 [`src/akkadian_mbr.py`](src/akkadian_mbr.py) 与赛后 [`v6.4`](notebooks/dual-byt5-replay-v6.4.ipynb) 中，通过构造反向边界用例定位并修复了 `v6.3` 中的以下缺陷（均为人工边界用例，不据此推算赛时榜单损益）：

| 原始输入 | `v6.3` 实际输出 | 修复后输出 | 根因 |
| :--- | :--- | :--- | :--- |
| `10.5 shekels` | `1½ shekels` | `10.5 shekels` | `_EXACT_FRAC_RE` 缺少左边界，匹配了 `10.5` 尾部的 `0.5` |
| `0.5000` | `½000` | `½` | 未先整体归一化小数，直接替换了前缀 `0.5` |
| `11/12 shekel` | `115 grains` | `11/12 shekel` | 缺少左边界，把 `11/12` 后半段当作 `1/12` |
| `1/12 mina` | `15 grainsmina` | `1/12 mina` | 旧正则中单位 `shekel` 可选且吞掉空格 |
| `1/12 shekels` | `15 grainss` | `15 grains` | 旧正则未匹配复数 `s` 后缀 |
| `Month X` | `Month <gap>` | `Month 10` | 大小写不敏感的独立 `x` 残缺规则先于罗马月份规则执行 |

此外，我们将 `<gap>` 哨兵恢复改为按字符边界按需补空格，彻底解决了 `"Thus speaks PN"` 闭引号前残留空格以及 `He said PN "hello"` 误删开引号前空格的边界问题。**核心工程收获：每写一条“应该替换”的正则测试，必须成对配一条“邻近形态必须保留”的负例测试。**

---

## 5. 本地复现与可控消融实验设计

在仓库根目录安装 CPU 依赖后即可运行合成回放与全部单元测试（覆盖基础规则、数字/月份回归、回放逻辑与解码切片 mock）：

```bash
python -m pip install -r requirements.txt
python deep-past-akkadian/examples/replay.py --details
python -m unittest discover -s deep-past-akkadian/tests -v
```

### 面向验证集的三组可控单因子消融（基于 `v6.4` 候选缓存）

为避免赛时混淆实验重演，[`src/inference.py`](src/inference.py) 与 [`dual-byt5-replay-v6.4.ipynb`](notebooks/dual-byt5-replay-v6.4.ipynb) 支持在允许保存输出的本地验证集（按文档 ID 分组切分，并注明公开权重是否可能见过样本）上一次性生成带来源标签（`model / kind / temperature / index`）的 `candidates.jsonl`，随后在纯 CPU 上完成零成本单因子回放：

| 验证假设 | 固定项与变量 | 报告指标 |
| :--- | :--- | :--- |
| 第 5 条 beam 是否拖累共识 | `BEAM_COUNT=5`（统一搜索宽度 8）缓存一次，回放比较 `--beam-limit 4` vs `--beam-limit 5` | 译文改变率、语料级 BLEU/chrF++/几何均值、典型变化实例 |
| 零分回退是否净受益 | 固定同一候选池与后处理，回放自动对比 `strict` vs `v6.3` | 零分句对触发占比、选句改变率、语料级得分 |
| 领域规则是否净受益 | 固定同一候选池与选句器，比较默认开启 vs `--no-post` | 规则命中数、金额/单位误改抽检、语料级得分 |

<details>
<summary>Kaggle 离线运行 v6.4 与 Notebook 同步说明</summary>

1. 上传自包含的 [`notebooks/dual-byt5-replay-v6.4.ipynb`](notebooks/dual-byt5-replay-v6.4.ipynb) 并启用 CUDA GPU。
2. 核对首单元路径：`TEST`（比赛 `test.csv`）、`MODELS`（`assiaben` 与 `mattiaangeli` 检查点）、`WHEELS`（离线 `sacrebleu==2.6.0` wheels 目录）。未挂载测试文件时默认仅跑 CPU 演示。
3. 如在本地验证集做消融，开启 `SAVE_POOLS=True`、`BEAM_COUNT=5` 生成 `candidates.jsonl` 后在本地执行：
   ```bash
   python deep-past-akkadian/examples/replay.py candidates.jsonl --beam-limit 4 --details
   python deep-past-akkadian/examples/replay.py candidates.jsonl --beam-limit 5 --details
   python deep-past-akkadian/examples/replay.py candidates.jsonl --beam-limit 4 --no-post
   ```
4. 源码维护入口为 [`src/akkadian_mbr.py`](src/akkadian_mbr.py) 与 [`src/inference.py`](src/inference.py)；修改后运行 `python deep-past-akkadian/notebooks/sync.py` 自动同步 `v6.4.ipynb`（CI 通过 `--check` 防止漂移）。

</details>

---

## 6. 赛后金牌复盘与「如果再给我 48 小时」

> **声明**：以下为赛后学习社区金牌 Write-up 的复盘总结，并非本人赛中实现。跨队方案同时改变了数据、模型规模与推理策略，因此不把分差做单因子百分比归因。

双 `ByT5-Base` 推理集成 + MBR + 领域规则已经把固定开源权重推进到 Top 5.3% 铜牌，而前排金牌方案集中突破了**上游数据规模、句对对齐质量与模型尺度**三大瓶颈：

1. **1st（DataTech Club，[原文](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/writeups/dpc-1st-data-quality-dictates-everything)）**：直面官方仅 ~1.56k 篇文档级平行语料且存在长短文分布偏移的瓶颈，构建多套 PDF-OCR / LLM 解析清洗管线从官方附带亚述学文献（`publications.csv`）中挖掘高质量平行语料，微调 **11 个 `ByT5-XL`（3.7B）**，再用 **CTranslate2** 加速推理并结合 MBR 共识选优。
2. **2nd（KE WU，[原文](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation/writeups/2nd-place-data-centric-akkadian-nmt)）**：“数据对齐胜过盲目堆叠模型”的典范——**仅靠单个 `ByT5-Large`** 拿下全场第 2。核心是以 OARE 词典索引作锚点的双 LLM 管线（*Breaker* 将文档精准切分为句对，*Fixer* 修复错位残片），并实验证伪了凭空合成伪译文的负收益。
3. **3rd（Raja Biswas & darraghdog）**：围绕古亚述语词法与商贸套语构造大规模合成语料先做持续预训练（CPT），再在高质量平行句对上微调。

### If I Had Another 48 Hours

如果重新分配最后 48 小时与算力，我会按以下顺序推进，而不是盲目加更多温度采样：
1. **错误归因拆桶（第 0–8h）**：在按文档 ID 隔离的本地验证集上缓存候选池，先区分“正确金额/单位已在候选池里但被 MBR/后处理丢掉”还是“所有 28 条候选都错”。
2. **选句与后处理闭环（第 8–16h）**：基于同一份缓存跑通 `strict vs v6.3`、`beam=4 vs 5` 与分规则开关三组 CPU 回放，单独统计金额、单位、专名和长句上的得失。
3. **上游对齐验证（第 16–48h）**：如果错误集中在候选池整体缺失，则固定模型与解码参数，在同批文档上优先验证句对切分与对齐清洗（借鉴 2nd 思路），确认数据净收益后再决定是否扩大模型尺度或引入 CTranslate2。
