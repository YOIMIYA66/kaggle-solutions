# NVIDIA Nemotron Model Reasoning Challenge (Bronze · Top 6.1%)

> **Standing**: **Rank 256 / 4,185 (Top 6.1% · Kaggle Bronze Medal)** · `2026.06`  
> **Competition**: [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)  
> **Backbone**: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (Hybrid Mamba-2 SSM + GQA Transformer + 128-Expert MoE, 30B total / ~3B active)  
> **Submission & Eval**: PEFT LoRA Adapter (`submission.zip`, strict `rank ≤ 32`) evaluated via fixed official vLLM (`temperature=0.0`) with `\boxed{answer}` Exact-Match Accuracy

---

## 1. 赛题机制与架构约束

NVIDIA Research 发起本赛题旨在提升开源小激活参数大模型在**结构化多步归纳规则推理**上的泛化能力。与常规数学问答不同，本赛题有以下硬性机制：

1. **7 类隐藏规则归纳任务（官方训练集 9,500 题）**：每道题给出若干组「输入 → 输出」示例，要求模型归纳隐藏规则并推演最后一个查询输入，最终以 `\boxed{answer}` 格式输出：
   - `bit_manipulation`（多步位运算变换）
   - `equation_numeric`（数值算式归纳）
   - `cryptarithm`（字母算谜 / CSP 约束满足）
   - `text_cipher`（字符移位/替换/重排密码）
   - `numeral_system`（自定义进制/记数系统转换）
   - `unit_conversion`（多步链式单位换算）
   - `gravity`（二维字符矩阵重力/碰撞演化）
2. **严禁提交自定义推理脚本**：评测端由 Kaggle 后台固定将选手提交的 `rank ≤ 32` LoRA 权重包合并到 `Nemotron-3-Nano-30B-A3B-BF16` 上，使用统一 **vLLM（`temperature=0.0`）** 贪心解码并做 `\boxed{...}` 精确匹配。所有提分都必须内化到 LoRA 权重本身。
3. **Hybrid Mamba-2 + Transformer MoE 架构特殊性**：主干交替堆叠大量线性复杂度的 **Mamba-2（SSM）** 层、少量 GQA Attention 层与 128 专家 MoE MLP 层（单 token 激活约 3B 参数）。这使微调与权重转换面临独特的状态串扰、显存、算子兼容及融合投影降秩挑战。

---

## 2. 从 `0.53` 官方基线到 `0.86` 适配器与 `~0.92` 金牌的技术演进

```mermaid
flowchart LR
    S0["Stage 0 · Official Starter<br/>Untrained 4-module LoRA shell<br/>0.53 Pub / 0.556 Priv"] --> S1["Stage 1 · Early SFT<br/>packing=False · all-linear · len=2048<br/>Blackwell kernel fallback<br/>0.65–0.68"]
    S1 --> S2["Stage 2 · Verified CoT SFT<br/>2,907 rule-checked CoT rows<br/>len=4096 · lr=1e-5~5e-5<br/>0.72 Pub / 0.732 Priv"]
    S2 --> S3["Stage 3 · Full Curated CoT + Hybrid LoRA<br/>~7,830 stratified CoTs · len=8192<br/>9-module LoRA + QR/SVD rank-32 unpack<br/>0.85–0.86 Pub / 0.832–0.848 Priv"]
    S3 -.->|"Post-Mortem · Gold Paradigm"| S4["Stage 4 · Gold Top 3 (~0.920)<br/>Deterministic Python Symbolic Solvers<br/>Memorization-Computation Split<br/>HEX Compression + Prompt-Masked SFT"]
```

| 阶段 | 代表公开参考 / 配置 | Public / Private | 核心工程增量（相对上一阶段） |
| :--- | :--- | :---: | :--- |
| **0. 官方 Starter** | `ryanholbrook/nvidia-nemotron-submission-demo` | `0.53` / `0.556` | 未训练的 `r=32, alpha=16, dropout=0.05` 4 模块 LoRA 空壳（`in_proj\|out_proj\|up_proj\|down_proj`，880M = 2.71%），演示 `submission.zip` 评测流。 |
| **1. 早期 SFT 基线** | `dennisfong` / `kienngx` V1–V6 | `0.65–0.68` / `0.656–0.684` | ① 子采样 600–1,200 题，强制 **`packing=False`** 隔断跨题上下文串扰；② `target_modules` 扩至 `"all-linear"`、`lora_alpha=32`；③ `max_length: 1024 → 2048`、`lr=1e-4`；④ Blackwell / RTX Pro 6000 算子兼容修复（纯 PyTorch `rmsnorm_fn`、`is_fast_path_available=False`、`ptxas-blackwell` 补丁）。 |
| **2. 校验 CoT SFT** | `konbu17` / `kienngx` | `0.72` / `0.732` | ① 放弃纯答案与未过滤 CoT，改用**规则校验通过（`correctness=='true'`）的 2,907 条分层 CoT**（覆盖 6 类谜题，含文本密码词典与位运算布尔先验）；② 上下文扩至 **`4096`**，`lr` 下调至 `1e-5 ~ 5e-5`。 |
| **3. 完整精选 CoT + Hybrid LoRA + QR/SVD 降秩** | `huikang` / `asalhi` / `dgxchen` / `kienngx` `tinker-adapter` | **`0.85–0.86`** / **`0.832–0.848`** | ① ~**7,830** 条按题型分层的 `<think>...</think>\boxed{answer}` 校验 CoT（`enable_thinking=True`），`max_seq_length=8192`、`packing=False`；② **9 模块全覆盖混合 LoRA**：`q/k/v/o_proj` + Mamba `in/out_proj` + per-expert MoE `up/down_proj` + `lm_head`（`r=32, alpha=32, dropout=0`）；③ 融合权重拆包为 12,010 个 per-expert PEFT 张量，并对融合 Mamba `in_proj` 执行 **Thin-QR + SVD 截断至 `rank=32`**（保留 ~72–78% 奇异值能量）。 |
| **4. 金牌前 3 名（复盘）** | `xrwr` (1st) / `vli` (2nd) / `YS-L` (3rd) | **`~0.920`** | 跳出大模型蒸馏 CoT 天花板，改用**确定性 Python 符号求解器合成零幻觉 CoT + 记忆/计算分工 + HEX 位串压缩 + Prompt-Masked SFT**。 |

---

## 3. 六大核心技术机理拆解

### 3.1 为什么必须强制 `packing=False`？
常规指令微调常开 `packing=True` 拼满上下文以提升吞吐，但本赛题每道样本都是彼此独立的隐藏规则谜题。在 **Mamba-2 状态空间层（SSM）** 未实现显式 segment-reset 的情况下，把两道无关谜题拼入同一序列会导致前一道题的 SSM 隐状态残留泄露进下一道题，诱发规则混淆与幻觉。强制 `packing=False` 可保证每条梯度都严格来自单一独立谜题的「示例 → 推演 → `\boxed{answer}`」。

### 3.2 Hybrid Mamba-2 + Transformer MoE 的 LoRA 目标层设计
不同于纯 Transformer 仅挂载 `q/k/v/o_proj`，`Nemotron-3-Nano-30B-A3B` 需要协同调动四类子结构：
- **GQA Attention（`q_proj, k_proj, v_proj, o_proj`）**：负责跨示例的精准符号检索与模式对齐；
- **Mamba-2 SSM（`in_proj, out_proj`）**：负责线性复杂度的长程思维链状态递推；
- **128 专家 MoE MLP（per-expert `up_proj, down_proj`）**：负责 7 类题型（位运算 / 密码 / 算谜 / 进制等）的领域知识特化与路由分工；
- **输出投影（`lm_head`）**：校准 `<think>...</think>` 与 `\boxed{answer}` 边界格式分布。

配合 `r=32, lora_alpha=32`（`scaling = alpha / r = 1.0`）与 `lora_dropout=0`，在 `r≤32` 赛规上限内最大化混合架构表达力。

### 3.3 规则校验 CoT 为何显著优于纯答案或未过滤蒸馏 CoT？
- **纯答案 SFT（0.65–0.67 天花板）**：迫使仅 3B 激活参数的模型“一步心算”多步密码或字母算谜，面对未见规则泛化崩塌。
- **未过滤 LLM 蒸馏 CoT**：大模型的自由采样轨迹常混入“中间推演错误但碰巧蒙对答案”的脏样本（Flawed Reasoning），极易污染低秩小激活容量的 LoRA 权重。
- **规则校验 + 按题型分层采样（0.72 → 0.85+）**：过滤出答案严格正确且中间推演满足约束的 `<think>` 轨迹，并平衡高难类（`bit_manipulation`、`cryptarithm`、`text_cipher`）占比。

### 3.4 长上下文扩增（`1024 → 2048 → 4096 → 8192`）
`cryptarithm` 回溯校验、`gravity` 网格推演和 `bit_manipulation` 完整推理链常超过 2,000–4,000 tokens。若训练期在 `1024/2048` 处截断，最关键的尾部验算与 `\boxed{answer}` 收尾会被直接切掉，导致测试期模型无法按格式收敛（截断即 0 分）。将 `max_seq_length` 扩至 `4096 / 8192` 并配合低学习率与梯度累积才打通完整长链推演。

### 3.5 单卡 30B Hybrid MoE 微调工程避坑（Blackwell / RTX Pro 6000）
`Nemotron-3-Nano-30B-A3B` 含自定义 Mamba-2 CUDA Kernel，在 Blackwell 架构显卡上原生 `fast_path` 与 Triton `ptxas` 易触发算子不兼容或 OOM：
1. 关闭 `is_fast_path_available = False`，将 Mamba RMSNorm 回退至纯 PyTorch `rmsnorm_fn`；
2. 替换或修补 `ptxas-blackwell` 路径修复 Triton 编译；
3. 启用 `BF16` + `gradient_checkpointing` + `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` 控制显存峰值。

### 3.6 融合投影 Thin-QR + SVD Rank-32 降秩压缩（数学与可运行实现）
部分融合训练后端（如 Tinker）会把 MoE 权重保存为融合张量 `experts.w1/w2`（418 个 tensor），并把 Mamba 的 `gate_proj`（`r=32`）与 `x_proj`（`r=32`）分别挂载低秩适配；但 Kaggle 评测要求标准 Hugging Face PEFT 格式（12,010 个 per-expert tensor）且**严格校验每层 `rank ≤ 32`**。

若将两路 `r=32` 的 LoRA 直接拼进融合投影 `in_proj = [gate_proj; x_proj]`，合并后的增量矩阵 $\Delta W$ 秩会变成 `64`（直接触发合规失败）。本仓库在 [`src/qr_svd_rank_compress.py`](./src/qr_svd_rank_compress.py) 中实现了无须实例化完整 $d_{\text{out}} \times d_{\text{in}}$ 稠密矩阵的 **Thin-QR + SVD 精确最优降秩算法**：

1. 将多路低秩因子拼装为 $B \in \mathbb{R}^{d_{\text{out}} \times 2r}$、$A \in \mathbb{R}^{2r \times d_{\text{in}}}$，使得 $\Delta W = B A$；
2. 分别做瘦 QR 分解：$B = Q_B R_B$、$A^T = Q_A R_A$（仅 $O((d_{\text{out}} + d_{\text{in}}) r^2)$ 复杂度）；
3. 仅对极小的 $2r \times 2r$ 核心矩阵 $M = R_B R_A^T$ 做 SVD：$M = U \Sigma V^T$；
4. 按 Eckart–Young–Mirsky 定理截断保留前 $r=32$ 个最大奇异值：
   $$B' = Q_B U_{:,:r} \sqrt{\Sigma_{:r}}, \qquad A' = \sqrt{\Sigma_{:r}} V_{:r,:} Q_A^T$$
5. 在保持 $\text{rank}(B' A') \le 32$ 100% 通过 Kaggle 校验的同时，达到 Frobenius 范数意义下的理论全局最优逼近（实测高分融合适配器可保留 ~72%–78% 奇异值能量）。

---

## 4. 代码文件与本地自检

- **参考 Notebook**：[`notebooks/nemotron-lora-sft-and-verify.ipynb`](./notebooks/nemotron-lora-sft-and-verify.ipynb)（涵盖 Blackwell 兼容补丁、`packing=False` 混合 LoRA 配置、QR+SVD Rank-32 降秩演示与 `submission.zip` 严格合规检查）
- **核心压缩与校验模块**：[`src/qr_svd_rank_compress.py`](./src/qr_svd_rank_compress.py)
- **单元测试**：[`tests/test_qr_svd_rank_compress.py`](./tests/test_qr_svd_rank_compress.py)

```bash
python -m unittest discover -s nvidia-nemotron-reasoning/tests -v
```

---

## 5. 赛后复盘：金牌前 3 名（`~0.920`）如何突破蒸馏 CoT 上限？

> **声明**：以下内容为赛后精读前 3 名 Write-up（1st `xrwr` / Team NullSira、2nd `vli`、3rd `YS-L`）的系统复盘，并非本人赛中实现。

当社区基于大模型蒸馏 CoT 的最好成绩停在 `~0.85–0.86` 时，金牌前 3 名共同揭示了一个比“继续找更大模型蒸馏”高出一维的工程范式：

1. **确定性 Python 符号求解器合成零幻觉 CoT（Deterministic Program-Generated Traces）**：针对 7 类规则题分别编写纯 Python 符号求解器（严格只读题目输入示例，严禁偷看答案反推），批量生成逻辑 100% 严密、格式统一、零算术错误的规范 CoT 轨迹，彻底消除蒸馏 CoT 中的“错过程蒙对答案”噪声。
2. **记忆与计算显式分工（Memorization–Computation Split）**：3B 激活模型既不能纯靠自回归暴力穷举（慢且必错），也不能靠死背题库泛化。金牌方案将**静态不变的结构先验**压缩成签名查表目录（Signature Catalog）交给模型训练期“记忆”，将**动态变量全局检验**留给模型推理期按顺序 DFS 回溯“计算”。
3. **Token 经济性表征工程（HEX Bitstring Compression）**：针对位运算题长二进制中间态易触发长度截断（0 分）的问题，将长比特串在 CoT 中压缩为 **HEX（十六进制）** 或混合紧凑表示，大幅压缩推理长度、消除截断失分。
4. **Prompt-Masked SFT**：对输入题面置 `mask = 0`，仅在推理链与 `\boxed{answer}` 补全段（`mask = 1`）上计算交叉熵损失，防止宝贵的 `rank=32` LoRA 容量浪费在拟合输入题面上。

---

## 6. 透明范围声明与社区致谢（Transparency & Credits）

受限于单卡训练时长预算（单卡 RTX Pro 6000 完整跑完 7,830 条 8192 长上下文 CoT 需近 7 小时/epoch），本人在围绕官方 `0.53` Starter 与 30B Hybrid MoE 开展基线配置调优、算子兼容与适配器验证的过程中，最终线上提交对比验证并采用了社区公开的高分 `r≤32` QR+SVD 转换适配器路线（公开权重源：`kienngx/nemotron-nano-30b-trained` 的 `triton/tinker-adapter/1`），获得 Rank 256 / 4,185（Top 6.1% 铜牌）。

诚挚致谢本赛题生态中的开源贡献者与金牌 Write-up 作者：`ryanholbrook`、`dennisfong`、`konbu17`、`kienngx`、`huikang`、`asalhi`、`dgxchen`、`xrwr`（Team NullSira）、`vli`、`YS-L`。
