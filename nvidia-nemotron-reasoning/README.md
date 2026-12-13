[← Kaggle Solutions](../README.md) · LLM Reasoning · `2026.06`

# NVIDIA Nemotron Model Reasoning Challenge — 压缩、预检与架构复盘

> **Standing**: 🥉 **Rank 256 / 4,185 (Top 6.1% · Kaggle Bronze)**  
> **Competition**: [NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)  
> **Backbone**: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`（Hybrid Mamba-2 SSM + GQA Transformer + 128-Expert MoE，30B 总参 / ~3B 激活）  
> **Quick Links**: [压缩与预检源码](src/qr_svd_rank_compress.py) · [合成压缩基准](examples/rank_sweep.py) · [真实 30B 适配器谱分析](examples/analyze_real_adapter.py) · [CPU 参考 Notebook](notebooks/nemotron-lora-sft-and-verify.ipynb) · [后续实验规划](../docs/FUTURE_EXPERIMENTS.md)

> **权重来源与范围**：受限于单卡训练时长预算（在单卡 RTX Pro 6000 上跑完 ~7,830 条 8192 长上下文 CoT 需近 7 小时/epoch），本人在围绕官方 `0.53` Starter 开展微调配置试验、Blackwell 算子排障与适配器校验后，**最终线上提交对比验证并采用了社区公开的高分 `r≤32` 适配器**（[`kienngx/nemotron-nano-30b-trained/triton/tinker-adapter/1`](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/models) · [作者公开训练 Notebook](https://www.kaggle.com/code/kienngx/nvidia-nemotron-training-copy-run-instantly)）。本仓库聚焦于**可独立验证的 Thin-QR + SVD 低秩压缩算法、真实 `safetensors` 提交包预检工程、Hybrid MoE 关键技术机理与金牌符号求解器复盘**。

---

## 1. 赛题规则、7 类任务与 Hybrid MoE 架构约束

NVIDIA Research 发起本赛题旨在检验小激活参数开源大模型在**结构化多步归纳规则推理**上的泛化能力。与常规开放问答相比，赛题有四条硬性评测与架构约束：

1. **7 类隐藏规则归纳任务（官方训练集 9,500 题）**：每道题提供若干组「输入 → 输出」示例，要求模型归纳隐藏规则并推演最后一个查询输入：
   - `bit_manipulation`（多步位运算变换）
   - `equation_numeric`（数值算式归纳）
   - `cryptarithm`（字母算谜 / CSP 约束满足）
   - `text_cipher`（字符移位/替换/重排密码）
   - `numeral_system`（自定义进制/记数系统转换）
   - `unit_conversion`（多步链式单位换算）
   - `gravity`（自由落体物理参数推演：从给定时间与下落距离示例估计重力参数 $g$，再按 $d = \frac{1}{2}gt^2$ 推算目标距离，参见 [官方公开讨论示例](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/688461)）
2. **固定推理端与严格 `rank ≤ 32` 约束**：严禁提交自定义推理脚本。Kaggle 后台统一通过 **vLLM（`temperature=0.0`，模型上下文上限 `max_model_len=8192`，单题生成上限 `max_tokens=7680`）** 加载 `Nemotron-3-Nano-30B-A3B-BF16` 与选手提交的 Hugging Face PEFT LoRA（`submission.zip`，硬性限制 `rank ≤ 32`）。
3. **答案提取与评分口径**：评测脚本优先从 `\boxed{...}` 中抽取最终答案并带有回退解析规则；**字符串答案按精确匹配判定，数值答案允许 `1%`（`1e-2`）相对误差**。
4. **Hybrid Mamba-2 + Transformer MoE 架构特殊性**：主干交替堆叠线性复杂度的 **Mamba-2 SSM** 层、少量 GQA Attention 层与 128 专家 MoE MLP 层（单 token 仅激活 ~3B 参数），在序列打包、显存、Blackwell CUDA/Triton 算子兼容和融合投影拆包上都有独特挑战。

---

## 2. 可复现核心工程一：融合投影 Thin-QR + SVD Rank-32 降秩压缩

部分融合训练后端（如 Tinker）会把 Mamba-2 的 `gate_proj`（`r=32`）与 `x_proj`（`r=32`）分别挂载低秩适配器；转换为标准 Hugging Face PEFT 时，两路需合并进融合投影 `in_proj = [gate_proj; x_proj]`。垂直拼接后的因子内部宽度变为 `64`（乘积矩阵的数值秩 $\le 64$），直接导出会超出 Kaggle 的 `rank ≤ 32` 红线。

[`src/qr_svd_rank_compress.py`](src/qr_svd_rank_compress.py) 实现了**无需实例化完整 $d_{\text{out}} \times d_{\text{in}}$ 稠密矩阵**的精确最优降秩算法；[`examples/rank_sweep.py`](examples/rank_sweep.py) 在固定随机种子 `2026`、两路 `(256, 32) @ (32, 128)` 几何衰减合成矩阵（等效 `512 × 128`、输入因子宽度 `64`）上逐档对比 Rank `8 / 16 / 32`，并全部通过稠密 SVD 的 Eckart–Young–Mirsky 最优解校验：

![Rank 8、16、32 合成矩阵压缩对照：平方和保留率与相对 Frobenius 误差。](../assets/compression.svg)

| 目标秩 `target_rank` | 奇异值和保留率 (`L1`) | 奇异值平方和保留率 (`L2`) | 相对 Frobenius 误差 | 输出双因子 FP32 大小 | 说明 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `8` | `33.84%` | `54.61%` | `0.673687` | `20 KiB` | 高压缩比但主子空间损失显著 |
| `16` | `56.34%` | `78.71%` | `0.461361` | `40 KiB` | 误差下降约 31% |
| `32` | **`82.58%`** | **`95.59%`** | **`0.209950`** | **`80 KiB`** | 契合 Kaggle `rank ≤ 32` 上限 |

> **口径澄清（容易混淆的两组数字）**：
> 1. **为什么保留 `95.59%` 能量仍有约 `21%` 相对误差？** `95.59%` 是奇异值**平方和**占比（`L2`），而 Frobenius 相对误差需要对丢弃平方和开根号：$\sqrt{1 - 0.9559} \approx 0.2100$；若按奇异值**一次和**（`L1`）统计，同一组实验在 Rank 32 下为 `82.58%`。报告压缩指标时绝不能混用 `L1` 与 `L2`。
> 2. **合成矩阵结果 ≠ 真实榜单准确率**：上表量化的是给定合成矩阵的矩阵重构误差，证明算法达到了 Frobenius 范数下的理论最优，**不能直接推算真实适配器在推理榜单上的准确率**。真实模型权重压缩后仍需结合实际层名与缩放系数（`lora_alpha / r`）在基座上实测推理。

<details>
<summary>展开 Thin-QR + SVD 数学推导与复杂度分析</summary>

对垂直分块拼接 `in_proj = [gate_proj; x_proj]`，将两路 $B$ 填零拼到分块对角线、$A$ 按行堆叠，得到 $\Delta W = B A$（同形状增量相加时则横向拼 $B$、纵向拼 $A$；若两支路有不同 LoRA scaling，调用前需先把各自 scaling 吸收到因子内，导出时注意避免重复缩放）：

1. **瘦 QR 分解（Thin QR）**：$B = Q_B R_B$、$A^\top = Q_A R_A$，避免构造稠密 $d_{\text{out}} \times d_{\text{in}}$ 矩阵；
2. **极小核心 SVD**：仅对 $R \times R$ 核心矩阵 $M = R_B R_A^\top$ 做 SVD：$M = U \Sigma V^\top$；
3. **截断与均衡分配**：保留前 $k$ 个最大奇异值并将 $\sqrt{\Sigma_k}$ 均分至两侧因子：
   $$B' = Q_B U_{:,:k}\sqrt{\Sigma_k}, \qquad A' = \sqrt{\Sigma_k} V_{:k,:}^\top Q_A^\top$$
4. **最优性与复杂度**：因 $Q_B$、$Q_A$ 列正交保持 Frobenius 范数，由 Eckart–Young–Mirsky 定理，精确算术下达到全局最小相对误差 $\sqrt{\sum_{i>k}\sigma_i^2 / \sum_i\sigma_i^2}$；主计算量仅 $O((d_{\text{out}} + d_{\text{in}}) R^2 + R^3)$。实现中以 FP64 分解后输出 FP32 因子，并校验零矩阵、非有限值、复数及 FP32 溢出。

</details>

### 2.2 真实 30B Hybrid MoE 公开适配器全层奇异值谱实测（6,005 对张量）

为验证上述低秩分解在真实 30B Hybrid MoE 权重上的表现，我们使用 [`examples/analyze_real_adapter.py`](examples/analyze_real_adapter.py)（基于 `mmap` 流式解码与同一套 `compress_lora_sum_qr_svd` 引擎）在纯 CPU 上扫描了完整公开适配器 `kienngx/nemotron-nano-30b-trained/triton/tinker-adapter/1`（`3.31 GiB`、`12,010` 个 FP32 张量、`6,005` 对 `rank=32` LoRA，SHA-256 前缀 `e831c5263951c012`，全量分析耗时 `93.63s`，`validate_adapter_dir` 零错误通过），并将紧凑汇总结果保存在 [`examples/real_adapter_summary.json`](examples/real_adapter_summary.json)：

![Real 30B Hybrid MoE LoRA: Effective Rank by Module Group](../assets/real_adapter_spectrum.svg)

| 架构组 | 模块 | LoRA 对数 | 平均有效秩 (`eff_r`) | `k90` | `k95` | `r=8` L2 保留 | `r=8` 相对误差 | `r=16` L2 保留 | `r=16` 相对误差 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GQA Attention** | `k_proj` | `6` | **`26.37`** | `17.0` | `22.2` | `73.82%` | `0.5093` | `89.19%` | `0.3272` |
| **GQA Attention** | `v_proj` | `6` | `22.10` | `10.8` | `16.5` | `86.03%` | `0.3649` | `94.65%` | `0.2244` |
| **Mamba-2 SSM** | `in_proj` | `23` | `21.97` | `10.0` | `17.4` | `88.21%` | `0.3403` | `94.25%` | `0.2378` |
| **MoE Shared Expert** | `shared.down_proj` | `23` | `21.79` | `10.4` | `16.6` | `87.32%` | `0.3489` | `94.39%` | `0.2307` |
| **Mamba-2 SSM** | `out_proj` | `23` | `21.05` | `9.1` | `15.6` | `89.18%` | `0.3240` | `95.16%` | `0.2156` |
| **MoE Shared Expert** | `shared.up_proj` | `23` | `20.60` | `8.4` | `15.8` | `89.64%` | `0.3164` | `94.88%` | `0.2223` |
| **GQA Attention** | `q_proj` | `6` | `20.18` | `8.5` | `13.7` | `89.13%` | `0.3147` | `95.46%` | `0.2032` |
| **GQA Attention** | `o_proj` | `6` | `19.89` | `7.0` | `12.7` | `91.70%` | `0.2862` | `96.59%` | `0.1833` |
| **MoE Routed Experts** | `down_proj` | `2,944` | `15.73` | `4.7` | `7.7` | `94.98%` | `0.2052` | `98.18%` | `0.1236` |
| **MoE Routed Experts** | `up_proj` | `2,944` | `13.25` | `1.3` | `3.6` | `97.24%` | `0.1639` | `98.80%` | `0.1077` |
| **LM Head** | `lm_head` | `1` | **`3.70`** | `1.0` | `1.0` | `99.92%` | `0.0280` | `99.98%` | `0.0157` |
| **全模型汇总** | **OVERALL** | **`6,005`** | **`14.62`** | **`3.1`** | **`5.9`** | **`95.95%`** | **`0.1875`** | **`98.41%`** | **`0.1178`** |

三项基于真实权重的工程发现：
1. **核心骨干与路由专家出现明显秩分化**：仅占总数 `1.9%`（`116 / 6,005`）的全 token 共享骨干层——**GQA Attention**（均有效秩 `22.13`，`k_proj` 高达 `26.37`）、**Mamba-2 SSM**（`21.51`）与 **MoE Shared Expert**（`21.19`）——能量分散在较宽子空间（`k95 = 15.6–22.2`），若压缩至 `r=8` 会产生 `0.29–0.51` 的相对 Frobenius 误差；而占总数 **`98.1%`（`5,888` 对）的 128 路路由 MoE 专家**能量高度集中（`up_proj` 平均 `k95 = 3.6`、`down_proj` 为 `7.7`），其中 **`layers.20.mixer.experts.40.up_proj`** 在整个微调后仍保持精确全零（直接验证了实现中零矩阵分支的必要性）。
2. **`lm_head` 呈极端低秩更新**：输出头有效秩仅 `3.70`，第 1 个奇异方向即占超过 `95%` 的 L2 能量（`k95 = 1.0`，`r=8` 相对误差仅 `0.0280`），说明推理适配器在输出头主要承担格式/边界词元偏置而非高维词表重排。
3. **非均匀 `rank_pattern` 启示与实测边界**：在压缩或受限秩微调中，**保住 GQA、Mamba-2 与 Shared Expert 的高秩并收紧路由专家与 `lm_head`**，比全层统一降秩更符合真实奇异值分布。需注意本实验测量的是**已导出为 `r=32` 的公开适配器**上的 `32 → 16 / 8` 重构误差，不等价于未合并前 `64 → 32` 融合压缩或 vLLM 端到端准确率掉点（相关 GPU 评测已记入 [后续实验规划](../docs/FUTURE_EXPERIMENTS.md)）。

---

## 3. 可复现核心工程二：从模拟字节升级到真实 `safetensors` PEFT 预检

初版提交校验器只检查 ZIP 文件名与 `adapter_config.json` 字段，连塞入 `b"mock-weights"` 都能通过测试。赛后我们将其重构为**流式 `safetensors` 头部预检 + 原子打包工具**（[`src/qr_svd_rank_compress.py`](src/qr_svd_rank_compress.py)），并将 `b"mock-weights"` 转为明确的失败回归用例：

```bash
# 直接在 CPU 上对任意 Kaggle submission.zip 或解包后的适配器目录做结构与张量秩预检（支持 --max-rank）
python nvidia-nemotron-reasoning/src/qr_svd_rank_compress.py submission.zip
python nvidia-nemotron-reasoning/src/qr_svd_rank_compress.py path/to/adapter_dir
```

| 预检层级 | 会被拦截的典型错误 |
| :--- | :--- |
| **ZIP 根目录结构** | 缺少、重复或嵌套在子目录下的 `adapter_config.json` / `adapter_model.safetensors` |
| **PEFT 配置字段** | `peft_type != "LORA"`、`r` 或 `rank_pattern` 越界/布尔值/非整数、无效正则、`target_modules` 为空 |
| **`safetensors` 真实解析** | 损坏文件、模拟字节（`b"mock-weights"`）、不含任何线性 LoRA A/B 张量 |
| **同层张量配对与秩一致** | 缺 A 或 B、非二维或零维度、`A.shape[0] != B.shape[1]`、超 `max_rank`、与配置 `r`/`rank_pattern` 不符、层名不匹配 `target_modules`（兼容带或不带 `base_model.model.` 前缀） |

- **内存友好**：将权重流式解压至临时目录后，仅用 `safetensors.safe_open(...).get_slice(name).get_shape()` 读取头部元数据，无需将数百 MB 的 LoRA 权重全部加载进内存。
- **原子打包**：`pack_and_verify_adapter()` 仅打包两份必需文件，先在临时文件验证通过后再 `os.replace` 覆盖目标 ZIP，失败时保留旧文件完好。
- **校验范围**：该预检器面向标准二维线性 PEFT LoRA（`.safetensors`），**不加载 30B 基座模型、不校验非秩维度与基座层尺寸是否匹配，也不替代实际 PEFT/vLLM 加载与推理测试**。

---

## 4. 赛时工程抉择、避坑记录与社区路线对照

> **说明**：下方的社区路线对照整理了比赛期间不同公开作者（`ryanholbrook`、`dennisfong`、`konbu17`、`kienngx`、`huikang`、`asalhi`、`dgxchen` 等）在各自数据集与训练预算下的代表性公开做法，旨在沉淀技术增量而非构成单一实验的受控学习曲线。

```mermaid
flowchart LR
    S0["Official Starter<br/>Untrained 4-module LoRA shell<br/>Validate ZIP + vLLM pipeline"] --> S1["Early SFT Baselines<br/>packing=False · all-linear<br/>Blackwell kernel debugging"]
    S1 --> S2["Rule-Verified CoT SFT<br/>Stratified verified traces<br/>Longer context (4096 / 8192)"]
    S2 --> S3["Full Hybrid LoRA + Compression<br/>9-module GQA/Mamba/MoE/lm_head<br/>Fused unpack + QR/SVD rank-32"]
    S3 -.->|"Post-Mortem · Gold Top 3 (~0.920)"| S4["Gold Paradigm<br/>Deterministic Symbolic Solvers<br/>Mem-Comp Split · HEX · Prompt Mask"]
```

### 四项核心 Hybrid Mamba-2 + MoE 工程机理

1. **为何默认坚持 `packing=False`？**  
   常规 Transformer 微调常开启 `packing=True` 拼满序列提升吞吐，但本赛题每道样本都是彼此独立的隐藏规则谜题。在 **Mamba-2 SSM** 未确认支持跨样本边界显式状态重置（segment-reset）之前，把两道无关谜题拼入同一序列可能导致前题隐状态泄露进后题。若未来训练栈同时隔离注意力并重置 SSM 状态，再对照比较吞吐与准确率。
2. **9 模块混合 LoRA 目标层分工**  
   参考配置（见 [Notebook](notebooks/nemotron-lora-sft-and-verify.ipynb)）将 `r=32, lora_alpha=32, dropout=0` 覆盖到四类子结构：**GQA Attention**（`q/k/v/o_proj` 负责跨示例模式对齐）、**Mamba-2 SSM**（`in/out_proj` 负责线性复杂度长程推演）、**128 专家 MoE MLP**（per-expert `up/down_proj` 负责 7 类题型特化路由）与 **`lm_head`**（校准 `<think>` 与 `\boxed{answer}` 边界分布）。实际落地需按训练框架暴露的模块名与融合布局逐一核对。
3. **过程监督与 8192 / 7680 Token 预算**  
   纯答案 SFT 迫使 ~3B 激活参数模型“一步心算”多步密码与算谜；未过滤 LLM 蒸馏 CoT 又容易混入“中间推演错误但蒙对答案”的脏轨迹。按题型分层筛选校验过的推理链，并匹配评测端 `max_model_len=8192` / `max_tokens=7680` 的长上下文预算，可减少 `cryptarithm` 回溯与 `bit_manipulation` 在收尾 `\boxed{answer}` 前被截断，降低最终答案缺失或回退提取失误的失分风险。
4. **Blackwell / RTX Pro 6000 算子避坑与自我修正**  
   单卡微调 30B Hybrid MoE 时遭遇了 Mamba-2 `fast_path` 与 Triton `ptxas-blackwell` 兼容问题。初始提交历史（[`ea61036`](https://github.com/YOIMIYA66/kaggle-solutions/blob/ea610368f56cb91faa9a11dd6802c4fae85de176/nvidia-nemotron-reasoning/notebooks/nemotron-lora-sft-and-verify.ipynb)）中的纯 PyTorch `rmsnorm_fn` 回退代码虽然接收了 `group_size` 参数，但计算时未按组划分，因此**不能当作与原生分组 RMSNorm 数值等价的通用替代**。新版参考 Notebook 已移除自动全局算子 monkey-patch，任何算子回退都必须先在同输入上核对分组、门控顺序与最大数值误差。

### What Didn't Work & What I Got Wrong

- **高估了单卡从头追赶全量长链训练的时间预算**：单卡跑 7,830 条 8192 上下文 CoT 的吞吐瓶颈使我最终理性转向适配器校验与社区高分路线对比，避免在赛末交付半成品权重。
- **初版复盘出现三处事实偏差**：此前曾把 `gravity` 误记为“二维字符矩阵重力演化”、把评分简化为纯 Exact Match（漏掉数值 1% 相对容差）、未区分模型上下文 `8192` 与生成上限 `7680`。这提醒我在撰写复盘时必须逐条回核官方赛规与公开样例。
- **初版验证代码“只验皮毛”**：`b"mock-weights"` 能通过测试暴露了单测覆盖面不足；现在已改为真 `safetensors` 头部与同层配对检查。

---

## 5. 本地复现与自检

在仓库根目录安装 CPU 依赖后，数秒内可运行合成压缩基准、18 项单元测试以及可执行的 CPU Notebook；若本地已下载公开 PEFT 适配器，可直接对其运行全层流式奇异值谱分析（纯 NumPy，兼容 `BF16 / F16 / F32`）：

```bash
python -m pip install -r requirements.txt
python nvidia-nemotron-reasoning/examples/rank_sweep.py
python -m unittest discover -s nvidia-nemotron-reasoning/tests -v

# 可选：对本地真实 PEFT 适配器目录或 adapter_model.safetensors 运行全层谱分析
python nvidia-nemotron-reasoning/examples/analyze_real_adapter.py path/to/adapter_dir
```

需要 80 GB GPU 推理的 7 类题型分层错误诊断与未合并 `64 → 32` 端到端掉点评测当前暂缓，详见 [后续实验规划](../docs/FUTURE_EXPERIMENTS.md)。

---

## 6. 赛后金牌复盘（Top 3, `~0.920`）与「如果再给我 48 小时」

> **声明**：以下为赛后研读前三名 Write-up 与 NVIDIA 官方赛后总结的复盘，并非本人赛中实现。

当基于大模型蒸馏 CoT 的社区高分路线停在 `0.85–0.86` 附近时，金牌前 3 名（1st [`xrwr` / Team NullSira](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/1st-place-solution)、2nd [`vli`](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/2nd-place-solution)、3rd [`YS-L`](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/writeups/3rd-place-solution)）共同揭示了突破蒸馏天花板的系统工程范式：

1. **确定性 Python 符号求解器合成规范轨迹**：针对 7 类题型编写仅读题面输入示例的纯 Python 符号求解器（严禁偷看答案反推），批量生成算术严密、格式统一的推理轨迹，大幅降低自由采样蒸馏 CoT 的“错过程蒙对答案”噪声。*工程注意点*：求解器本身也可能在多解示例中选错规则，训练前须对所有给定示例做回放校验并单列歧义题。
2. **记忆与计算显式分工（Memorization–Computation Split）**：3B 激活模型既不能靠自回归盲目穷举，也不能靠死记硬背泛化。金牌方案将**静态结构先验**压缩成签名目录在训练期记忆，把**动态变量约束检验**留给推理期按顺序 DFS 回溯执行（如 3rd 的分阶段训练与 2nd 将题面合成与轨迹生成解耦以便排错）。
3. **Token 经济性表征工程（HEX Bitstring Compression）**：位运算长二进制中间态容易撞上 `7,680` 生成上限；改用十六进制或紧凑混合表示可在不损失推导严密性的前提下大幅压缩推理长度，降低输出截断导致的答案缺失与回退提取失误风险。
4. **Prompt-Masked SFT**：仅在推理链与 `\boxed{answer}` 补全段计算交叉熵损失，不把稀缺的 `rank=32` LoRA 容量浪费在拟合输入题面上。

### If I Had Another 48 Hours

如果重新参赛，我会把最后 48 小时聚焦在**分题型可观测诊断与单点可控验证**：
1. **建立 7 题型分层评测面板**：在本地验证切分上分别统计 7 类任务的 **答案提取率、7,680 截断率、过程可重放率与最终准确率**，分清失分究竟来自格式抽取、长度截断还是规则归纳错误。
2. **只挑最集中的一类瓶颈做小规模单因子对照**：例如围绕 `bit_manipulation` 对比普通二进制 vs HEX 紧凑表征的 token 消耗、首个错误步和最终得分。
3. **跨题型防退化回归**：保留一份不参与调参的混合验证切分，确认对某一题型的改进和 Rank-32 压缩没有以牺牲其他 6 类题型为代价。

---

### 延伸阅读与社区致谢

- [NVIDIA 官方赛后总结：Lessons From the Leaderboard](https://developer.nvidia.com/blog/lessons-from-the-leaderboard-what-5000-kagglers-taught-us-about-improving-ai-reasoning/)
- [Tong Hui Kang 进展奖开源代码](https://github.com/tonghuikang/nemotron)
- 诚挚致谢本赛题生态中的开源作者与金牌 Write-up 分享者：`ryanholbrook`、`dennisfong`、`konbu17`、`kienngx`、`huikang`、`asalhi`、`dgxchen`、`xrwr`（Team NullSira）、`vli`、`YS-L`。
