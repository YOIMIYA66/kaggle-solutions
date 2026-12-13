# Kaggle Solutions & Post-Mortems

> **2 Competitions · 2 Bronze Medals · Top 6.2% in Both**  
> Engineering writeups, reproducible CPU experiments, standalone algorithms, and Gold-solution post-mortems by **Lyu Bingrong** ([Portfolio](https://yoimiya66.github.io/) · [Kaggle `@lvbingrong`](https://www.kaggle.com/lvbingrong) · [English Summary](#english-summary)).

同一批候选译文，只改一行零分回退分支，为什么选出的计量单位就从 `five shekels` 变成了 `five minas`？把两路 `rank=32` 融合投影压进 `rank=32` 约束，保留 `95.59%` 能量平方和时为何仍有 `21%` 相对 Frobenius 误差？本仓库记录两场 Kaggle 竞赛中的工程取舍，并把核心算法与边界问题抽离为**纯 CPU 可直接复跑的实验与测试**。

## 竞赛成绩与核心产出

| 竞赛 · Competition | 最终排名 · Standing | 本人核心工作 · My Contribution | 先看这里 · Start Here |
| :--- | :---: | :--- | :--- |
| **[Deep Past · 古亚述语翻译](deep-past-akkadian/README.md)** (`2026.03`) | 🥉 **141 / 2,674**<br>Top 5.3% | 双 `ByT5-Base` 解码、T4 9h 预算治理、MBR 效用分析与 7 组古亚述语规则修复 | [完整复盘](deep-past-akkadian/README.md) · [MBR 选句对照](deep-past-akkadian/examples/replay.py) |
| **[NVIDIA Nemotron · 规则推理](nvidia-nemotron-reasoning/README.md)** (`2026.06`) | 🥉 **256 / 4,185**<br>Top 6.1% | 单卡 Hybrid MoE 微调排障、Thin-QR + SVD 降秩、真实 6,005 对 30B 适配器谱分析与 `safetensors` 预检 | [完整复盘](nvidia-nemotron-reasoning/README.md) · [真实权重谱分析](nvidia-nemotron-reasoning/examples/analyze_real_adapter.py) |

---

## 先跑两个纯 CPU 实验

在仓库根目录使用 Python 3.11–3.13（建议新建虚拟环境）。以下实验全部基于随仓库附带的确定性合成样例，**无需 Kaggle 账号、模型权重或 GPU**：

```bash
python -m pip install -r requirements.txt
python deep-past-akkadian/examples/replay.py
python nvidia-nemotron-reasoning/examples/rank_sweep.py
python verify.py
```

- **Deep Past（MBR 选句敏感性）**：查看第一组 `units` 输出中的 `winners`——仅改变 BLEU 或 chrF++ 为零时的回退分支，选句就会从 `five shekels`（`strict`）翻转为 `five minas`（`v6.3`）。这说明短句场景下零分分支足以改变量词单位（不含真实参考译文，不代表线上优劣）。
- **Nemotron（低秩压缩与真实 30B 权重谱）**：合成融合矩阵上 Rank `8 → 16 → 32` 相对 Frobenius 误差由 `0.6737` 降至 `0.2100` 且与稠密 SVD 全局最优解逐项校验；对真实 `3.31 GiB` 公开 30B Hybrid MoE 适配器（6,005 对 `r=32` LoRA）的全层 CPU 谱扫描进一步发现，**仅占 1.9% 的骨干层（GQA / Mamba-2 / Shared Expert，均有效秩 `21.2–22.1`）远比占 98.1% 的路由 MoE 专家（`13.3–15.7`）与 `lm_head`（`3.7`）对降秩更敏感**（详见 [Nemotron 复盘](nvidia-nemotron-reasoning/README.md#22-真实-30b-hybrid-moe-公开适配器全层奇异值谱实测6005-对张量)）。

---

## 赛时提交与赛后工程化

本仓库区分**赛时提交成绩、上游社区权重来源、赛后重构的可复现实验，以及对照金牌方案的复盘分析**：

| 赛题 | 上游权重与赛时提交 | 赛后补充的可运行内容 |
| :--- | :--- | :--- |
| **Deep Past** | 复用 `assiaben`、`mattiaangeli` 公开 ByT5-Base 检查点；排名归属 [v6.3 赛时存档](deep-past-akkadian/notebooks/dual-byt5-geometric-mbr-v6.3.ipynb) | 修复 `10.5`/`0.5000`/`11/12`/`Month X` 等边界 Bug，新增 `strict` vs `v6.3` 回放脚本与带候选缓存的 [v6.4 Notebook](deep-past-akkadian/notebooks/dual-byt5-replay-v6.4.ipynb)（未重新提交榜单） |
| **NVIDIA Nemotron** | 在单卡预算下完成基线配置、算子排障与适配器验证后，线上最终提交采用 [kienngx 公开适配器](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/models)（`triton/tinker-adapter/1`） | 新增 Rank 8/16/32 合成基准、真实 30B 公开适配器全层（6,005 对）CPU 奇异值谱分析、[真实 `safetensors` PEFT 预检器](nvidia-nemotron-reasoning/src/qr_svd_rank_compress.py) 与可直接运行的 [CPU 参考 Notebook](nvidia-nemotron-reasoning/notebooks/nemotron-lora-sft-and-verify.ipynb) |

仓库不分发比赛数据或第三方权重；完整 GPU 推理与 30B 模型训练需相应的 Kaggle 输入数据与算力环境，已暂缓的重算力方向记录在 [后续实验规划](docs/FUTURE_EXPERIMENTS.md)。

---

## 两场比赛的可迁移经验

1. **指标对齐不能停留在公式标题**：Deep Past 的句级 MBR 零分回退会改变计量单位，Nemotron 的 `rank ≤ 32` 截断优化的是 Frobenius 误差而非直接等价于任务准确率——任何代理目标都需要独立验证。
2. **数据质量与表征效率决定上限**：两场金牌方案都印证了同一规律——在低资源翻译与小激活参数推理中，语料对齐清洗（Deep Past）和符号求解器 + 紧凑表征（Nemotron）的收益远大于单纯堆叠推理技巧。
3. **规则与校验必须成对测试反例**：没有保留边界测试的后处理正则会误伤 `10.5 shekels` 和 `Month X`；只检查文件名而不解析 `safetensors` 头的预检会被 `b"mock-weights"` 轻松绕过。

---

<details>
<summary>仓库结构与开发自检 · Repository Layout & Dev Workflow</summary>

```text
kaggle-solutions/
├── .github/workflows/tests.yml                    # Python 3.11–3.13 CI（先测纯 Python 回退，再测全套依赖与同步）
├── assets/
│   ├── figures.py                                 # 从确定性 CPU 示例与真实权重汇总重新生成 SVG 图表
│   ├── mbr.svg                                    # Deep Past: strict vs v6.3 零分回退对照图
│   ├── compression.svg                            # Nemotron: Rank 8/16/32 合成压缩误差对照图
│   └── real_adapter_spectrum.svg                  # Nemotron: 真实 30B 公开适配器 6,005 对分层有效秩图
├── docs/
│   └── FUTURE_EXPERIMENTS.md                      # 后续实验规划与暂缓的 GPU 方向（实验协议与算力门槛）
├── deep-past-akkadian/
│   ├── README.md                                  # 完整技术复盘、实验排障、边界修复与金牌对比
│   ├── examples/
│   │   ├── pools.jsonl                            # 3 组合成候选池样例
│   │   └── replay.py                              # 离线 MBR 策略 / beam 裁剪 / 后处理回放 CLI
│   ├── notebooks/
│   │   ├── dual-byt5-geometric-mbr-v6.3.ipynb     # 赛时 T4 离线提交版 v6.3 存档（保留原始代码单元）
│   │   ├── dual-byt5-replay-v6.4.ipynb            # 赛后修订版 v6.4（CPU 演示 + 可选 Kaggle 离线推理与候选缓存）
│   │   └── sync.py                                # 将 src/akkadian_mbr.py 与 src/inference.py 同步进 v6.4 Notebook
│   ├── src/
│   │   ├── akkadian_mbr.py                        # 预处理、FIX-1~7 后处理（含边界修复）与双模式 MBR 选择器
│   │   └── inference.py                           # 按 UTF-8 字节排序的离线双模型解码与可选候选缓存流水线
│   └── tests/                                     # 单元测试（核心规则、数字/月份回归、回放与生成切片）
├── nvidia-nemotron-reasoning/
│   ├── README.md                                  # 规则剖析、Thin-QR+SVD 数学推导、真实权重谱分析与金牌复盘
│   ├── examples/
│   │   ├── rank_sweep.py                          # Rank 8/16/32 合成融合投影压缩基准与稠密 SVD 校验
│   │   ├── analyze_real_adapter.py                # 纯 NumPy 流式读取真实 LoRA safetensors 并做全层 SVD 谱分析
│   │   └── real_adapter_summary.json              # 真实 kienngx 30B 适配器（6,005 对）全层谱分析汇总数据
│   ├── notebooks/
│   │   └── nemotron-lora-sft-and-verify.ipynb     # CPU 可运行参考 Notebook（配置、压缩基准、真实 safetensors 打包预检）
│   ├── src/
│   │   └── qr_svd_rank_compress.py                # Thin-QR + SVD Rank-r 压缩、safetensors PEFT 预检与原子打包 CLI
│   └── tests/                                     # 单元测试（Eckart-Young 最优性、safetensors 预检与真实权重谱分析）
├── requirements.txt                               # CPU 实验与测试依赖（固定 sacrebleu==2.6.0）
├── ruff.toml                                      # Ruff 代码规范配置
└── verify.py                                      # 一键运行双赛题单元测试与 Notebook 同步校验
```

常用维护命令：
- 修改 `deep-past-akkadian/src/` 后运行 `python deep-past-akkadian/notebooks/sync.py` 同步 `v6.4.ipynb`，再执行 `python verify.py`。
- 运行 `python assets/figures.py` 从确定性 CPU 示例与汇总 JSON 重新生成三张 SVG 图。
- 运行 `ruff check .` 检查源码规范。

</details>

---

## English Summary

This repository documents two Kaggle Bronze-medal solutions (**Deep Past Challenge**, Rank `141 / 2,674`, Top `5.3%`; **NVIDIA Nemotron Model Reasoning Challenge**, Rank `256 / 4,185`, Top `6.1%`) with standalone, CPU-reproducible experiments, unit tests, and post-competition audits. Both competition submissions relied on public community checkpoints/adapters (explicitly credited in each write-up). Post-competition work isolates verifiable engineering problems—including how a sentence-level MBR zero-score fallback flips translated trade units, regex boundary regressions in domain post-processing, exact Eckart–Young–Mirsky Thin-QR + SVD LoRA rank compression verified against dense SVD, streaming `safetensors` PEFT archive preflight validation, and a full-layer CPU spectral audit across all 6,005 LoRA pairs of the real 3.31 GiB 30B Hybrid MoE adapter. Deferred GPU-heavy directions are documented in [`docs/FUTURE_EXPERIMENTS.md`](docs/FUTURE_EXPERIMENTS.md).

---

[MIT License](LICENSE)（仅覆盖本仓库原创代码与文档，不覆盖第三方模型权重与比赛数据） · [Portfolio](https://yoimiya66.github.io/) · [Kaggle `@lvbingrong`](https://www.kaggle.com/lvbingrong) · [GitHub `@YOIMIYA66`](https://github.com/YOIMIYA66)
