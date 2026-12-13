[← Kaggle Solutions](../README.md)

# 后续实验规划与暂缓方向 · Future Experiments & Deferred Directions

本仓库定位为**轻算力、可复现的赛后复盘与工程验证作品集**。凡是无需 GPU 即可在本地 CPU 完成的算法验证、边界回归与真实公开权重谱分析均已落地并纳入 CI；以下方向需要额外 GPU 推理预算或未公开中间检查点，经评估后暂缓执行，在此固化实验假设、算力门槛、复跑入口与验收口径，便于后续按需启动。

---

## 状态总览

| 方向 | 赛题 | 状态 | 算力门槛 | 复跑入口 |
| :--- | :--- | :---: | :--- | :--- |
| **真实 30B LoRA 权重分层谱与压缩分析** | NVIDIA Nemotron | ✅ **已完成** | 纯 CPU（0 GPU） | [`analyze_real_adapter.py`](../nvidia-nemotron-reasoning/examples/analyze_real_adapter.py) |
| **7 类题型分层错误诊断与截断分析** | NVIDIA Nemotron | ⏸ **暂缓** | 1× 80 GB GPU（约 1–3h，因未留存赛时推理日志） | 见下方实验协议 |
| **文档分组验证集候选缓存与单因子回放** | Deep Past | ⏸ **暂缓** | 1× T4/L4 GPU（约 1–2h） | [`dual-byt5-replay-v6.4.ipynb`](../deep-past-akkadian/notebooks/dual-byt5-replay-v6.4.ipynb) · [`replay.py`](../deep-past-akkadian/examples/replay.py) |
| **未合并前 `64 → 32` 真实融合 `in_proj` 压缩与掉点实测** | NVIDIA Nemotron | ⏸ **暂缓** | 未合并双路检查点 + 1× 80 GB GPU 评测 | [`qr_svd_rank_compress.py`](../nvidia-nemotron-reasoning/src/qr_svd_rank_compress.py) |

---

## 方向 A（暂缓）：Nemotron 7 类题型分层错误诊断

### 研究问题
在固定基座（`nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`）与评测配置（vLLM `temperature=0.0`、`max_model_len=8192`、`max_tokens=7680`）下，拆解模型在 7 类隐藏规则任务上的失分构成：
- 多少失分来自**生成超长触发 `7,680` 截断**？
- 多少失分来自**答案已推对但 `\boxed{...}` 格式缺失或回退提取失误**？
- 多少失分来自**归纳规则错误或中间算术/位运算漂移**？

### 实验协议与算力门槛
- **样本划分**：从官方 `train.csv`（9,500 题）按 7 类题型分层抽样 700–1,400 题（每类 100–200 题），固定随机种子，并注明与公开适配器训练集的潜在重叠。
- **硬件预算**：加载 ~60 GB BF16 基座 + LoRA 需要 1× 80 GB 显存 GPU（A100 80GB / H100 / RTX Pro 6000），预计推理耗时 1–3 小时。
- **验收产出**：
  1. 分层评测汇总表：每类题型的严格匹配/1% 数值容差准确率、`\boxed{}` 直接命中率、回退提取占比、`7,680` 截断率与中位生成 token 数；
  2. 典型错误案例抽检（覆盖 `cryptarithm` 回溯截断、`bit_manipulation` 位宽漂移、`gravity` $g$ 估计误差等）。

---

## 方向 B（暂缓）：Deep Past 文档分组验证集候选缓存与单因子回放

### 研究问题
利用已实现的 [`dual-byt5-replay-v6.4.ipynb`](../deep-past-akkadian/notebooks/dual-byt5-replay-v6.4.ipynb) 与 [`replay.py`](../deep-past-akkadian/examples/replay.py)，在真实古亚述语平行句对上隔离验证三项赛时未能单因子归因的假设：
1. **零分回退收益**：固定候选池与后处理，比较 `strict` 与 `v6.3` 零分回退的语料级 $\sqrt{\mathrm{BLEU} \times \mathrm{chrF++}}$ 差值与选句翻转率；
2. **第 5 条 beam 影响**：一次缓存 `BEAM_COUNT=5`（统一搜索宽度 8），在 CPU 上隔离对比 `--beam-limit 4` 与 `--beam-limit 5`；
3. **领域后处理净收益**：固定候选池与选句器，比较默认开启 `FIX-1~7` 与 `--no-post` 的语料级得分及金额/单位误改抽检。

### 实验协议与复跑命令
- **样本划分**：按文档 ID（`oare_id` / 泥板编号）分组切分本地验证集，避免同泥板片段泄漏，并在报告中显式声明公开 ByT5 权重可能见过训练集样本的局限。
- **硬件预算**：单卡 T4 / L4 约 1–2 小时一次性生成 `candidates.jsonl`（挂载 `sacrebleu==2.6.0` 离线 wheel 与两份公开 ByT5 权重）。
- **CPU 零成本回放命令**（生成 `candidates.jsonl` 后直接执行）：
  ```bash
  python deep-past-akkadian/examples/replay.py candidates.jsonl --beam-limit 4 --details
  python deep-past-akkadian/examples/replay.py candidates.jsonl --beam-limit 5 --details
  python deep-past-akkadian/examples/replay.py candidates.jsonl --beam-limit 4 --no-post
  ```

---

## 方向 C（暂缓）：未合并前 `64 → 32` 真实融合 `in_proj` 压缩与推理掉点实测

- 已完成的真实适配器分析基于 `kienngx/nemotron-nano-30b-trained/triton/tinker-adapter/1`，该公开检查点在导出为 PEFT 格式时已满足 `r = 32`（`rank_pattern: {"in_proj": 32}`），因此当前实测刻画的是**真实 30B Hybrid MoE 全部 9 类模块在 `r = 32` 下的奇异值谱分布及 `32 → 24 / 16 / 8 / 4` 的矩阵重构误差**。
- 若后续获得合并前的双路 `r = 32` 原始检查点（分离的 `gate_proj` 与 `x_proj` 因子），可直接调用 [`compress_fused_in_proj_qr_svd`](../nvidia-nemotron-reasoning/src/qr_svd_rank_compress.py) 实测真实 `64 → 32` 压缩能量保留率，并在 vLLM 推理端对照压缩前后的 7 类题型准确率变化，补齐“矩阵 Frobenius 误差 → 端到端推理掉点”的实证闭环。
