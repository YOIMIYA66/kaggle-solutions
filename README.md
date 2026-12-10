# Kaggle Solutions & Post-Mortems

> 个人 Kaggle 竞赛技术方案、工程实现与赛后金牌复盘仓库（2× Kaggle Bronze）。  
> Engineering writeups, reproducible inference/compression modules, notebooks, and Gold-solution post-mortems by **Lyu Bingrong** ([Portfolio](https://yoimiya66.github.io/) · [Kaggle `@lvbingrong`](https://www.kaggle.com/lvbingrong)).

## 竞赛成绩总览 · Competition Summary

| 竞赛 · Competition | 成绩 · Standing | 核心技术与产出 · Key Engineering | 目录 · Directory |
| :--- | :---: | :--- | :--- |
| **[Deep Past Challenge — Translate Akkadian to English](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)** (`2026.03`) | **Rank 141 / 2,674**<br>Top 5.3% · Bronze | 双 `ByT5-Base`（~582M）跨模型集成、对齐赛评的几何均值 MBR ($\sqrt{\text{BLEU}\times\text{chrF++}}$)、T4 9h 算力预算治理（`beam=5→4` 排障 + 5 温度 28 候选池）、7 项古亚述语后处理修复（`FIX-1~7`）与上游数据层复盘 | [`deep-past-akkadian/`](./deep-past-akkadian/) |
| **[NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge)** (`2026.06`) | **Rank 256 / 4,185**<br>Top 6.1% · Bronze | `Nemotron-3-Nano-30B-A3B`（Hybrid Mamba-2 + Transformer MoE）基线到适配器演进分析（`packing=False` 防 SSM 串扰、Mamba/MoE 全线性 LoRA、校验 CoT `4096/8192` 扩长、Blackwell 算子回退、融合投影 `QR + SVD` Rank-32 压缩与 `submission.zip` 校验）及金牌符号求解器复盘 | [`nvidia-nemotron-reasoning/`](./nvidia-nemotron-reasoning/) |

---

## 仓库结构 · Repository Layout

```text
kaggle-solutions/
├── deep-past-akkadian/
│   ├── README.md                                  # 完整技术 Writeup、实验排障记录与金牌数据层复盘
│   ├── notebooks/
│   │   └── dual-byt5-geometric-mbr-v6.3.ipynb     # Kaggle T4 离线提交版 v6.3 推理 Notebook
│   ├── src/
│   │   └── akkadian_mbr.py                        # 独立可复用的预处理、FIX-1~7 后处理与几何均值 MBR 模块
│   └── tests/
│       └── test_akkadian_mbr.py                   # 单元测试（覆盖 7 项古亚述语规则修复与 MBR 长度过滤）
└── nvidia-nemotron-reasoning/
    ├── README.md                                  # 30B Hybrid-MoE 基线→0.86 优化拆解与金牌 (~0.92) 复盘
    ├── notebooks/
    │   └── nemotron-lora-sft-and-verify.ipynb     # SFT/LoRA 配置、Blackwell 补丁、QR+SVD 降秩与提交校验 Notebook
    ├── src/
    │   └── qr_svd_rank_compress.py                # 融合 LoRA 投影 Thin-QR + SVD Rank-32 降秩与 PEFT 校验器
    └── tests/
        └── test_qr_svd_rank_compress.py           # 单元测试（验证 Rank≤32 约束、Eckart-Young 最优性与能量保留）
```

---

## 快速自检 · Quick Local Verification

两个赛题的核心算法模块均已抽离 Kaggle 私有数据与 GPU 依赖，可在本地纯 CPU 环境下数秒内运行单元测试：

```bash
# 1. 验证 Deep Past 古亚述语预处理、FIX-1~7 后处理规则与几何均值 MBR 选优
python -m unittest discover -s deep-past-akkadian/tests -v

# 2. 验证 NVIDIA Nemotron 融合 LoRA Thin-QR + SVD Rank-32 降秩与 PEFT 提交包校验
python -m unittest discover -s nvidia-nemotron-reasoning/tests -v
```

---

## 透明声明与致谢 · Transparency & Attribution

本仓库严格区分**本人完成的推理/后处理/压缩验证工程、复用的开源预训练权重与社区基线，以及赛后对照金牌方案的复盘分析**：
- **Deep Past**：底层两个 `ByT5-Base` checkpoint 复用自社区公开权重（`assiaben`、`mattiaangeli`），本仓库聚焦于 `v3 → v6.3` 推理集成、指标对齐的几何均值 MBR 选优、T4 9h 超时排障与 7 项古亚述语后处理修复。
- **NVIDIA Nemotron**：围绕官方 `0.53` Starter 与 30B Hybrid Mamba-2 + MoE 架构，完整记录了从基线微调调优到社区高分 `r≤32` 适配器路线（致谢 `ryanholbrook`、`dennisfong`、`konbu17`、`kienngx`、`huikang`、`asalhi`、`dgxchen` 等开源作者）的技术机理与验证代码，并将前 3 名金牌方案（`xrwr`、`vli`、`YS-L`）的符号求解器范式单独标注为「赛后复盘」。

## 联系方式 · Links

- 个人主页 / Portfolio: https://yoimiya66.github.io/
- Kaggle Profile: https://www.kaggle.com/lvbingrong
- GitHub: https://github.com/YOIMIYA66
