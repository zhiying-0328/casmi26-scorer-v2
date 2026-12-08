# CASMI 2026 · scorer_v2：高精度质量编码的谱-结构打分器

Enveda CASMI 2026（Kaggle）参赛代码，也是《数据挖掘》课程大作业。
队伍：baobaoba（4）。本仓库由 zhiying328 整理。

**一句话**：公开方案里的神经打分器把碎片质量量化到 0.24–0.98 Da，看不到区分元素组成的"质量亏损"。我们改用 float32 存储和多尺度正弦编码（最短周期 0.008 Da），再针对天然产物和 timsTOF 做采样与增强。验证集上天然产物 MRR 从 **0.525 提高到 0.699**。

> 第一次读请先看 [`docs/原理大白话.md`](docs/原理大白话.md)（原理）和 [`docs/竞赛理解与提分方案.md`](docs/竞赛理解与提分方案.md)（赛题与全过程）。

---

## 结果

**离线验证**：同一批 2000 个验证分子（天然产物和合成药物各 1000 个），每个分子配 255 个同分子式或近质量的干扰项，指标为 MRR@25。

| 模型 | 总体 | Top1 | **天然产物** | 合成 | 同分异构 |
|---|---|---|---|---|---|
| A0 公开 kit 编码（对照） | 0.603 | 47.0% | 0.525 | 0.681 | 0.612 |
| A1 + 多尺度质量编码 | 0.671 | 54.2% | 0.616 | 0.727 | 0.672 |
| A2 + 峰对质量差偏置 | 0.676 | 54.4% | 0.612 | 0.739 | 0.676 |
| A3 + 天然产物/timsTOF 针对性 | 0.676 | 54.3% | 0.654 | 0.697 | 0.672 |
| **final2 = A3 训练 4 万步** ✅ | **0.728** | **60.6%** | **0.699** | 0.757 | 0.725 |
| 大模型版（失败：过拟合） | 0.593 | 44.9% | 0.610 | 0.575 | 0.576 |

**公开榜**

| 日期 | 提交 | 公开榜 |
|---|---|---|
| 11 月 | 队伍之前的最好成绩 | 0.488 |
| 12-01 | 0.512 公开管线 + final2，融合权重 0.33 | 0.497 |
| 12-06 | 对照 A：0.512 公开管线原样 | 0.512 |
| 12-07 | B：0.512 + final2 补位，权重 1.4，第 1 名锁定 | 0.492 |
| 12-07 | 0.512 + msv2 只重排第 2–25 名（第 1 名锁定，λ=0.35） | 0.507 |
| 12-07 | **sanpier 0.531 公开 notebook 原样复刻**（`c531_fork`） | **0.531** |
| 12-08 | **0.531 + msv2 当第 5 个评委否决第 1 名交换**（`c531_msv2veto`） | **0.531** |

结论：
- 在 0.512 管线上，msv2 无论是融合进神经分数、补位还是只重排第 2–25 名，公开榜都比原版低（0.492–0.507）。
  分析见 `docs/竞赛理解与提分方案.md` 第 7 节。简单说：直接改神经分数会动到第一名，而 0.512 管线的门控和阈值是对着公开榜调出来的。
  另外，离线验证集（公开谱库）和隐藏测试集（Enveda 自测的 timsTOF 天然产物）分布不同，离线的提升没有迁移过去。
- 换到 0.531 管线后，msv2 只用来"否决"其他四个神经打分器一致同意的第 1 名交换，公开榜和原版持平（0.531）。
  说明在公开榜那约 1/3 的分子上，msv2 的否决要么没触发，要么撤回的对错相抵。重跑时的审计文件看不到，所以没法区分这两种情况。
- 公开榜约 124 个分子，一个分子的第 1 名对错大约值 0.004，±0.004 以内都算噪声。

---

## 目录

```
docs/                   赛题理解、原理讲解、赛前调研
scorer_v2/              我们的模型（代码 + Kaggle notebook 生成器 + 接入补丁）
  ├─ features.py / model.py / prepare.py / train.py / configs.py
  ├─ integrate_into_0512.py   接入 0.512 管线的补丁（改融合方式就改这里）
  ├─ make_blend_kernel.py     生成"0.512 + 我们模型"的 notebook
  ├─ build_notebooks.py       生成训练用 notebook（prep / smoke / ablation / final）
  ├─ kaggle_kernels/          可直接 `kaggle kernels push` 的目录
  └─ selftest.py              本地冒烟测试（CPU，约 2 分钟）
models/msv2_final2/     最终模型（= Kaggle 数据集 zhiying328/casmi26-msv2-bundle）
results/                全部实验的训练曲线、日志、提交文件
```

---

## 快速上手

### 1. 环境（Windows 示例）
```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch pandas pyarrow rdkit==2026.3.3 kaggle
.venv/Scripts/python scorer_v2/selftest.py        # 最后打印 SELFTEST PASS
```

### 2. Kaggle 令牌（每人用自己的账号）
Kaggle → 头像 → Settings → API → **Create New Token**，然后保存到本机：
```bash
mkdir -p ~/.kaggle && echo 你的令牌 > ~/.kaggle/access_token
kaggle config view                                 # 应显示你的用户名
```
⚠️ 令牌**不要**提交到 git，`.gitignore` 已经排除了。

### 3. 模型数据集的访问权限
`zhiying328/casmi26-msv2-bundle` 目前是**私有**的。队友要用的话，需要在数据集页面 → Settings → Sharing 里加为协作者，或者改成公开。
也可以用仓库里的 `models/msv2_final2/` 在自己账号下建一个同样的数据集：先改 `dataset-metadata.json` 里的 `id`，再执行
`kaggle datasets create -p models/msv2_final2`。

---

## 改一下 → 提交（最常用流程）

**例：换一个融合权重再交一版**
```bash
# 1) 生成 notebook（会自动拉取 0.512 原版，再打上我们的补丁）
python scorer_v2/make_blend_kernel.py --weight 0.15 --user 你的用户名 --bundle zhiying328/casmi26-msv2-bundle

# 2) 推到 Kaggle 运行（这一步不是提交；预演只处理 12 个分子，约 40 分钟）
kaggle kernels push -p scorer_v2/kaggle_kernels/blend_w015
kaggle kernels status 你的用户名/casmi26-msv2-0512-blend-w015

# 3) 跑完后检查日志，必须能看到 "MSV2 blended into neural_candidate_features.parquet"
kaggle kernels output 你的用户名/casmi26-msv2-0512-blend-w015 -p out/

# 4) 提交（-v 是 notebook 的版本号；全队每天 5 次）
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
    -k 你的用户名/casmi26-msv2-0512-blend-w015 -v 1 -f submission.csv -m "说明这次改了什么"
kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra   # 查看分数（重跑全部分子要 3–8 小时）
```

**改融合方式**：编辑 `scorer_v2/integrate_into_0512.py`，然后从第 1 步开始。
**改模型或训练**：编辑 `scorer_v2/configs.py` / `model.py` / `train.py` →
`python scorer_v2/build_notebooks.py 你的用户名` →
`kaggle kernels push -p scorer_v2/kaggle_kernels/final`（GPU 约 1–3 小时）→ 下载输出里的 `msv2_bundle/` →
复制到 `models/msv2_final2/` → `kaggle datasets version -p models/msv2_final2 -m "说明"` → 重新生成并推送 blend notebook。
（如果改了 `features.py` 或 `prepare.py`，要先重新推送一次 `kaggle_kernels/prep`，CPU 约 50 分钟。）

---

## 0.531 公开管线（sanpier）+ msv2 否决

队友推荐的 [sanpier 0.531](https://www.kaggle.com/code/sanpier/casmi26-lb-0-531-neural-rank-1-swap) 和 0.527、0.524 是同一条线上的三个版本：
0.524（STRAT）→ e160 0.526 → +analog 12 邻居 0.527 → +神经第 1 名交换 0.531。所以 0.531 已经包含了另外两个。

0.531 新加的部分是：在 ICEBERG/GLACIER 打不了分的列表上（负离子模式、不支持的加合物、超出模拟预算），如果 V10、V9、V7-CrossPhys、V11
**四个**神经打分器都认为某个同分子式候选比第 1 名好，就把它换到第 1 名。最多换 15 个列表。

```bash
python scorer_v2/make_531_kernel.py --user 你的用户名     # 生成两个目录
kaggle kernels push -p scorer_v2/kaggle_kernels/c531_fork       # 原样复刻，代码逐字节一致，预期 0.531
kaggle kernels push -p scorer_v2/kaggle_kernels/c531_msv2veto   # + 我们的 msv2 当第 5 个评委
```

**msv2veto**（`scorer_v2/c2_msv2_veto.py`）：对 0.531 换过的每个列表，用 msv2 给最终前 25 名打分。如果 msv2 认为新的第 1 名不如原来的第 1 名，就撤回这次交换。
这个变体只会撤回交换，不会新增，所以它和 0.531 的差别只在被撤回的那几个列表上，公开榜的差值可以直接算作 msv2 的贡献。
出错、找不到模型或时间不够时，结果和 0.531 完全一样。运行后看 `msv2_veto_audit.json`。

## 待办（欢迎认领）

- [ ] **B：只调整第 2–25 名**。第一名保持 0.512 原样，第 2–25 名按 `−ln(原名次) + λ·z(我们的分数)` 重新排序。目的是避开"动第一名"的风险，同时利用我们模型区分同分异构体的能力。
- [ ] **A：交一版原样的 0.512 管线保底**（先和组长确认路线）。
- [ ] 最终从所有提交里选 2 个：一个公开榜最高，一个私榜更稳（私榜占 67%，可能有更多 class 3）。

## 注意事项
- 公开榜只有约 124 个分子，**±0.004 以内都是噪声**。判断改进好坏以 `results/` 里的离线验证为主。
- GPU 额度每人每周 30 小时。训练 notebook 会读取 prep notebook 的输出，不会重复做预处理。
- 代码派生自 `sanpier/casmi-spectrum-model-v1`（Apache-2.0）。接入目标是 `ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence`（公开 notebook）。
