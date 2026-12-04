# scorer_v2 —— 我们自己的谱-结构神经打分器

派生自公开 kit `sanpier/casmi-spectrum-model-v1`（Apache-2.0），推理接口完全兼容，可以直接插进 0.512 公开管线。

## 文件

| 文件 | 作用 |
|---|---|
| `features.py` | 峰/元数据/结构特征（训练和推理共用）。峰以 **float32、原始 Da** 输出 |
| `model.py` | 谱 Transformer + 指纹 MLP 双塔；**多尺度正弦质量编码**、**峰对质量差注意力偏置** |
| `prepare.py` | train.parquet → 内存映射训练文件（结构规范化多进程并行） |
| `train.py` | InfoNCE + 困难负例 + 指纹辅助损失；timsTOF 优先、合成库降权、增强、分层验证 |
| `configs.py` | 消融组 A0–A3 与最终模型 FINAL |
| `kaggle_train_scorer_v2.ipynb` | **上传到 Kaggle 跑的训练 notebook**（源码已内嵌，由 `build_notebooks.py` 生成） |
| `integrate_into_0512.py` | 粘贴进 0.512 notebook 的接入补丁 |
| `selftest.py` | 本地 CPU 冒烟测试（合成数据 → 训练 → 用 0.512 原版 `neural_scores.py` 推理 → 补丁） |

改了任何 `.py` 之后，记得重新运行 `python scorer_v2/build_notebooks.py` 重新生成 ipynb。

## 发现的问题与改法（报告素材）

| 问题（原 kit） | 证据 | 改法 |
|---|---|---|
| 峰数据以 float16 存储 m/z/1000，量化步长 0.24 Da（m/z 250–500）/ 0.49 Da（500–1000）/ 0.98 Da（≥1000） | `prepare.py` 中的 `pk.astype('<f2')` | float32、原始 Da |
| 傅里叶编码 `sin(2^k·π·m/1000)`，k≤9，最短周期约 3.9 Da | `model.py` | 周期 2000→1 Da 对数均匀 + `sin(2π·n·frac(m))`，n≤128（最短周期 0.008 Da） |
| 测试集有 4 种加合物没有 embedding（落到"未知"） | 原 `ADDUCTS` 表 | 补齐，并对同义写法做映射 |
| 16 epoch × 500 step 时验证 MRR 仍在上升 | 原 `training_history.json`：0.13→0.48，最后一个 epoch 仍 +0.011 | 更长训练 + warmup/余弦学习率 + 早停 |
| 训练分子约 2/3 来自合成库 enveda-180，而测试集是天然产物 | 官方数据说明 | 合成库降权 0.5，按天然产物子集选模型 |
| 测试集全部是 timsTOF | 官方数据说明 | 有 timsTOF 谱的分子以 0.5 概率抽 timsTOF 谱；ppm 抖动 |

**本地合成数据对照**（键断裂碎片谱，CPU 400 步，验证分子训练时没见过）：A0 原版编码 MRR **0.514** → A1 多尺度 **0.717** → A2 +峰对偏置 **0.733**。这只说明机制有效，真实数据上的幅度要等 Kaggle 上的消融结果。

## Kaggle 操作步骤

**1. 消融实验**（约 5–6 h GPU，得到报告用的表格）
1. Kaggle → Create → New Notebook → File → Import Notebook → 选 `kaggle_train_scorer_v2.ipynb`
2. 右侧 Add Input：比赛数据 + `metric/rdkit-2026-3-3-wheel`；Accelerator 选 **GPU T4 x2 或 P100**
3. 确认 `MODE = 'ablation'` → **Save Version → Save & Run All (Commit)**，它会在后台跑，关掉页面也没关系
4. 跑完后在 Output 里看 `ablation_results.csv` 和 `curves.png`

**2. 最终模型**（约 3–9 h GPU，有早停；可以用队友账号和第 1 步并行）
1. 同一个 notebook 把 `MODE` 改成 `'final'` → Commit
2. 跑完后 Output → **New Dataset**，名字取 `casmi26-msv2-bundle`（⚠️ 名字里不要出现 `scorer-v2-model`，否则会被 0.512 管线误认成别人的模型）

**3. 接入 0.512 并提交**
1. 打开 `ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence` → Copy & Edit
2. Add Input → `casmi26-msv2-bundle`
3. 找到包含 `PUB_BUNDLE = BUNDLE` 的大 cell，把 `integrate_into_0512.py` 的全部内容粘贴到 `# ── Stage 3: Consensus & Candidate Selection` 这一行**之前**
4. Commit → Submit。日志里应该能看到 `MSV2 blended into neural_candidate_features.parquet: ...`
5. 第二次提交把 `V2_WEIGHT` 改成 0.5，对比两次结果

**怎么判断有没有用**：公开榜只有约 124 个分子，±0.004 以内都是噪声。主要依据是消融表和 `mrr_np`（天然产物子集），公开榜只作参考。

## 本地自测

```bash
.venv/Scripts/python scorer_v2/selftest.py      # 约 2 分钟，最后打印 SELFTEST PASS
```
