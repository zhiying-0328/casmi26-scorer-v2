"""训练配置。消融实验每组只改一个因素，用于回答「每项改进到底值多少」（课程报告的核心表格）。"""

BASE = dict(
    seed=20261023,            # 与公开 kit 相同 -> 相同的验证划分
    fp_bits=2048, max_peaks=96, min_peaks=3, val_fraction=0.1,
    val_candidates=256, max_validation_molecules=2000,
    temperature=0.1, aux_weight=0.5, fp_score_weight=2.0,
    lr=3e-4, warmup_steps=1000, weight_decay=0.01,
    patience=6, require_gpu=True, refit_full=False,
    select_metric='mrr_np',   # 测试集是天然产物 -> 用天然产物子集选最优 epoch
    workers=4,
)

# 原 kit 的结构与超参（宽 192、3 层、6 头，batch 96，16 个困难负例）
KIT = dict(width=192, heads=6, layers=3, embedding=192, dropout=0.1,
           batch_size=96, hard_negatives=16, negative_pool=128, mol_hidden=512, mol_layers=1,
           n_adducts=13)

NO_DOMAIN = dict(tims_prob=0.0, synthetic_weight=1.0, ppm_jitter=0.0, peak_dropout=0.0, intensity_jitter=0.08)
DOMAIN = dict(tims_prob=0.5, synthetic_weight=0.5, ppm_jitter=3.0, peak_dropout=0.1, intensity_jitter=0.08)

ABL_BUDGET = dict(epochs=24, steps_per_epoch=1000, hours=1.0)

ABLATIONS = {
    # A0 = 原 kit（float16 输入 + 3.9 Da 最短周期编码），只是训练量和我们一致
    'A0_kit':        {**BASE, **KIT, **NO_DOMAIN, **ABL_BUDGET, 'mz_encoding': 'legacy', 'pair_bias': False},
    # A1 = 只换质量编码：float32 + 多尺度正弦（周期 2000 Da → 0.008 Da）
    'A1_multiscale': {**BASE, **KIT, **NO_DOMAIN, **ABL_BUDGET, 'mz_encoding': 'multiscale', 'pair_bias': False},
    # A2 = A1 + 峰对质量差注意力偏置
    'A2_pairbias':   {**BASE, **KIT, **NO_DOMAIN, **ABL_BUDGET, 'mz_encoding': 'multiscale', 'pair_bias': True},
    # A3 = A2 + 领域针对性（timsTOF 优先采样、合成库降权、ppm 抖动、峰丢弃）
    'A3_domain':     {**BASE, **KIT, **DOMAIN, **ABL_BUDGET, 'mz_encoding': 'multiscale', 'pair_bias': True},
}

# [已废弃，2026-12-01] 大模型版：分子塔 2×1024 容量过大，记住了训练分子身份，过拟合
# （训练 loss 0.70，验证天然产物 MRR 在第 7–17 epoch 见顶 0.610 后下滑，不如 A3 的 0.654）
FINAL_BIG_OVERFIT = {**BASE, **DOMAIN,
         'width': 256, 'heads': 8, 'layers': 4, 'embedding': 256, 'dropout': 0.1,
         'batch_size': 128, 'hard_negatives': 32, 'negative_pool': 160, 'mol_hidden': 1024, 'mol_layers': 2,
         'n_adducts': 13, 'mz_encoding': 'multiscale', 'pair_bias': True,
         'epochs': 60, 'steps_per_epoch': 1500, 'hours': 8.0, 'patience': 8}

# 冒烟测试（本地 CPU，几分钟）
SMOKE = {**BASE, **KIT, **DOMAIN, 'width': 64, 'heads': 4, 'layers': 2, 'embedding': 64, 'mol_hidden': 128,
         'batch_size': 16, 'hard_negatives': 4, 'negative_pool': 16, 'val_candidates': 16,
         'max_validation_molecules': 20, 'epochs': 3, 'steps_per_epoch': 15, 'hours': 0.2, 'warmup_steps': 5,
         'require_gpu': False, 'workers': 2, 'mz_encoding': 'multiscale', 'pair_bias': True}

# 最终模型 v2：A3 配置不变（已验证最优），只把训练从 24k 步延长到 40k 步，余弦学习率完整退火到底
FINAL = {**ABLATIONS['A3_domain'], 'epochs': 40, 'steps_per_epoch': 1000, 'hours': 4.0, 'patience': 10}
