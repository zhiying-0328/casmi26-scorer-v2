# ═══════════════════════════════════════════════════════════════════════════════════════════════
# scorer_v2 接入补丁 —— 粘贴到 0.512 notebook（ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence）里
#
# 位置：包含 `PUB_BUNDLE = BUNDLE` 的那个大 cell 内，紧挨着这一行【之前】：
#         # ── Stage 3: Consensus & Candidate Selection ──────────────────────────────────
# 前提：Add Input 挂载我们的数据集 casmi26-msv2-bundle（内含 final_model.pt / config.json / model.py / features.py）
#
# 做法：用管线自带的 neural_scores.py 调我们的模型给同一批候选打分，然后把我们的分数按 V2_WEIGHT
#       凸组合进现有的 neural_score。为了不破坏下游按绝对间隔做的门控，我们的 z 分数先换算回
#       原分数在该分子内的均值/标准差尺度：
#           new = (1-w)·old + w·(μ_old + σ_old · z_ours)
# 找不到 bundle 或任何一步出错 -> 原样保留 0.512 的结果（不会让提交失败）。
# ═══════════════════════════════════════════════════════════════════════════════════════════════
V2_WEIGHT = 0.33          # 我们模型的权重；先交 0.33，再交 0.5 对比（公开榜 ±0.004 以内都算噪声）


def _find_msv2_bundle():
    for p in sorted(Path('/kaggle/input').rglob('final_model.pt')):
        c = p.parent / 'config.json'
        try:
            if c.is_file() and 'mz_encoding' in json.loads(c.read_text()) and (p.parent / 'model.py').is_file():
                return p.parent
        except Exception:
            pass
    return None


def _msv2_blend(target_name, evidence_name, bundle):
    out = ROOT / ('msv2_' + target_name)
    run_stage([sys.executable, CODE / 'neural_scores.py', bundle, 'final_model.pt',
               ROOT / evidence_name, ROOT / 'effective_query_spectra.parquet', out, 'cuda'],
              ROOT / ('msv2_' + target_name + '.log'), 'Neural scorer · msv2 · ' + target_name)
    a = pd.read_parquet(ROOT / target_name)
    key = ['molecule_id', 'smiles']
    b = pd.read_parquet(out).drop_duplicates(key).set_index(key).reindex(pd.MultiIndex.from_frame(a[key]))
    b.index = a.index
    b['molecule_id'] = a['molecule_id']
    old = a['neural_score'].astype(float)
    g = old.groupby(a['molecule_id'])
    mu, sd = g.transform('mean'), g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)
    ours = b['neural_score'].astype(float)
    go = ours.groupby(b['molecule_id'])
    z = (ours - go.transform('mean')) / go.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)
    ok = a['neural_ok'].astype(bool) & b['neural_ok'].fillna(False).astype(bool) & np.isfinite(z)
    a.loc[ok, 'neural_score'] = (1 - V2_WEIGHT) * old[ok] + V2_WEIGHT * (mu[ok] + sd[ok] * z[ok])
    a.to_parquet(ROOT / target_name, index=False)
    print(f'MSV2 blended into {target_name}: {int(ok.sum())}/{len(a)} rows, weight {V2_WEIGHT}', flush=True)


MSV2_BUNDLE = _find_msv2_bundle()
print('MSV2 bundle:', MSV2_BUNDLE, flush=True)
if MSV2_BUNDLE is not None and NEURAL_OK:
    try:
        _msv2_blend('neural_candidate_features.parquet', 'frozen_candidate_evidence.parquet', MSV2_BUNDLE)
    except Exception as _e:
        print('MSV2 final-list blend skipped:', repr(_e)[:300], flush=True)
    if OUTSIDERS_OK and (ROOT / 'outsider_neural_features.parquet').is_file():
        try:
            _msv2_blend('outsider_neural_features.parquet', 'outsider_evidence.parquet', MSV2_BUNDLE)
        except Exception as _e:
            print('MSV2 outsider blend skipped:', repr(_e)[:300], flush=True)
