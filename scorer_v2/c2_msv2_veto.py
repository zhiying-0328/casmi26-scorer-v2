# ===== ours: msv2 veto on the 0.531 neural rank-1 swap (5th voter, subset of the 0.531 swaps) =====
# Runs right after sanpier's NEURAL RANK-1 SWAP cell. That cell moved a same-formula challenger to rank 1 on at most 15
# ICE-blind lists when V10, V9, V7-CrossPhys and V11 all scored it above the leader. Here our scorer_v2 model (msv2,
# multi-scale m/z encoding; dataset zhiying328/casmi26-msv2-bundle) scores the same final top 25 of each swapped list;
# if msv2 ranks the challenger BELOW the old leader by more than MSV2_VETO_Z (z over the top 25), the row is restored
# from submission_pre_c2probe.csv (the list exactly as the 0.527 wrote it). No new swaps are ever added.
# Any error, missing bundle or late session: submission.csv is left exactly as the 0.531 wrote it.
# Commit run (visible placeholder): only a smoke test of the model path; submission.csv is never touched.
MSV2_VETO_Z = 0.0          # veto when z_msv2(challenger) - z_msv2(leader) < -MSV2_VETO_Z
MSV2_VETO_MAX_H = 8.85     # session hours: later -> skip (keep the 0.531 swaps)
import importlib.util as _mv_ilu, json as _mv_json, os as _mv_os, sys as _mv_sys, time as _mv_time, traceback as _mv_tb, types as _mv_types
from pathlib import Path as _mv_Path
import numpy as _mv_np
import pandas as _mv_pd


def _mv_find_bundle(base='/kaggle/input'):
    for p in sorted(_mv_Path(base).rglob('final_model.pt')):
        c = p.parent / 'config.json'
        try:
            if c.is_file() and 'mz_encoding' in _mv_json.loads(c.read_text()) and (p.parent / 'model.py').is_file():
                return p.parent
        except Exception:
            pass
    return None


def _mv_load(bundle, device):
    import torch
    pkg = '_casmi_msv2_veto'
    m = _mv_types.ModuleType(pkg)
    m.__path__ = [str(bundle)]
    _mv_sys.modules[pkg] = m
    for name in ('features', 'model'):
        spec = _mv_ilu.spec_from_file_location(pkg + '.' + name, _mv_Path(bundle) / (name + '.py'))
        mod = _mv_ilu.module_from_spec(spec)
        _mv_sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    feat = _mv_sys.modules[pkg + '.features']
    cfg = _mv_json.loads((_mv_Path(bundle) / 'config.json').read_text())
    model = _mv_sys.modules[pkg + '.model'].SpectrumCandidateModel(cfg).to(device)
    ck = torch.load(_mv_Path(bundle) / 'final_model.pt', map_location=device, weights_only=True)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model, feat, cfg


def _mv_scores(model, feat, cfg, rows, smiles, device):
    """Same scoring as the pipeline's neural_scores.py: mean over every usable query spectrum of cos/T + w*fp.
    Returns {smiles: score}; a SMILES RDKit cannot parse gets no score."""
    import torch
    rec = []
    for r in rows.itertuples(index=False):
        try:
            pk, n = feat.peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, cfg['max_peaks'])
            if n < cfg['min_peaks']:
                continue
            mt, ai = feat.metadata(r.precursor_mz, r.adduct, getattr(r, 'ionization_mode', ''), getattr(r, 'collision_energy_ev', None))
            rec.append((pk, n, mt, ai))
        except (ValueError, TypeError):
            continue
    if not rec:
        return {}
    ok, fps = [], []
    for s in smiles:
        try:
            fps.append(feat.structure(s, cfg['fp_bits'])[-1])
            ok.append(s)
        except Exception:
            pass
    if len(ok) < 2:
        return {}
    with torch.inference_mode():
        F = torch.tensor(_mv_np.stack(fps), device=device, dtype=torch.float32)
        M = model.encode_molecules(F)
        x = torch.tensor(_mv_np.stack([v[0] for v in rec]), device=device)
        ln = torch.tensor([v[1] for v in rec], device=device, dtype=torch.long)
        mt = torch.tensor(_mv_np.stack([v[2] for v in rec]), device=device)
        ad = torch.tensor([v[3] for v in rec], device=device, dtype=torch.long)
        Z, P = model.encode_spectra(x, ln, mt, ad)
        comb = (Z @ M.T).cpu().numpy() / cfg['temperature'] + cfg['fp_score_weight'] * (P @ F.T / cfg['fp_bits']).cpu().numpy()
    comb = comb.mean(0)
    return {s: float(v) for s, v in zip(ok, comb) if _mv_np.isfinite(v)}


def _mv_z(d):
    v = _mv_np.array(list(d.values()), dtype=float)
    sd = float(v.std()) if len(v) > 1 else 0.0
    mu = float(v.mean()) if len(v) else 0.0
    return {k: ((x - mu) / sd if sd > 1e-9 else 0.0) for k, x in d.items()}


def _mv_lists(path):
    d = _mv_pd.read_csv(path, dtype=str, keep_default_na=False)
    return d, {str(m): [t for t in x.split(';') if t] for m, x in zip(d.molecule_id, d.smiles)}


def _mv_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _mv_time.time()
    work = _mv_Path(work)
    audit = dict(rerun=rerun, veto_z=MSV2_VETO_Z, checked=[], vetoed=0, kept=0)
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    bundle = _mv_find_bundle(g.get('MSV2_INPUT', '/kaggle/input'))
    if bundle is None:
        raise RuntimeError('msv2 bundle not found (attach zhiying328/casmi26-msv2-bundle)')
    test = _mv_pd.read_parquet(_mv_Path(str(g['COMP'])) / 'test.parquet')
    test['molecule_id'] = test.molecule_id.astype(str)
    q = {m: x for m, x in test.groupby('molecule_id', sort=False)}
    model, feat, cfg = _mv_load(bundle, device)
    audit.update(bundle=str(bundle), device=device)
    sub_path = work / 'submission.csv'
    sub, post = _mv_lists(sub_path)

    if not rerun:                                   # commit: model-path smoke test on one visible list, file untouched
        mid = next(m for m, L in post.items() if m in q and len(L) >= 2)
        sc = _mv_scores(model, feat, cfg, q[mid], post[mid][:25], device)
        assert len(sc) >= 2, ('msv2 smoke: no scores', mid)
        audit.update(smoke_mid=mid, smoke_scored=len(sc), seconds=round(_mv_time.time() - t0, 1))
        (work / 'msv2_veto_audit.json').write_text(_mv_json.dumps(audit, indent=1, default=str))
        print('[msv2veto] commit smoke ok (submission.csv unchanged):', _mv_json.dumps(audit, default=str), flush=True)
        return audit

    el = (t0 - float(g['NB_T0'])) / 3600
    if el > MSV2_VETO_MAX_H:
        raise RuntimeError(f'session {el:.2f} h > {MSV2_VETO_MAX_H} h')
    pre_path = work / 'submission_pre_c2probe.csv'
    au_path = work / 'c2a_real_audit.json'
    if not pre_path.is_file() or not au_path.is_file():
        audit['reason'] = 'the 0.531 swap wrote nothing'
        print('[msv2veto] NO CHANGE:', audit['reason'], flush=True)
        return audit
    c2 = _mv_json.loads(au_path.read_text())
    fired = {str(e['mid']): e for e in c2.get('fired') or []}
    _, pre = _mv_lists(pre_path)
    assert list(pre) == list(post), 'molecule order differs'
    veto = set()
    for mid in post:
        if pre[mid] == post[mid]:
            continue
        e = fired[mid]
        lead, chal = e['lead'], e['chal']
        assert pre[mid][0] == lead and post[mid][:2] == [chal, lead], (mid, 'unexpected swap shape')
        sc = _mv_scores(model, feat, cfg, q[mid], post[mid][:25], device) if mid in q else {}
        z = _mv_z(sc)
        dz = (z[chal] - z[lead]) if (chal in z and lead in z) else None
        bad = dz is not None and dz < -MSV2_VETO_Z
        audit['checked'].append(dict(mid=mid, dz=None if dz is None else round(dz, 4), n_scored=len(sc),
                                     c2_margin=e.get('metric'), vetoed=bad))
        if bad:
            veto.add(mid)
    audit['vetoed'], audit['kept'] = len(veto), len(audit['checked']) - len(veto)
    if veto:
        new = [(';'.join(pre[m]) if m in veto else x) for m, x in zip(sub.molecule_id.astype(str), sub.smiles)]
        res = sub.assign(smiles=new)
        sub.to_csv(work / 'submission_pre_msv2veto.csv', index=False)
        tmp = str(sub_path) + '.mv_tmp'
        res.to_csv(tmp, index=False)
        assert _mv_pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
        _mv_os.replace(tmp, sub_path)
    audit['seconds'] = round(_mv_time.time() - t0, 1)
    (work / 'msv2_veto_audit.json').write_text(_mv_json.dumps(audit, indent=1, default=str))
    print(f"[msv2veto] checked {len(audit['checked'])} swaps, vetoed {len(veto)}", flush=True)
    for c in audit['checked']:
        print('[msv2veto]', _mv_json.dumps(c, default=str), flush=True)
    return audit


if __name__ != 'msv2_veto_test':
    try:
        _mv_run()
    except Exception:
        _mv_tb.print_exc()
        if not IS_RERUN:
            raise
        print('[msv2veto] error: submission.csv left as the 0.531 wrote it', flush=True)
