"""本地冒烟测试（CPU，几分钟）：合成数据 -> prepare -> train -> 用 0.512 管线原版 neural_scores.py 推理。

合成谱不是随机数：对每个分子枚举所有非环单键断裂，碎片质量 + 质子即为峰位，
所以谱和结构之间存在真实、可泛化的对应关系（MetFrag 式的一键断裂）。
用法:  .venv/Scripts/python scorer_v2/selftest.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def make_molecules():
    """一批有同分异构体的分子（链/支链/官能团位置变化）。"""
    from rdkit import Chem
    out = set()
    for n in range(4, 11):
        chain = 'C' * n
        for pos in range(n):
            for fg in ('O', 'N', 'C(=O)O', 'OC', 'Cl', 'c1ccccc1', 'C(=O)N', 'S'):
                s = chain[:pos + 1] + f'({fg})' + chain[pos + 1:] if pos < n - 1 else chain + fg
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    out.add(Chem.MolToSmiles(m))
    return sorted(out)


def fragment_spectrum(smiles, rng, ce):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    m = Chem.MolFromSmiles(smiles)
    M = Descriptors.ExactMolWt(m)
    masses = []
    for b in m.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        frags = Chem.GetMolFrags(Chem.FragmentOnBonds(m, [b.GetIdx()], addDummies=False), asMols=True)
        for f in frags:
            masses.append(Descriptors.ExactMolWt(f) + 1.007276 - 1.007825 * rng.integers(0, 2))
    masses = np.array(sorted(set(np.round(masses, 4))) + [M + 1.007276])
    it = rng.random(len(masses)) ** (1 + ce / 30)
    noise = rng.uniform(20, M, 3)
    mz = np.r_[masses, noise] * (1 + rng.normal(0, 3e-6, len(masses) + 3))
    it = np.r_[it, rng.random(3) * 0.05]
    return mz, it / it.max(), M + 1.007276


def build_train(path, rng):
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey
    rows = []
    for s in make_molecules():
        key = MolToInchiKey(Chem.MolFromSmiles(s))
        for k in range(int(rng.integers(2, 5))):
            ce = float(rng.choice([10, 20, 40]))
            mz, it, prec = fragment_spectrum(s, rng, ce)
            lib = 'enveda-180' if hash(s) % 3 == 0 else ('enveda-np-examples' if k == 0 else 'gnps')
            rows.append(dict(normalized_smiles=s, inchikey=key, inchikey14=key[:14], ms2_mzs=mz.tolist(),
                             ms2_normalized_intensities=it.tolist(), precursor_mz=prec, adduct='[M+H]+',
                             ionization_mode='positive', collision_energy_ev=[ce], ingest_lib=lib,
                             instrument_type='timsTOF' if lib.startswith('enveda') else 'Orbitrap'))
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return df


def main():
    import configs
    import prepare
    import train
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix='scorer_v2_smoke_'))
    df = build_train(tmp / 'train.parquet', rng)
    print('SYNTHETIC', len(df), 'spectra', df.normalized_smiles.nunique(), 'molecules')

    results = {}
    for name, extra in [('legacy', dict(mz_encoding='legacy', pair_bias=False)), ('v2', {})]:
        cfg = {**configs.SMOKE, **extra, 'train_path': str(tmp / 'train.parquet'), 'work': str(tmp / 'cache'),
               'output': str(tmp / f'out_{name}')}
        if name == 'legacy':
            prepare.prepare(cfg)
            audit = json.loads((tmp / 'cache' / 'data_audit.json').read_text())
            assert audit['spectra'] > 0 and audit['validation_identities'] >= 2, audit
        res = train.run(cfg)
        hist = json.loads((Path(cfg['output']) / 'training_history.json').read_text())
        assert hist[-1]['loss'] < hist[0]['loss'] * 1.05, f'{name}: loss 没有下降 {hist}'
        results[name] = res

    # ---- 兼容性：用 0.512 管线原版 neural_scores.py 调我们的 bundle
    bundle = tmp / 'out_v2'
    q = df.groupby('normalized_smiles').head(2).head(12).copy()
    q['molecule_id'] = 'm_' + pd.factorize(q.normalized_smiles)[0].astype(str)
    q['adduct'] = np.where(np.arange(len(q)) % 2 == 0, '[M+H]+', '[M-H2O+H]+')   # 测试集写法
    queries = q[['molecule_id', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct',
                 'ionization_mode', 'collision_energy_ev']]
    queries.to_parquet(tmp / 'queries.parquet', index=False)
    allsmi = df.normalized_smiles.unique()
    ev = []
    for mid, g in q.groupby('molecule_id'):
        cands = [g.normalized_smiles.iloc[0]] + list(rng.choice(allsmi, 5, replace=False))
        for r, s in enumerate(dict.fromkeys(cands)):
            ev.append(dict(molecule_id=mid, smiles=s, baseline_rank=r + 1, processed=True))
    pd.DataFrame(ev).to_parquet(tmp / 'evidence.parquet', index=False)
    cmd = [sys.executable, str(HERE / 'third_party' / 'neural_scores_0512.py'), str(bundle), 'final_model.pt',
           str(tmp / 'evidence.parquet'), str(tmp / 'queries.parquet'), str(tmp / 'scored.parquet'), 'cpu']
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-800:], p.stderr[-2000:])
    assert p.returncode == 0, 'neural_scores.py 调用失败'
    sc = pd.read_parquet(tmp / 'scored.parquet')
    assert sc.neural_ok.all() and np.isfinite(sc.neural_score).all(), sc
    print(sc.head(8).to_string())

    # ---- 接入补丁：在模拟的 0.512 环境里执行 integrate_into_0512.py
    root = tmp / 'pipeline_root'
    (root / 'kaggle_input' / 'casmi26-msv2-bundle').mkdir(parents=True)
    for f in [f for f in bundle.iterdir() if f.is_file()]:
        shutil.copy2(f, root / 'kaggle_input' / 'casmi26-msv2-bundle' / f.name)
    shutil.copy2(HERE / 'third_party' / 'neural_scores_0512.py', root / 'neural_scores.py')
    shutil.copy2(tmp / 'evidence.parquet', root / 'frozen_candidate_evidence.parquet')
    shutil.copy2(tmp / 'queries.parquet', root / 'effective_query_spectra.parquet')
    old = sc.copy()
    old['neural_score'] = rng.normal(size=len(old)) * 3 + 10          # 模拟「现有集成分数」
    old.sample(frac=1, random_state=0).to_parquet(root / 'neural_candidate_features.parquet', index=False)

    def run_stage(args, log, name, quiet=None):
        r = subprocess.run([str(a) for a in args], capture_output=True, text=True)
        Path(log).write_text(r.stdout + r.stderr)
        assert r.returncode == 0, r.stderr[-1500:]

    patch = (HERE / 'integrate_into_0512.py').read_text(encoding='utf-8')
    patch = patch.replace("'cuda'", "'cpu'").replace("Path('/kaggle/input')", "Path(r'%s')" % (root / 'kaggle_input'))
    env = dict(Path=Path, pd=pd, np=np, json=json, sys=sys, ROOT=root, CODE=root, run_stage=run_stage,
               NEURAL_OK=True, OUTSIDERS_OK=False)
    exec(compile(patch, 'integrate_into_0512.py', 'exec'), env)
    new = pd.read_parquet(root / 'neural_candidate_features.parquet')
    chk = new.merge(old[['molecule_id', 'smiles', 'neural_score']], on=['molecule_id', 'smiles'], suffixes=('', '_old'))
    assert len(chk) == len(old) and not np.allclose(chk.neural_score, chk.neural_score_old), '补丁没有生效'
    # 尺度保持：每个分子内新分数的均值与旧分数一致
    gm = chk.groupby('molecule_id')[['neural_score', 'neural_score_old']].mean()
    assert np.allclose(gm.neural_score, gm.neural_score_old, atol=1e-6), gm
    print('INTEGRATION PATCH OK')
    print('\nSELFTEST PASS', json.dumps({k: v['best_record'] for k, v in results.items()}, indent=1, default=str))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
