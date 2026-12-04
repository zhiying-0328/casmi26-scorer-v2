"""把 train.parquet 预处理成训练用的内存映射文件。

派生自 sanpier/casmi-spectrum-model-v1 (Apache-2.0) 的 prepare.py。改动：
  * 峰张量以 float32 落盘（原版 float16 会把 m/z 量化到 0.24–0.98 Da（随 m/z 增大而变粗））
  * 结构标准化（互变异构规范化，很慢）先对唯一 SMILES 多进程并行算好
  * 记录每张谱的来源库 / 是否 timsTOF，用于 timsTOF 上采样与分层验证
  * 可选：把外部结构库（COCONUT 等）中与训练分子「同分子式」的结构作为额外困难负例
验证划分与原版相同（同一 seed、同一哈希规则），所以诊断 MRR 可以和公开 v1/v80 的训练日志直接对比。
"""
import collections
import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from features import PEAK_COLUMNS, metadata, peaks, structure

TIMS_LIBS = {'enveda-180', 'enveda-np-examples'}
SYNTHETIC_LIBS = {'enveda-180'}


def _quiet_rdkit():
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')   # 互变异构枚举上限 / kekulize 之类的警告，27 万个结构会刷屏


def _structure_safe(args):
    _quiet_rdkit()
    s, nbits = args
    try:
        k, c, f, m, fp = structure(s, nbits)
        return s, (k, c, f, m, np.packbits(fp.astype(np.uint8)))
    except Exception:
        return s, None


def compute_structures(smiles, nbits, workers):
    _quiet_rdkit()
    out = {}
    todo = [(s, nbits) for s in smiles]
    if workers <= 1:
        for t in todo:
            s, r = _structure_safe(t)
            out[s] = r
        return out
    with Pool(workers) as pool:
        for i, (s, r) in enumerate(pool.imap_unordered(_structure_safe, todo, chunksize=256)):
            out[s] = r
            if (i + 1) % 20000 == 0:
                print('STRUCTURES', i + 1, '/', len(todo), flush=True)
    return out


def _raw_formula(s):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    m = Chem.MolFromSmiles(str(s))
    return None if m is None else rdMolDescriptors.CalcMolFormula(m)


def external_negatives(paths, formulas, known_keys, nbits, workers, limit):
    """外部结构库里与训练分子同分子式的结构 -> 仅作负例（没有谱）。"""
    smiles = []
    for p in paths:
        p = str(p)
        df = pd.read_parquet(p) if p.endswith('.parquet') else pd.read_csv(p, sep='\t' if p.endswith(('.tsv', '.tsv.gz')) else ',', low_memory=False)
        col = next(c for c in ['canonical_smiles', 'smiles', 'compound_smiles', 'SMILES', 'normalized_smiles'] if c in df.columns)
        smiles += df[col].dropna().astype(str).tolist()
    smiles = list(dict.fromkeys(smiles))
    print('EXTERNAL raw structures', len(smiles), flush=True)
    if workers > 1:
        with Pool(workers) as pool:
            fs = pool.map(_raw_formula, smiles, chunksize=512)
    else:
        fs = [_raw_formula(s) for s in smiles]
    keep = [s for s, f in zip(smiles, fs) if f in formulas]
    rng = np.random.default_rng(0)
    if len(keep) > limit:
        keep = list(rng.choice(keep, limit, replace=False))
    print('EXTERNAL same-formula structures', len(keep), flush=True)
    st = compute_structures(keep, nbits, workers)
    out = {}
    for s, r in st.items():
        if r is not None and r[0] not in known_keys and r[0] not in out:
            out[r[0]] = r[1:]
    return out


def prepare(cfg):
    root = Path(cfg['work'])
    root.mkdir(parents=True, exist_ok=True)
    workers = int(cfg.get('workers', os.cpu_count() or 1))
    nbits, P = cfg['fp_bits'], cfg['max_peaks']
    path = Path(cfg['train_path'])
    pf = pq.ParquetFile(path)
    smiles = pq.read_table(path, columns=['normalized_smiles']).column(0).to_pandas().astype(str)
    if cfg.get('max_rows'):
        smiles = smiles.iloc[:int(cfg['max_rows']) + 8192]
    smiles = pd.unique(smiles)
    print('UNIQUE SMILES', len(smiles), flush=True)
    cache = compute_structures(smiles, nbits, workers)

    molecules, rows, seen, reject = {}, [], set(), collections.Counter()
    px = open(root / 'peaks.bin', 'wb')
    mx = open(root / 'metadata.bin', 'wb')
    cols = ['normalized_smiles', 'ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz', 'adduct',
            'ionization_mode', 'collision_energy_ev', 'ingest_lib', 'instrument_type']
    total = 0
    limit = int(cfg.get('max_rows') or 0)
    try:
        for b in pf.iter_batches(batch_size=8192, columns=cols):
            frame = b.to_pandas()
            for r in frame.itertuples(index=False):
                total += 1
                st = cache.get(str(r.normalized_smiles))
                if st is None:
                    reject['invalid_structure'] += 1
                    continue
                key, canonical, formula, mass, fpb = st
                try:
                    prec = float(r.precursor_mz)
                    if not np.isfinite(prec) or prec <= 0:
                        reject['invalid_precursor'] += 1
                        continue
                    pk, length = peaks(r.ms2_mzs, r.ms2_normalized_intensities, prec, P)
                    if length < cfg['min_peaks']:
                        reject['too_few_peaks'] += 1
                        continue
                    mt, ai = metadata(prec, r.adduct, r.ionization_mode, r.collision_energy_ev)
                except (ValueError, TypeError, OverflowError):
                    reject['invalid_spectrum'] += 1
                    continue
                digest = hashlib.sha256(key.encode() + pk.tobytes() + mt.tobytes() + bytes([ai])).digest()
                if digest in seen:
                    reject['duplicate_model_input'] += 1
                    continue
                seen.add(digest)
                molecules.setdefault(key, (canonical, formula, mass, fpb))
                pk.astype('<f4').tofile(px)
                mt.astype('<f4').tofile(mx)
                lib = str(r.ingest_lib)
                tims = lib in TIMS_LIBS or 'tims' in str(r.instrument_type).lower()
                rows.append((key, length, ai, lib, bool(tims)))
            print('ROWS', total, 'accepted', len(rows), flush=True)
            if limit and total >= limit:
                break
    finally:
        px.close()
        mx.close()

    spec = pd.DataFrame(rows, columns=['key', 'length', 'adduct_id', 'lib', 'is_tims'])
    spec['source'] = 0
    keys = sorted(molecules)
    # 与原 kit 相同的验证划分规则
    comp = keys
    order = sorted(comp, key=lambda k: hashlib.sha256((str(cfg['seed']) + k).encode()).hexdigest())
    nv = max(2, int(len(comp) * cfg['val_fraction']))
    holdout = set(order[:nv])

    neg = {}
    if cfg.get('external_negative_paths'):
        formulas = {molecules[k][1] for k in keys}
        neg = external_negatives(cfg['external_negative_paths'], formulas, set(keys), nbits, workers,
                                 int(cfg.get('external_negative_limit', 300000)))
    all_keys = keys + sorted(neg)
    lookup = {k: i for i, k in enumerate(all_keys)}
    src = {**molecules, **neg}
    mol = pd.DataFrame([(k, *src[k][:3]) for k in all_keys], columns=['key', 'smiles', 'formula', 'mass'])
    mol['split'] = ['validation' if k in holdout else ('train' if k in molecules else 'negative_only') for k in all_keys]
    fps = np.stack([src[k][3] for k in all_keys])                      # packbits, (n_mol, nbits/8)
    np.save(root / 'fingerprints_packed.npy', fps)
    spec['mol_idx'] = spec.key.map(lookup)
    spec['split'] = spec.key.map(dict(zip(mol.key, mol.split)))
    g = spec.groupby('mol_idx')
    mol['n_spectra'] = g.size().reindex(range(len(mol))).fillna(0).astype(int).values
    mol['has_tims'] = g.is_tims.any().reindex(range(len(mol))).fillna(False).values
    mol['only_synthetic'] = g.lib.agg(lambda s: set(s) <= SYNTHETIC_LIBS).reindex(range(len(mol))).fillna(False).values
    mol.to_parquet(root / 'molecules.parquet', index=False)
    spec.to_parquet(root / 'spectra.parquet', index=False)
    report = dict(input_rows=total, spectra=len(spec), molecules=len(molecules), negative_only=len(neg),
                  validation_identities=len(holdout), rejected=dict(reject),
                  tims_spectra=int(spec.is_tims.sum()), only_synthetic_molecules=int(mol.only_synthetic.sum()),
                  peak_dtype='float32', peak_columns=PEAK_COLUMNS,
                  identity='stereo-stripped tautomer-canonical InChIKey14')
    (root / 'data_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    import sys
    prepare(json.loads(Path(sys.argv[1]).read_text()))
