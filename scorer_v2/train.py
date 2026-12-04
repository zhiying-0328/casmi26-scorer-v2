"""scorer_v2 训练。派生自 sanpier/casmi-spectrum-model-v1 (Apache-2.0) 的 train.py。

目标函数与原版相同：
    L = InfoNCE(谱 vs [batch 内正例 + 每个样本 K 个困难负例], 温度 T) + λ · BCE(指纹预测, Morgan 指纹)
困难负例 = 同分子式异构体优先，其次是质量最接近的结构 —— 正对应测试时「同质量候选列表内排序」。

相对原版的训练改动（cfg 开关）：
  * 训练量：原版 16 epoch × 500 step 在日志里明显没收敛（验证 MRR 每个 epoch 仍在涨）
  * warmup + 余弦学习率
  * tims_prob：分子有 timsTOF 谱时，以该概率优先抽 timsTOF 谱（测试集全是 timsTOF）
  * synthetic_weight：只出现在 enveda-180（合成类药库）里的分子的采样权重（测试集是天然产物）
  * 增强：峰随机丢弃、强度抖动、整体 ppm 质量平移（模拟仪器质量误差）
  * 验证分层：全体 / 天然产物子集 / 只用 timsTOF 谱做查询；按 select_metric 选最优 epoch
"""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from model import SpectrumCandidateModel


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def hard_pools(mol, query_ids, allowed, count, seed=0):
    """每个分子的困难负例池：同分子式（随机取，最多 count 个）在前，其余按质量差由近到远补足。"""
    rng = np.random.default_rng(seed)
    allowed = np.asarray(allowed)
    formulas = mol.formula.values
    mass = mol.mass.values
    groups = pd.Series(allowed).groupby(formulas[allowed]).apply(lambda s: s.to_numpy()).to_dict()
    order = allowed[np.argsort(mass[allowed], kind='stable')]
    msorted = mass[order]
    pools = {}
    for i in query_ids:
        i = int(i)
        same = groups.get(formulas[i], np.empty(0, np.int64))
        same = same[same != i]
        if len(same) > count:
            same = rng.choice(same, count, replace=False)
        pos = int(np.searchsorted(msorted, mass[i]))
        near = order[max(0, pos - count):pos + count + 1]
        near = near[near != i]
        near = near[np.argsort(np.abs(mass[near] - mass[i]), kind='stable')]
        cand = np.concatenate([same, near])
        _, first = np.unique(cand, return_index=True)
        pools[i] = cand[np.sort(first)][:count].astype(np.int64)
    return pools


class Data:
    def __init__(self, cfg):
        root = Path(cfg['work'])
        self.cfg = cfg
        self.mol = pd.read_parquet(root / 'molecules.parquet')
        self.spec = pd.read_parquet(root / 'spectra.parquet')
        n, P = len(self.spec), cfg['max_peaks']
        self.x = np.memmap(root / 'peaks.bin', mode='r', dtype='<f4', shape=(n, P, 4))
        self.meta = np.memmap(root / 'metadata.bin', mode='r', dtype='<f4', shape=(n, 4))
        self.fp_packed = np.load(root / 'fingerprints_packed.npy')
        self.lengths = self.spec.length.values
        self.adduct = self.spec.adduct_id.values
        order = np.argsort(self.spec.mol_idx.values, kind='stable')
        mi = self.spec.mol_idx.values[order]
        starts = np.searchsorted(mi, np.arange(len(self.mol)))
        ends = np.searchsorted(mi, np.arange(len(self.mol)), side='right')
        tims = self.spec.is_tims.values
        self.by_mol = {i: order[s:e] for i, (s, e) in enumerate(zip(starts, ends)) if e > s}
        self.tims_by_mol = {i: r[tims[r]] for i, r in self.by_mol.items() if tims[r].any()}
        split = self.mol.split.values
        self.train = np.where(split == 'train')[0]
        self.val = np.where(split == 'validation')[0]
        self.neg_only = np.where(split == 'negative_only')[0]
        self.with_spectra = np.array(sorted(self.by_mol))
        assert not set(self.train) & set(self.val)

    def fp(self, ids):
        return np.unpackbits(self.fp_packed[np.asarray(ids)], axis=1)[:, :self.cfg['fp_bits']]

    def batch(self, rows, device, augment=False, rng=None):
        x = np.array(self.x[rows], dtype=np.float32)
        lengths = self.lengths[rows].copy()
        if augment and self.cfg.get('peak_dropout', 0) > 0:
            pdrop, mn = self.cfg['peak_dropout'], self.cfg['min_peaks']
            for r in range(len(x)):
                n = lengths[r]
                keep = rng.random(n) >= pdrop
                if keep.sum() < mn:
                    continue
                kept = x[r, :n][keep]
                x[r] = 0
                x[r, :len(kept)] = kept
                lengths[r] = len(kept)
        meta = np.array(self.meta[rows], dtype=np.float32)
        xt = torch.from_numpy(x).to(device)
        mt = torch.from_numpy(meta).to(device)
        if augment:
            it = (xt[:, :, 1].square() * torch.exp(self.cfg.get('intensity_jitter', .08) * torch.randn_like(xt[:, :, 1]))).clamp_min(0)
            it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            xt[:, :, 1] = it.sqrt()
            xt[:, :, 2] = torch.log1p(100 * it) / math.log(101)
            ppm = self.cfg.get('ppm_jitter', 0.)
            if ppm > 0:
                s = 1 + ppm * 1e-6 * torch.randn(len(xt), 1, device=device)
                xt[:, :, 0] *= s
                xt[:, :, 3] *= s
                mt[:, 0] *= s[:, 0]
            pad = torch.arange(xt.shape[1], device=device)[None] >= torch.as_tensor(lengths, device=device)[:, None]
            xt[pad] = 0
        return (xt, torch.as_tensor(lengths, device=device, dtype=torch.long), mt,
                torch.as_tensor(self.adduct[rows], device=device, dtype=torch.long))


def validation_sets(data, cfg):
    """固定的诊断检索任务：真值 + (val_candidates-1) 个同分子式/近质量的已知结构。
    验证分子：天然产物分子与纯合成分子各取至多 max_validation_molecules/2 个（确定性抽样）。"""
    val = data.val
    syn = data.mol.only_synthetic.values[val]
    rng = np.random.default_rng(cfg['seed'])
    half = cfg['max_validation_molecules'] // 2
    pick = np.concatenate([rng.permutation(val[~syn])[:half], rng.permutation(val[syn])[:half]])
    pools = hard_pools(data.mol, pick, data.with_spectra, cfg['val_candidates'] - 1, seed=cfg['seed'])
    return {int(i): np.r_[i, pools[int(i)]] for i in pick}


@torch.inference_mode()
def validate(model, data, cands, device, cfg):
    model.eval()
    rows = []
    formulas = data.mol.formula.values
    for i, ids in cands.items():
        sr = data.by_mol[i]
        fp = torch.as_tensor(data.fp(ids), device=device, dtype=torch.float32)
        M = model.encode_molecules(fp)
        z, p = model.encode_spectra(*data.batch(sr[:64], device))
        per = (z @ M.T) / cfg['temperature'] + cfg['fp_score_weight'] * (p @ fp.T) / cfg['fp_bits']   # (n_spec, n_cand)
        tims = data.spec.is_tims.values[sr[:64]]
        rec = dict(key=data.mol.key.iloc[i], spectra=len(sr), candidate_count=len(ids),
                   same_formula_decoys=int(np.sum(formulas[ids[1:]] == formulas[i])),
                   natural=not bool(data.mol.only_synthetic.iloc[i]))
        for tag, sel in (('all', np.ones(len(tims), bool)), ('tims', tims)):
            if not sel.any():
                rec[f'rank_{tag}'] = np.nan
                continue
            s = per[torch.as_tensor(sel, device=device)].mean(0).cpu().numpy()
            rec[f'rank_{tag}'] = 1 + int(np.sum(s[1:] >= s[0]))        # 悲观并列：真值必须严格最高
        rows.append(rec)
    fr = pd.DataFrame(rows)

    def mrr(r):
        r = r.dropna()
        return float(np.where(r <= 25, 1 / r, 0).mean()) if len(r) else float('nan')

    m = dict(mrr=mrr(fr.rank_all), top1=float((fr.rank_all == 1).mean()),
             mrr_np=mrr(fr.rank_all[fr.natural]), mrr_syn=mrr(fr.rank_all[~fr.natural]),
             mrr_tims_query=mrr(fr.rank_tims), n_tims_query=int(fr.rank_tims.notna().sum()),
             mrr_isomer=mrr(fr.rank_all[fr.same_formula_decoys > 0]))
    return m, fr


def lr_at(step, total, cfg):
    w = cfg.get('warmup_steps', 1000)
    if step < w:
        return cfg['lr'] * (step + 1) / w
    t = (step - w) / max(1, total - w)
    return cfg['lr'] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1., t))))


def train_stage(data, cfg, out, device, deadline=None, refit=False, epochs=None):
    seed_all(cfg['seed'] + int(refit))
    rng = np.random.default_rng(cfg['seed'] + int(refit))
    ids = np.concatenate([data.train, data.val]) if refit else data.train
    allowed = np.concatenate([ids, data.neg_only])
    pools = hard_pools(data.mol, ids, allowed, cfg['negative_pool'], seed=cfg['seed'])
    w = np.where(data.mol.only_synthetic.values[ids], cfg.get('synthetic_weight', 1.), 1.)
    w = w / w.sum()
    model = SpectrumCandidateModel(cfg).to(device)
    print('PARAMS', sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    counts = np.zeros(cfg['fp_bits'])
    for st in range(0, len(ids), 8192):
        counts += data.fp(ids[st:st + 8192]).sum(0)
    pos_weight = torch.tensor(np.clip((len(ids) - counts) / (counts + 1), 1, 20), device=device, dtype=torch.float32)
    cands = None if refit else validation_sets(data, cfg)
    max_epochs = epochs or cfg['epochs']
    total = max_epochs * cfg['steps_per_epoch']
    best, best_epoch, bad, history, stopped, step = -1., 0, 0, [], False, 0
    K, B, T = cfg['hard_negatives'], cfg['batch_size'], cfg['temperature']
    tp = cfg.get('tims_prob', 0.)
    for ep in range(1, max_epochs + 1):
        model.train()
        losses, t0 = [], time.monotonic()
        for _ in range(cfg['steps_per_epoch']):
            if deadline is not None and time.monotonic() > deadline:
                stopped = True
                break
            for g in opt.param_groups:
                g['lr'] = lr_at(step, total, cfg)
            step += 1
            bid = rng.choice(ids, min(B, len(ids)), replace=False, p=w)
            sr = np.array([rng.choice(data.tims_by_mol[int(i)]) if (tp > 0 and int(i) in data.tims_by_mol and rng.random() < tp)
                           else rng.choice(data.by_mol[int(i)]) for i in bid])
            neg = np.stack([rng.choice(pools[int(i)], K, replace=len(pools[int(i)]) < K) for i in bid])
            dup = np.isin(neg, bid)
            for r in range(len(neg)):
                _, first = np.unique(neg[r], return_index=True)
                d = np.ones(K, bool)
                d[first] = False
                dup[r] |= d
            fp = torch.as_tensor(data.fp(bid), device=device, dtype=torch.float32)
            negfp = torch.as_tensor(data.fp(neg.reshape(-1)), device=device, dtype=torch.float32)
            batch = data.batch(sr, device, augment=True, rng=rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                z, pred = model.encode_spectra(*batch)
                m = model.encode_molecules(fp)
                nm = model.encode_molecules(negfp).reshape(len(bid), K, -1)
                positive = z @ m.T / T
                negative = torch.einsum('bd,bkd->bk', z, nm) / T
                negative = negative.masked_fill(torch.as_tensor(dup, device=device), float('-inf'))
                retrieval = F.cross_entropy(torch.cat([positive, negative], 1).float(), torch.arange(len(bid), device=device))
                aux = F.binary_cross_entropy_with_logits(pred.float(), fp, pos_weight=pos_weight)
                loss = retrieval + cfg['aux_weight'] * aux
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach()))
        if not losses:
            break
        ck = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, epoch=ep, config=cfg)
        rec = dict(epoch=ep, loss=float(np.mean(losses)), steps=len(losses), lr=lr_at(step, total, cfg),
                   seconds=round(time.monotonic() - t0, 1))
        if refit:
            atomic_save(ck, out / 'final_model.pt')
        else:
            tv = time.monotonic()
            met, fr = validate(model, data, cands, device, cfg)
            rec.update(met, val_seconds=round(time.monotonic() - tv, 1))
            atomic_save(ck, out / 'last_validation_model.pt')
            score = met[cfg.get('select_metric', 'mrr_np')]
            if score > best:
                best, best_epoch, bad = score, ep, 0
                atomic_save(ck, out / 'best_validation_model.pt')
                fr.to_csv(out / 'validation_predictions.csv', index=False)
            else:
                bad += 1
        history.append(rec)
        (out / ('refit_history.json' if refit else 'training_history.json')).write_text(json.dumps(history, indent=2))
        print('REFIT' if refit else 'EPOCH', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if stopped or (not refit and bad >= cfg['patience']):
            break
    del model, opt
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return dict(best_epoch=best_epoch, best_score=best, select_metric=cfg.get('select_metric', 'mrr_np'),
                completed_epochs=len(history), time_budget_exhausted=stopped,
                best_record=next((h for h in history if h['epoch'] == best_epoch), None))


def run(cfg, data=None):
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    assert not list(out.glob('*.pt')), f'{out} 已有 checkpoint，换一个 output 目录'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if cfg.get('require_gpu') and device.type != 'cuda':
        raise RuntimeError('请在 Kaggle 打开 GPU 加速器')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    data = data or Data(cfg)
    res = train_stage(data, cfg, out, device, deadline=time.monotonic() + cfg['hours'] * 3600)
    if cfg.get('refit_full'):
        res['refit'] = train_stage(data, cfg, out, device, refit=True, epochs=res['best_epoch'],
                                   deadline=time.monotonic() + cfg.get('refit_hours', cfg['hours']) * 3600)
    else:
        import shutil
        shutil.copy2(out / 'best_validation_model.pt', out / 'final_model.pt')
    here = Path(__file__).resolve().parent
    for name in ('model.py', 'features.py'):
        (out / name).write_text((here / name).read_text(encoding='utf-8'), encoding='utf-8')
    model_cfg = {k: v for k, v in cfg.items() if k not in ('work', 'output', 'train_path', 'external_negative_paths')}
    (out / 'config.json').write_text(json.dumps(model_cfg, indent=2))
    (out / 'training_result.json').write_text(json.dumps(res, indent=2))
    print('RESULT', json.dumps(res), flush=True)
    return res


if __name__ == '__main__':
    import sys
    run(json.loads(Path(sys.argv[1]).read_text()))
