"""生成 Kaggle 训练 notebook：把 scorer_v2 的源码嵌进 ipynb，上传一个文件即可运行。
用法:  python scorer_v2/build_notebooks.py   ->  scorer_v2/kaggle_train_scorer_v2.ipynb
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ['features.py', 'model.py', 'prepare.py', 'train.py', 'configs.py']


def md(text):
    return dict(cell_type='markdown', metadata={}, source=text)


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text)


cells = [md("""# CASMI26 · scorer_v2 训练（队伍 baobaoba）

谱 Transformer + 分子指纹 MLP 的对比学习打分器。相对公开 kit (sanpier/casmi-spectrum-model-v1, Apache-2.0) 的改动：
1. **float32 峰数据 + 多尺度正弦质量编码**（周期 2000 Da → 0.008 Da），原版 float16 + 最短 3.9 Da 周期看不到质量亏损
2. **峰对质量差注意力偏置**（中性丢失关系直接进注意力）
3. **领域针对性**：timsTOF 谱优先采样、合成库降权、ppm 抖动、峰丢弃；测试集 10 种加合物全部有独立 embedding
4. 按**天然产物子集**的验证 MRR 选模型

**需要挂载**：比赛数据；`metric/rdkit-2026-3-3-wheel`。**加速器**：GPU（T4 / P100）。

`MODE='ablation'`：4 组消融 × 约 1 h（报告用的表格）；`MODE='final'`：训练最终模型（约 8 h），输出 `/kaggle/working/msv2_bundle`，
之后用 *New Dataset → from notebook output* 存成数据集 **casmi26-msv2-bundle**（名字里不要含 `scorer-v2-model`，会被 0.512 管线误识别）。""")]

setup = ["import subprocess, sys, json, time, shutil\nfrom pathlib import Path\n",
         "try:\n    from rdkit import rdBase\n    assert rdBase.rdkitVersion == '2026.03.3'\nexcept (ImportError, AssertionError):\n"
         "    wh = sorted(Path('/kaggle/input').rglob('rdkit-2026.3.3*.whl')) or sorted(Path('/kaggle/input').rglob('rdkit-*.whl'))\n"
         "    assert wh, '请挂载 metric/rdkit-2026-3-3-wheel'\n"
         "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--find-links', str(wh[0].parent), 'rdkit==2026.03.3'], check=True)\n"
         "from rdkit import rdBase\nassert rdBase.rdkitVersion == '2026.03.3', f'rdkit {rdBase.rdkitVersion}: 请 Restart 后重跑本 cell'\nprint('rdkit', rdBase.rdkitVersion)\n\n",
         "SRC = Path('/kaggle/working/scorer_v2_src'); SRC.mkdir(parents=True, exist_ok=True)\nFILES = {}\n"]
for name in SOURCES:
    setup.append(f"FILES[{name!r}] = {(HERE / name).read_text(encoding='utf-8')!r}\n")
setup.append("for n, t in FILES.items():\n    (SRC / n).write_text(t, encoding='utf-8')\nsys.path.insert(0, str(SRC))\nprint('sources ->', SRC, sorted(FILES))\n")
cells.append(code(''.join(setup)))

cells.append(code("""MODE = '__MODE__'          # 'prep'(CPU, 只做预处理) / 'smoke' / 'ablation' / 'final'
TRAIN = str(next(Path('/kaggle/input').rglob('train.parquet')))
# GPU 任务优先读 prep notebook 的输出（挂为 kernel input），省掉约 1 小时 GPU 时间
_cached = [p.parent for p in Path('/kaggle/input').rglob('data_audit.json') if (p.parent / 'peaks.bin').exists()]
if MODE == 'prep':
    WORK = '/kaggle/working/msv2_cache'
elif MODE == 'smoke':
    WORK = '/tmp/smoke_cache'
else:
    WORK = str(_cached[0]) if _cached else '/tmp/scorer_v2_cache'
print('train:', TRAIN, '| work:', WORK)
import configs, prepare, train
import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
"""))

cells.append(code("""# 1) 预处理（CPU 约 30–60 分钟，主要是 27 万个结构的互变异构规范化）
t0 = time.time()
if not (Path(WORK) / 'data_audit.json').exists():
    prepare.prepare({**configs.FINAL, 'train_path': TRAIN, 'work': WORK, 'max_rows': 60000 if MODE == 'smoke' else 0})
print(json.loads((Path(WORK) / 'data_audit.json').read_text()))
print(f'prepare {time.time()-t0:.0f}s')
"""))

cells.append(code("""# 2) 训练
rows = []
data = train.Data({**configs.FINAL, 'work': WORK})
if MODE == 'smoke':
    cfg = {**configs.ABLATIONS['A3_domain'], 'epochs': 2, 'steps_per_epoch': 150, 'warmup_steps': 50,
           'max_validation_molecules': 200, 'train_path': TRAIN, 'work': WORK, 'require_gpu': False}
    for enc in ('legacy', 'multiscale'):
        t1 = time.time()
        res = train.run({**cfg, 'mz_encoding': enc, 'pair_bias': enc != 'legacy', 'output': f'/kaggle/working/smoke_{enc}'}, data=data)
        print('SMOKE', enc, f'{time.time()-t1:.0f}s', json.dumps(res['best_record']), flush=True)
elif MODE == 'ablation':
    for name, cfg in configs.ABLATIONS.items():
        out = Path('/kaggle/working/ablation') / name
        res = train.run({**cfg, 'train_path': TRAIN, 'work': WORK, 'output': str(out)}, data=data)
        rows.append({'run': name, 'best_epoch': res['best_epoch'], **{k: v for k, v in (res['best_record'] or {}).items()
                     if k.startswith('mrr') or k == 'top1'}})
        for p in out.glob('*.pt'):
            if p.name != 'final_model.pt':
                p.unlink()                # 节省输出空间
        import pandas as pd
        pd.DataFrame(rows).to_csv('/kaggle/working/ablation_results.csv', index=False)
        print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
else:
    out = Path('/kaggle/working/msv2_bundle')
    res = train.run({**configs.FINAL, 'train_path': TRAIN, 'work': WORK, 'output': str(out)}, data=data)
    for p in out.glob('*.pt'):
        if p.name != 'final_model.pt':
            p.unlink()
    print(sorted(x.name for x in out.iterdir()))
"""))

cells.append(code("""# 3) 训练曲线（报告用）
import matplotlib.pyplot as plt, pandas as pd
hs = sorted(Path('/kaggle/working').rglob('training_history.json'))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for h in hs:
    d = pd.DataFrame(json.loads(h.read_text()))
    ax[0].plot(d.epoch, d.loss, label=h.parent.name); ax[1].plot(d.epoch, d.mrr_np, label=h.parent.name)
ax[0].set_title('train loss'); ax[1].set_title('validation MRR@25 (natural-product subset)')
for a in ax: a.set_xlabel('epoch'); a.legend()
plt.tight_layout(); plt.savefig('/kaggle/working/curves.png', dpi=120); plt.show()
"""))

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                     language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
import copy, sys
TITLES = {'prep': 'casmi26-msv2-prep', 'smoke': 'casmi26-msv2-smoke-cpu', 'ablation': 'casmi26-msv2-ablation', 'final': 'casmi26-msv2-final2'}
for mode in ('ablation', 'final', 'smoke', 'prep'):
    nbm = copy.deepcopy(nb)
    if mode == 'prep':
        nbm['cells'] = nbm['cells'][:4]      # 只到预处理为止
    for c in nbm['cells']:
        c['source'] = c['source'].replace('__MODE__', mode)
    text = json.dumps(nbm, ensure_ascii=False, indent=1)
    if mode == 'ablation':
        (HERE / 'kaggle_train_scorer_v2.ipynb').write_text(text.replace("MODE = 'ablation'", "MODE = 'ablation'"), encoding='utf-8')
    kdir = HERE / 'kaggle_kernels' / mode
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / 'notebook.ipynb').write_text(text, encoding='utf-8')
    user = sys.argv[1] if len(sys.argv) > 1 else 'zhiying328'
    meta = dict(id=f'{user}/{TITLES[mode]}', title=TITLES[mode], code_file='notebook.ipynb', language='python',
                kernel_type='notebook', is_private=True, enable_gpu=mode not in ('smoke', 'prep'), enable_tpu=False, enable_internet=False,
                dataset_sources=['metric/rdkit-2026-3-3-wheel'],
                competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'], kernel_sources=[], model_sources=[])
    if mode in ('ablation', 'final'):
        meta['machine_shape'] = 'NvidiaTeslaT4'
        meta['kernel_sources'] = [f'{user}/casmi26-msv2-prep']
    (kdir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print('wrote', kdir)
