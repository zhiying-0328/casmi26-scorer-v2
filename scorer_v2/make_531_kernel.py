"""从 sanpier 的 0.531 公开 notebook 生成两个可推送的 kernel 目录。

    fork      原样复刻（代码 cell 一字不改），只改 kernel id / 设为私有。预期公开榜 0.531。
    msv2veto  原样 + 在 "NEURAL RANK-1 SWAP" cell 之后插入 c2_msv2_veto.py：
              我们的 msv2 模型当第 5 个评委，不同意的交换撤回（只会撤回，不会新增交换）。

用法:
    python scorer_v2/make_531_kernel.py --user 你的kaggle用户名
    -> scorer_v2/kaggle_kernels/c531_fork/  和  scorer_v2/kaggle_kernels/c531_msv2veto/

原 notebook 版权属于 sanpier，不放进仓库；本脚本按需用 kaggle CLI 拉取到 kaggle_kernels/src0531/。
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'kaggle_kernels' / 'src0531'
UPSTREAM = 'sanpier/casmi26-lb-0-531-neural-rank-1-swap'
SWAP_MARK = 'NEURAL RANK-1 SWAP on the 0.527'


def _src(c):
    return ''.join(c['source']) if isinstance(c['source'], list) else c['source']


def ensure_upstream():
    if (SRC / 'kernel-metadata.json').exists():
        return
    SRC.mkdir(parents=True, exist_ok=True)
    print('pulling', UPSTREAM, '->', SRC)
    kaggle = shutil.which('kaggle') or str(HERE.parent / '.venv' / 'Scripts' / 'kaggle.exe')
    subprocess.run([kaggle, 'kernels', 'pull', UPSTREAM, '-p', str(SRC), '-m'], check=True)


def write(variant, nb, meta, user, title):
    out = HERE / 'kaggle_kernels' / f'c531_{variant}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'notebook.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
    m = dict(meta, id=f'{user}/{title}', title=title, code_file='notebook.ipynb', is_private=True)
    m.pop('id_no', None)
    (out / 'kernel-metadata.json').write_text(json.dumps(m, indent=1), encoding='utf-8')
    print('wrote', out, '| kernel id:', m['id'])


def main(user, bundle):
    ensure_upstream()
    meta = json.loads((SRC / 'kernel-metadata.json').read_text(encoding='utf-8'))
    nb = json.loads((SRC / meta['code_file']).read_text(encoding='utf-8'))
    code = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code']
    assert len(code) == 40, f'{len(code)} code cells (0.531 has 40) -- upstream changed'
    swap = [i for i in code if SWAP_MARK in _src(nb['cells'][i])]
    assert len(swap) == 1, f'found {len(swap)} swap cells'

    write('fork', nb, meta, user, 'casmi26-0531-fork')

    veto = (HERE / 'c2_msv2_veto.py').read_text(encoding='utf-8')
    cell = dict(cell_type='code', execution_count=None, metadata={}, outputs=[], source=veto)
    nb2 = dict(nb, cells=nb['cells'][:swap[0] + 1] + [cell] + nb['cells'][swap[0] + 1:])
    meta2 = dict(meta, dataset_sources=meta['dataset_sources'] + ([bundle] if bundle not in meta['dataset_sources'] else []))
    write('msv2veto', nb2, meta2, user, 'casmi26-0531-msv2veto')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--user', default='zhiying328', help='推送 notebook 用的 Kaggle 用户名')
    ap.add_argument('--bundle', default='zhiying328/casmi26-msv2-bundle', help='msv2 模型所在的 Kaggle 数据集')
    a = ap.parse_args()
    main(a.user, a.bundle)
