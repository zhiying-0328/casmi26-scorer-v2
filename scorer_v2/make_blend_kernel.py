"""把 integrate_into_0512.py 自动插进 0.512 公开 notebook，生成可推送的 kernel 目录。

用法:
    python scorer_v2/make_blend_kernel.py --weight 0.33 --user 你的kaggle用户名
    -> scorer_v2/kaggle_kernels/blend_w033/   （notebook.ipynb + kernel-metadata.json）

原 notebook 不放进仓库（作者是 ishankarnick，版权不属于我们）。本脚本在需要时用 kaggle CLI 自动拉取到
scorer_v2/kaggle_kernels/blend0512/。
"""
import argparse
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'kaggle_kernels' / 'blend0512'
UPSTREAM = 'ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence'
MARK = '# ── Stage 3: Consensus & Candidate Selection'


def ensure_upstream():
    if (SRC / 'kernel-metadata.json').exists():
        return
    SRC.mkdir(parents=True, exist_ok=True)
    print('pulling', UPSTREAM, '->', SRC)
    subprocess.run(['kaggle', 'kernels', 'pull', UPSTREAM, '-p', str(SRC), '-m'], check=True)


def main(weight, user, bundle_dataset):
    ensure_upstream()
    meta = json.loads((SRC / 'kernel-metadata.json').read_text(encoding='utf-8'))
    nb = json.loads((SRC / meta['code_file']).read_text(encoding='utf-8'))
    patch = (HERE / 'integrate_into_0512.py').read_text(encoding='utf-8')
    patch = patch.replace('V2_WEIGHT = 0.33', f'V2_WEIGHT = {weight}')
    hit = 0
    for c in nb['cells']:
        src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
        if c['cell_type'] == 'code' and 'PUB_BUNDLE = BUNDLE' in src and MARK in src:
            assert 'MSV2_BUNDLE' not in src, '已经打过补丁'
            c['source'] = src.replace(MARK, patch + '\n' + MARK, 1)
            hit += 1
    assert hit == 1, f'找到 {hit} 个插入点（应为 1）——上游 notebook 可能更新了结构'
    tag = f'w{int(round(weight * 100)):03d}'
    out = HERE / 'kaggle_kernels' / f'blend_{tag}'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'notebook.ipynb').write_text(json.dumps(nb, ensure_ascii=False), encoding='utf-8')
    meta.update(id=f'{user}/casmi26-msv2-0512-blend-{tag}', title=f'casmi26-msv2-0512-blend-{tag}',
                code_file='notebook.ipynb', is_private=True)
    meta.pop('id_no', None)
    if bundle_dataset not in meta['dataset_sources']:
        meta['dataset_sources'].append(bundle_dataset)
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    print('wrote', out, '| kernel id:', meta['id'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weight', type=float, default=0.33, help='我们模型在神经分数里的融合权重')
    ap.add_argument('--user', default='zhiying328', help='推送 notebook 用的 Kaggle 用户名')
    ap.add_argument('--bundle', default='zhiying328/casmi26-msv2-bundle', help='模型所在的 Kaggle 数据集')
    a = ap.parse_args()
    main(a.weight, a.user, a.bundle)
