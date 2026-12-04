"""scorer_v2 特征（训练与推理共用，接口与公开 kit 完全一致）。

派生自 sanpier/casmi-spectrum-model-v1 (Apache-2.0) 的 features.py。
与原版的唯一区别在 peaks()：

    原版: [m/z/1000, sqrt(I), log(1+100I)/log101, (prec-m/z)/1000]，训练时以 float16 落盘
          -> 量化步长：m/z 250–500 为 0.24 Da，500–1000 为 0.49 Da，≥1000 为 0.98 Da，质量亏损(mass defect)信息被抹掉
    v2  : [m/z (Da), sqrt(I), log(1+100I)/log101, prec-m/z (Da)]，float32
          -> float32 在 1000 Da 处的精度约 6e-5 Da，远小于 timsTOF 的 ~5 ppm 误差

缩放/编码全部移到 model.py 里做（legacy 模式会自己除以 1000，以便复现原版做对照实验）。
metadata() 只扩充了加合物表（见 ADDUCTS 注释）；structure() 与原版逐字一致——它决定候选指纹，必须和推理端一致。
"""
import ast, json
import numpy as np

# 前 10 个与原 kit 相同；原 kit 漏掉了测试集 10 种加合物中的 4 种（测试集写法 [M-H2O+H]+ /
# [M+CH2O2-H]- 不在它的表里，[M-2H2O+H]+ / [M-H2O-H]- 完全没有），它们都落到 index 0「未知」。
# v2 把测试集 10 种全部给独立 embedding，旧写法做同义映射。
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+K]+', '[M+NH4]+', '[M+Cl]-', '[M+FA-H]-', '[M+H-H2O]+', '[M+2H]2+', '[M-2H]2-',
           '[M-2H2O+H]+', '[M-H2O-H]-']
N_ADDUCT_EMB = len(ADDUCTS) + 1  # +1: index 0 = 未知
_ALIAS = {'[M+CH2O2-H]-': '[M+FA-H]-', '[M+HCOO]-': '[M+FA-H]-', '[M-H+CH2O2]-': '[M+FA-H]-',
          '[M-H2O+H]+': '[M+H-H2O]+', '[M+H-2H2O]+': '[M-2H2O+H]+', '[M-H-H2O]-': '[M-H2O-H]-'}

PEAK_COLUMNS = 4  # mz, sqrt_it, log_it, neutral_loss


def array_value(x):
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except (ValueError, TypeError):
            try:
                x = ast.literal_eval(x)
            except (ValueError, SyntaxError):
                x = x.replace(',', ' ').split()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def peaks(mzs, intensities, precursor, max_peaks=96):
    """返回 ((max_peaks, 4) float32, 有效峰数)。峰按强度取 top-k，再按 m/z 升序。"""
    mz, it = array_value(mzs), array_value(intensities)
    if len(mz) != len(it):
        raise ValueError('Peak and intensity lengths differ')
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if not len(mz):
        raise ValueError('No valid peaks')
    ix = np.argsort(-it, kind='stable')[:max_peaks]
    ix = ix[np.argsort(mz[ix], kind='stable')]
    mz, it = mz[ix], it[ix]
    it = it / it.max()
    out = np.zeros((max_peaks, PEAK_COLUMNS), np.float32)
    # 中性丢失用 float64 先算再转 float32，避免两个大数相减的精度损失
    out[:len(mz)] = np.stack([mz, np.sqrt(it), np.log1p(100 * it) / np.log(101), float(precursor) - mz], 1)
    return out, len(mz)


def metadata(precursor, adduct, mode, ce):
    try:
        a = array_value(ce)
        a = a[np.isfinite(a)]
        ev = float(a.mean()) if len(a) else 0.
        known = float(len(a) > 0)
    except (ValueError, TypeError):
        ev, known = 0., 0.
    mode = str(mode).lower()
    pol = 1. if mode in ('positive', 'pos', '1', '+') else -1. if mode in ('negative', 'neg', '-1', '-') else (
        1. if str(adduct).endswith('+') else -1. if str(adduct).endswith('-') else 0.)
    adduct = _ALIAS.get(adduct, adduct)
    return (np.array([float(precursor) / 1000, np.clip(ev, 0, 500) / 100, known, pol], np.float32),
            ADDUCTS.index(adduct) + 1 if adduct in ADDUCTS else 0)


def structure(smiles, nbits=2048):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError('Invalid structure')
    Chem.RemoveStereochemistry(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    key = Chem.MolToInchiKey(mol)[:14]
    if not key:
        raise ValueError('No InChIKey')
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits).GetFingerprintAsNumPy(mol)
    return key, Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol), rdMolDescriptors.CalcExactMolWt(mol), fp
