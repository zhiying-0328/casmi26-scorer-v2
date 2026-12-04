"""scorer_v2 网络：谱 Transformer + 分子指纹 MLP 的双塔对比模型。

派生自 sanpier/casmi-spectrum-model-v1 (Apache-2.0) 的 model.py，推理接口不变：
    encode_spectra(x, lengths, meta, adduct) -> (单位向量 z_spec, 指纹 logits)
    encode_molecules(fp_bits)               -> 单位向量 z_mol
所以 0.512 管线里的 neural_scores.py 可以原样调用。

相对原版的改动（全部由 cfg 开关控制，便于做消融）：

1. mz_encoding='multiscale'  多尺度正弦质量编码
   原版：sin/cos(2^k·π·m/1000), k=0..9  -> 最短周期 2000/512 ≈ 3.9 Da，看不到质量亏损
   v2  ：低频部分 周期 2000 Da → 1 Da 对数均匀（作用于整个 m）
         高频部分 sin/cos(2π·n·frac(m))，n=1..128 -> 周期 1 Da → 0.0078 Da
         其中 frac(m)=m-floor(m) 在 float32 下是精确的，且对整数 n 有
         sin(2π·n·m) = sin(2π·n·frac(m))，避免了 2π·128·1000 这种大相位的浮点误差。
   依据：Voronov et al. 2022 (arXiv:2207.02980)；DreaMS (Bushuiev et al. 2025)；Tancik et al. 2020。

2. pair_bias=True  峰对质量差注意力偏置
   对每对峰 (i,j) 计算 Δm=|m_i-m_j|，同样做多尺度编码后经小 MLP 映射为每个注意力头的偏置，
   加到 attention logits 上。两峰相差 H2O / CO / 己糖(162.053) 等中性丢失时，模型可以直接"看见"。
   思路类似 Graphormer 的边偏置、MIST 的子分子式差。

3. 加合物 embedding 覆盖测试集全部 10 种加合物（见 features.py）。
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

HIGH_N = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


class MassEncoder(nn.Module):
    """质量值(Da) -> 多尺度正弦特征。"""

    def __init__(self, n_low=16, p_max=2000., p_min=1., high_n=HIGH_N):
        super().__init__()
        periods = torch.logspace(math.log10(p_max), math.log10(p_min), n_low)
        self.register_buffer('w_low', 2 * math.pi / periods)
        self.register_buffer('w_high', 2 * math.pi * torch.tensor(high_n, dtype=torch.float32))
        self.dim = 2 * n_low + 2 * len(high_n) + 1

    def forward(self, m):
        m = m.float()
        frac = m - torch.floor(m)
        a = m.unsqueeze(-1) * self.w_low
        b = frac.unsqueeze(-1) * self.w_high
        return torch.cat([a.sin(), a.cos(), b.sin(), b.cos(), (m / 1000).unsqueeze(-1)], -1)


class Block(nn.Module):
    """Pre-norm Transformer 层（与 nn.TransformerEncoderLayer(norm_first=True, relu) 数学等价），
    额外支持加性注意力偏置 bias: (B, H, L, L)。"""

    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, x, bias):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                           dropout_p=self.p if self.training else 0.)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.n2(x)))


class SpectrumCandidateModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg['width']
        self.cfg = cfg
        self.mode = cfg.get('mz_encoding', 'multiscale')
        self.use_pair = bool(cfg.get('pair_bias', False))
        if self.mode == 'legacy':
            self.register_buffer('freq', 2. ** torch.arange(10).float())
            self.peak = nn.Linear(44, d)
        else:
            self.menc = MassEncoder(cfg.get('n_low_freq', 16))
            self.peak = nn.Sequential(nn.Linear(2 + 2 * self.menc.dim, d), nn.GELU(), nn.Linear(d, d))
        if self.use_pair:
            self.penc = MassEncoder(cfg.get('n_low_freq', 16))
            h = cfg.get('pair_hidden', 64)
            self.pair = nn.Sequential(nn.Linear(self.penc.dim, h), nn.GELU(), nn.Linear(h, cfg['heads'] * cfg['layers']))
            nn.init.zeros_(self.pair[-1].weight)
            nn.init.zeros_(self.pair[-1].bias)  # 初始为 0：训练开始时与无偏置模型完全一致
        self.meta = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.adduct = nn.Embedding(cfg.get('n_adducts', 13), d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, cfg['heads'], cfg['dropout']) for _ in range(cfg['layers'])])
        self.norm = nn.LayerNorm(d)
        self.spec_projection = nn.Linear(d, cfg['embedding'])
        self.fp_head = nn.Linear(d, cfg['fp_bits'])
        mh = cfg.get('mol_hidden', 512)
        layers = [nn.Linear(cfg['fp_bits'], mh), nn.GELU(), nn.Dropout(cfg['dropout'])]
        for _ in range(cfg.get('mol_layers', 1) - 1):
            layers += [nn.Linear(mh, mh), nn.GELU(), nn.Dropout(cfg['dropout'])]
        self.molecule = nn.Sequential(*layers, nn.Linear(mh, cfg['embedding']))

    def tokens(self, x):
        mz, nl = x[:, :, 0], x[:, :, 3]
        if self.mode == 'legacy':
            # 复现原 kit：输入缩放到 /1000 且量化为 float16（原 kit 的训练数据就是这样落盘的）
            xs = torch.stack([mz / 1000, x[:, :, 1], x[:, :, 2], nl / 1000], -1)
            if self.cfg.get('legacy_fp16_inputs', True):
                xs = xs.half().float()
            a = xs[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
            return self.peak(torch.cat([xs, a.sin().flatten(2), a.cos().flatten(2)], -1))
        return self.peak(torch.cat([x[:, :, 1:3], self.menc(mz), self.menc(nl)], -1))

    def encode_spectra(self, x, lengths, meta, adduct):
        x = x.float()
        B, P, _ = x.shape
        L = P + 1
        tok = self.tokens(x)
        cls = self.cls.expand(B, -1, -1) + self.meta(meta.float())[:, None] + self.adduct(adduct)[:, None]
        h = torch.cat([cls, tok], 1)
        pad = torch.arange(L, device=x.device)[None] > lengths[:, None]           # (B, L) True = padding
        base = torch.zeros(B, 1, L, L, device=x.device).masked_fill(pad[:, None, None, :], float('-inf'))
        if self.use_pair:
            mz = x[:, :, 0]
            dm = (mz[:, :, None] - mz[:, None, :]).abs()                           # (B, P, P)
            pb = self.pair(self.penc(dm))                                          # (B, P, P, H*layers)
            pb = F.pad(pb.permute(0, 3, 1, 2), (1, 0, 1, 0))                       # CLS 行/列偏置为 0
            pb = pb.view(B, len(self.blocks), self.cfg['heads'], L, L)
        for i, blk in enumerate(self.blocks):
            bias = base + pb[:, i] if self.use_pair else base.expand(-1, self.cfg['heads'], -1, -1)
            h = blk(h, bias)
        h = self.norm(h[:, 0])
        return F.normalize(self.spec_projection(h), dim=-1), self.fp_head(h)

    def encode_molecules(self, fp):
        return F.normalize(self.molecule(fp.float()), dim=-1)
