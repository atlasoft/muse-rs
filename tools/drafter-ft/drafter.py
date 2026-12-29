"""The DFlash-2 drafter of Muse Glimmer 1.5 in PyTorch, as muse-rs runs it (int8 activations in front of
the 4-bit matrices), with the float tensors (conv projections and bases, norms) trainable."""
import os, sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gg import GG

# MUSE_MODELS: where the two model files are (as for muse itself); MUSE_FT: working directory (cache/, ckpt/)
MODELS = os.environ.get('MUSE_MODELS', 'models')
FT = os.environ.get('MUSE_FT', 'drafter-ft')
C = FT + '/cache'
DRAFT = MODELS + '/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
TARGET = MODELS + '/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
N, NFF, HD, NQ, NK, HPG, SWA, GS, EPS, ROPE_BASE = 6656, 19968, 128, 32, 8, 4, 2048, 16, 9.999999747378752e-06, 500000.0
G = N // GS


def rope(pos):
    """[len(pos), 64] cos and sin, as model.rs::rope_table computes them in f32"""
    scale = np.float32(ROPE_BASE) ** np.float32(-2.0 / HD)
    th = np.asarray(pos, np.float32).copy(); c = np.empty((len(th), HD // 2), np.float32); s = np.empty_like(c)
    for j in range(HD // 2):
        c[:, j] = np.cos(th); s[:, j] = np.sin(th); th = (th * scale).astype(np.float32)
    return torch.from_numpy(c), torch.from_numpy(s)


def rms(x, w, eps=EPS):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def q8(x):
    """one scale per vector, 127 levels each side; straight-through gradient"""
    m = x.detach().abs().amax(-1, keepdim=True).clamp_min(1e-20) / 127.0
    return x + (torch.round(x.detach() / m).clamp(-127, 127) * m - x.detach())


def head_norm_rope(y, w, cos, sin):
    """y [..., heads, 128] -> per-head RMS norm with weight w, then RoPE on pairs (t, t + 64); cos/sin [..., 1, 64]"""
    y = rms(y, w)
    a, b = y[..., :64], y[..., 64:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Drafter(nn.Module):
    def __init__(self, dev='cuda', path=DRAFT):
        super().__init__()
        g = GG(path); self.dev = dev
        os.makedirs(C, exist_ok=True)
        t = GG(TARGET)
        for nm in g.order:
            if g.t[nm][1] == 12 and nm.startswith('blk.'): g.q4k_cache(nm, f'{C}/d.{nm}.npy')
        for nm in ('token_embd.weight', 'output.weight'): t.q4k_cache(nm, f'{C}/t.{nm}.npy')
        ld = lambda nm: torch.from_numpy(np.load(f'{C}/d.{nm}.npy', mmap_mode='r')[:]).to(dev)       # float16, frozen
        fp = lambda nm, shape=None: nn.Parameter(torch.from_numpy(g.f32(nm).reshape(shape) if shape else g.f32(nm)).to(dev))
        self.L = 5
        self.fz = {}
        for il in range(self.L):
            for nm in ('attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_up', 'ffn_gate', 'ffn_down'):
                self.fz[f'{il}.{nm}'] = ld(f'blk.{il}.{nm}.weight')
        self.p = nn.ParameterDict()
        for il in range(self.L):
            for nm in ('attn_norm', 'ffn_norm', 'attn_q_norm', 'attn_k_norm'):
                self.p[f'{il}_{nm}'] = fp(f'blk.{il}.{nm}.weight')
            for nm in ('attn', 'ffn'):
                self.p[f'{il}_{nm}_proj'] = fp(f'blk.{il}.{nm}_conv_proj.weight', (4 * G, N))
                self.p[f'{il}_{nm}_base'] = fp(f'blk.{il}.{nm}_conv_base', (4, N))             # [tap + 2 * side][d]
        self.p['enc_norm'] = fp('enc.output_norm.weight'); self.p['out_norm'] = fp('output_norm.weight')
        self.mask_id = g.kv['tokenizer.ggml.mask_token_id']
        self.emb = np.load(f'{C}/t.token_embd.weight.npy', mmap_mode='r')                           # [vocab][N] float16, on the host
        self.out = torch.from_numpy(np.load(f'{C}/t.output.weight.npy', mmap_mode='r')[:]).to(dev)
        self.mask_emb = torch.from_numpy(self.emb[self.mask_id].astype(np.float32)).to(dev)
        self.g = g

    def lin(self, x, key):
        """4-bit matrix behind int8 activations"""
        return F.linear(q8(x).half(), self.fz[key]).float()

    def dconv(self, x, dyn, base, side):
        """x [B, T, N]; dyn [B, T, 4G] (per group); out[t] = (dyn[t][side, tap 0] + base) * x[t] + (...tap 1) * x[t - 1]"""
        d = dyn.view(*dyn.shape[:-1], 4, G).repeat_interleave(GS, -1)                               # [B, T, 4, N], index tap + 2 * side
        y = (d[..., 2 * side, :] + base[2 * side]) * x
        y[:, 1:] = y[:, 1:] + (d[:, 1:, 2 * side + 1, :] + base[2 * side + 1]) * x[:, :-1]
        return y

    def context(self, c, pos):
        """c [T, N] fc outputs of consecutive positions `pos`: the keys and values of every layer, [L][T, NK, 128]"""
        u = rms(c, self.p['enc_norm'])
        cos, sin = rope(pos); cos, sin = cos.to(self.dev)[:, None], sin.to(self.dev)[:, None]
        ks, vs = [], []
        uq = q8(u).half()
        for il in range(self.L):
            k = F.linear(uq, self.fz[f'{il}.attn_k']).float().view(-1, NK, HD)
            v = F.linear(uq, self.fz[f'{il}.attn_v']).float().view(-1, NK, HD)
            ks.append(head_norm_rope(k, self.p[f'{il}_attn_k_norm'], cos, sin)); vs.append(v)
        return ks, vs

    def forward(self, ks, vs, ctx_idx, ctx_ok, last, pos, nb=16):
        """ks/vs from context(); ctx_idx [B, W] rows of the context each anchor may see (its window, oldest
        first), ctx_ok [B, W] false where there is none; last [B] token ids; pos [B] position of `last`.
        Returns the normalised final states [B, nb, N]."""
        B, W = ctx_idx.shape
        x = self.mask_emb.expand(B, nb, N).clone()
        x[:, 0] = torch.from_numpy(self.emb[last.cpu().numpy()].astype(np.float32)).to(self.dev)
        bp = (pos[:, None] + torch.arange(nb, device=pos.device)[None]).reshape(-1).cpu().numpy()
        cos, sin = rope(bp); cos, sin = cos.to(self.dev).view(B, nb, 1, 64), sin.to(self.dev).view(B, nb, 1, 64)
        # input i sees context positions >= pos + i + 1 - SWA: of a window that starts at pos + 1 - SWA, all but its first i
        seen = ctx_ok[:, None, :] & (torch.arange(W, device=self.dev)[None, None, :] >= torch.arange(nb, device=self.dev)[None, :, None])
        bias = torch.zeros(B, nb, W + nb, device=self.dev)
        bias[:, :, :W] = torch.where(seen, 0.0, float('-inf'))
        for il in range(self.L):
            P = lambda nm: self.p[f'{il}_{nm}']
            ca = rms(x, P('attn_norm'))
            dyn = F.linear(ca, P('attn_proj'))
            cb = self.dconv(ca, dyn, P('attn_base'), 0)
            cq = q8(cb).half()
            q = F.linear(cq, self.fz[f'{il}.attn_q']).float().view(B, nb, NQ, HD)
            k = F.linear(cq, self.fz[f'{il}.attn_k']).float().view(B, nb, NK, HD)
            v = F.linear(cq, self.fz[f'{il}.attn_v']).float().view(B, nb, NK, HD)
            q = head_norm_rope(q, P('attn_q_norm'), cos, sin); k = head_norm_rope(k, P('attn_k_norm'), cos, sin)
            K = torch.cat([ks[il][ctx_idx], k], 1)                                                  # [B, W + nb, NK, HD]
            V = torch.cat([vs[il][ctx_idx], v], 1)
            qg = q.view(B, nb, NK, HPG, HD).permute(0, 2, 3, 1, 4)                                  # [B, NK, HPG, nb, HD]
            sc = torch.einsum('bghid,bjgd->bghij', qg.half(), K.half()).float() / math.sqrt(HD) + bias[:, None, None]
            ao = torch.einsum('bghij,bjgd->bighd', sc.softmax(-1).half(), V.half()).float().reshape(B, nb, NQ * HD)
            upd = self.lin(ao, f'{il}.attn_output')
            x = x + self.dconv(upd, dyn, P('attn_base'), 1)
            ca = rms(x, P('ffn_norm'))
            dyn = F.linear(ca, P('ffn_proj'))
            cb = self.dconv(ca, dyn, P('ffn_base'), 0)
            cq = q8(cb).half()
            h = F.linear(cq, self.fz[f'{il}.ffn_up']).float() * F.silu(F.linear(cq, self.fz[f'{il}.ffn_gate']).float())
            upd = self.lin(h, f'{il}.ffn_down')
            x = x + self.dconv(upd, dyn, P('ffn_base'), 1)
        return rms(x, self.p['out_norm'])

    def logits(self, h):
        return F.linear(q8(h).half(), self.out).float()


class Seq:
    """One dumped generation: token ids, prompt length, fc vectors by position."""
    def __init__(self, base):
        a = np.fromfile(base + '.ids', np.uint32); self.n_prompt = int(a[0]); self.ids = a[1:].astype(np.int64)
        raw = np.fromfile(base + '.fc', np.uint8); T = len(self.ids)
        self.fc = np.zeros((T, N), np.float16); self.have = np.zeros(T, bool); o = 0
        while o < len(raw):
            p0, c = raw[o:o + 8].view(np.uint32); o += 8
            blk = raw[o:o + int(c) * N * 2].view(np.float16).reshape(int(c), N); o += int(c) * N * 2
            e = min(T, int(p0) + int(c))
            if e > p0: self.fc[p0:e] = blk[:e - int(p0)]; self.have[p0:e] = True

    def batch(self, model, anchors, nb=16):
        """anchors: positions p (token p is `last`, tokens p + 1 .. p + nb - 1 are the labels)"""
        dev = model.dev
        lo = max(0, min(anchors) + 1 - SWA); hi = max(anchors)                                      # context rows lo .. hi - 1
        ks, vs = model.context(torch.from_numpy(self.fc[lo:hi].astype(np.float32)).to(dev), np.arange(lo, hi))
        W = SWA - 1
        p = torch.tensor(anchors, device=dev)
        idx = p[:, None] + 1 - SWA + torch.arange(W, device=dev)[None]                              # positions p - 2047 .. p - 1
        ok = idx >= 0
        have = torch.from_numpy(self.have).to(dev)
        ok &= have[idx.clamp(0, len(self.have) - 1)]
        h = model(ks, vs, (idx - lo).clamp(0, hi - lo - 1), ok, torch.from_numpy(self.ids[anchors]).to(dev), p, nb)
        lab = torch.from_numpy(np.stack([self.ids[a + 1:a + nb] for a in anchors])).to(dev)
        return h, lab
