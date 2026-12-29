"""Write a drafter GGUF with the trained float tensors: export.py ckpt.pt out.gguf"""
import os, sys, struct, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gg import GG
from drafter import DRAFT
ck = torch.load(sys.argv[1], map_location='cpu'); g = GG(DRAFT)
name = {}
for il in range(5):
    for nm in ('attn_norm', 'ffn_norm', 'attn_q_norm', 'attn_k_norm'): name[f'blk.{il}.{nm}.weight'] = f'{il}_{nm}'
    for nm in ('attn', 'ffn'): name[f'blk.{il}.{nm}_conv_proj.weight'] = f'{il}_{nm}_proj'; name[f'blk.{il}.{nm}_conv_base'] = f'{il}_{nm}_base'
name['enc.output_norm.weight'] = 'enc_norm'; name['output_norm.weight'] = 'out_norm'
out = []; changed = 0
for nm in g.order:
    dims, ty, off = g.t[nm]; data = bytes(g.raw(nm))
    if nm in name:
        v = ck[name[nm]].float().numpy().reshape(-1)
        if ty == 0: new = v.astype(np.float32).tobytes()
        elif ty == 30: new = ((v.astype(np.float32).view(np.uint32) + 0x8000) >> 16).astype(np.uint16).tobytes()
        else: raise ValueError(nm)
        assert len(new) == len(data), nm
        changed += new != data; data = new
    out.append((nm, dims, ty, data))
with open(sys.argv[2], 'wb') as f:
    f.write(struct.pack('<4sIQQ', g.head[0], g.head[1], len(out), g.nkv)); f.write(g.mm[g.kv_span[0]:g.kv_span[1]])
    o = 0; offs = []
    for nm, dims, ty, data in out: offs.append(o); o = (o + len(data) + 31) // 32 * 32
    for (nm, dims, ty, data), of in zip(out, offs):
        b = nm.encode(); f.write(struct.pack('<Q', len(b)) + b + struct.pack('<I%dQ' % len(dims), len(dims), *dims) + struct.pack('<IQ', ty, of))
    f.write(b'\0' * ((-f.tell()) % 32)); st = f.tell()
    for (nm, dims, ty, data), of in zip(out, offs): f.seek(st + of); f.write(data)
    f.write(b'\0' * ((-f.tell()) % 32))
print('written', sys.argv[2], '-', changed, 'tensors changed of', len(name))
