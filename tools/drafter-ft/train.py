"""Fine-tune the drafter's float tensors on dumped generations (see drafter.py). Usage:
   train.py check DIR          compare with the engine's own drafts (.dr files)
   train.py eval  DIR [ckpt]   accuracy on the held-out generations
   train.py train DIR steps    train, checkpoints in $MUSE_FT/ckpt"""
import sys, os, glob, time, math, random, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drafter import Drafter, Seq, N, FT
mode, D = sys.argv[1], sys.argv[2]
torch.backends.cuda.matmul.allow_tf32 = True
bases = sorted(b[:-4] for b in glob.glob(D + '/*.ids') if os.path.exists(b[:-4] + '.fc'))
NB = 16

def anchors_of(s, k, rng):
    lo, hi = s.n_prompt, len(s.ids) - NB - 1
    hi = min(hi, int(np.flatnonzero(s.have)[-1]) if s.have.any() else 0)
    if hi <= lo: return []
    return sorted(rng.sample(range(lo, hi), min(k, hi - lo)))

def stats(h, lab, model):
    lg = model.logits(h[:, 1:])
    ok = lg.argmax(-1) == lab                                    # [B, 15]
    lead = ok.long().cumprod(1).sum(1).float()
    return lg, ok.float().mean(0), lead.mean()

if mode == 'check':
    m = Drafter(); s = Seq(bases[0]); raw = np.fromfile(bases[0] + '.dr', np.uint8); o = 0; recs = []
    while o < len(raw):
        pos, last, nb = (int(v) for v in raw[o:o + 12].view(np.uint32)); o += 12
        ids = raw[o:o + nb * 64].view(np.int32).reshape(nb, 16); o += nb * 64
        vals = raw[o:o + nb * 64].view(np.float32).reshape(nb, 16); o += nb * 64
        hs = raw[o:o + nb * N * 2].view(np.float16).reshape(nb, N).astype(np.float32); o += nb * N * 2
        recs.append((pos, last, nb, ids, vals, hs))
    print(len(recs), 'drafts dumped by the engine; prompt', s.n_prompt, 'tokens', len(s.ids))
    cs, top = [], []
    with torch.no_grad():
        for pos, last, nb, ids, vals, hs in recs[:40]:
            assert s.ids[pos] == last, (pos, last, s.ids[pos - 1:pos + 2])
            h, _ = s.batch(m, [pos], nb) if pos + nb < len(s.ids) else (None, None)
            if h is None: continue
            he = torch.from_numpy(hs).cuda()
            cs.append(F.cosine_similarity(h[0], he, dim=-1).cpu().numpy())
            lg = m.logits(h[0]); top.append((lg.argmax(-1).cpu().numpy() == ids[:, 0]).mean())
            if len(cs) == 1: print('first draft: cosine by position', np.round(cs[0], 4).tolist(), '\n engine top logits', np.round(vals[1, :4], 2).tolist(), 'torch', np.round(lg[1].topk(4).values.cpu().numpy(), 2).tolist())
    print('cosine of final states, mean by draft %.4f, min %.4f; top-1 candidate agrees %.3f' % (np.mean([c.mean() for c in cs]), min(c.min() for c in cs), np.mean(top)))
    sys.exit()

rng = random.Random(1)
held = [b for i, b in enumerate(bases) if i % 10 == 9]; tr = [b for i, b in enumerate(bases) if i % 10 != 9]
m = Drafter()
if len(sys.argv) > 4 or (mode == 'eval' and len(sys.argv) > 3):
    ck = torch.load(sys.argv[-1]); m.p.load_state_dict(ck); print('loaded', sys.argv[-1])

def evaluate(limit=40, k=24):
    r = random.Random(7); acc = []; lead = []; loss = []
    with torch.no_grad():
        for b in held[:limit]:
            s = Seq(b); a = anchors_of(s, k, r)
            if not a: continue
            h, lab = s.batch(m, a, NB); lg, pa, ld = stats(h, lab, m)
            acc.append(pa.cpu().numpy()); lead.append(ld.item()); loss.append(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab.reshape(-1)).item())
    a = np.mean(acc, 0)
    return 'held-out: loss %.4f, leading-right %.3f of 15, accuracy at 1/2/4/8/15: %.3f %.3f %.3f %.3f %.3f' % (np.mean(loss), np.mean(lead), a[0], a[1], a[3], a[7], a[14])

print(len(tr), 'training generations,', len(held), 'held out'); print(evaluate(), flush=True)
if mode == 'eval': sys.exit()
steps = int(sys.argv[3]); LR = float(os.environ.get('LR', '2e-5')); B = int(os.environ.get('B', '32'))
opt = torch.optim.AdamW(m.p.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
w = (0.9 ** torch.arange(NB - 1, device='cuda')); w = w / w.sum()
os.makedirs(FT + '/ckpt', exist_ok=True); t0 = time.time(); ema = None
for step in range(1, steps + 1):
    s = Seq(rng.choice(tr)); a = anchors_of(s, B, rng)
    if not a: continue
    for gp in opt.param_groups: gp['lr'] = LR * min(1.0, step / 200) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.9 + 0.1)
    h, lab = s.batch(m, a, NB); lg = m.logits(h[:, 1:])
    ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lab.reshape(-1), reduction='none').view(len(a), NB - 1)
    loss = (ce * w).sum(1).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.p.parameters(), 1.0); opt.step()
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    if step % 50 == 0: print('step %d loss %.4f (%.2f s/step)' % (step, ema, (time.time() - t0) / step), flush=True)
    if step % 1000 == 0 or step == steps:
        torch.save(m.p.state_dict(), FT + '/ckpt/step%06d.pt' % step); print(step, evaluate(), flush=True)
