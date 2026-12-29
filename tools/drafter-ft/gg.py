"""Minimal GGUF reader: metadata, tensor table, Q4_K / BF16 / F32 / F16 tensors as numpy."""
import struct, mmap, numpy as np
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FM = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
class GG:
    def __init__(self, path):
        self.f = open(path, 'rb'); self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ); self.o = 0
        magic, ver, nt, nkv = self.rd('4sIQQ'); self.kv = {}; self.kv_span = [self.o, 0]; self.nkv = nkv; self.head = (magic, ver)
        for _ in range(nkv):
            k = self.s().decode(); (t,) = self.rd('I'); self.kv[k] = self.val(t)
        self.kv_span[1] = self.o; self.t = {}; self.order = []
        for _ in range(nt):
            nm = self.s().decode(); (nd,) = self.rd('I'); dims = list(self.rd('%dQ' % nd)); ty, off = self.rd('IQ')
            self.t[nm] = (dims, ty, off); self.order.append(nm)
        self.base = (self.o + 31) // 32 * 32
    def rd(self, fmt):
        v = struct.unpack_from('<' + fmt, self.mm, self.o); self.o += struct.calcsize('<' + fmt); return v
    def s(self):
        (n,) = self.rd('Q'); b = bytes(self.mm[self.o:self.o + n]); self.o += n; return b
    def val(self, t):
        if t == 8: return self.s().decode('utf8', 'replace')
        if t == 9:
            et, n = self.rd('IQ')
            if et == 8:
                for _ in range(n): self.s()
                return None
            if n > 64: self.o += SZ[et] * n; return None
            return [self.rd(FM[et])[0] for _ in range(n)]
        return self.rd(FM[t])[0]
    def nbytes(self, nm):
        dims, ty, off = self.t[nm]; n = int(np.prod(dims))
        return {0: n * 4, 1: n * 2, 30: n * 2, 12: n // 256 * 144, 10: n // 256 * 84, 8: n // 32 * 34, 23: n // 256 * 136, 27: n * 8}[ty]
    def raw(self, nm):
        dims, ty, off = self.t[nm]
        return np.frombuffer(self.mm, np.uint8, self.nbytes(nm), self.base + off)
    def f32(self, nm):
        dims, ty, off = self.t[nm]; r = self.raw(nm)
        if ty == 0: return r.view(np.float32).copy()
        if ty == 1: return r.view(np.float16).astype(np.float32)
        if ty == 30: return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        raise ValueError(nm)
    def q4k_rows(self, nm, r0, r1):
        """rows r0..r1 of a Q4_K matrix [rows][cols] as float32"""
        dims, ty, off = self.t[nm]; assert ty == 12
        cols = dims[0]; nsb = cols // 256
        a = np.frombuffer(self.mm, np.uint8, (r1 - r0) * nsb * 144, self.base + off + r0 * nsb * 144).reshape(-1, 144)
        d = a[:, 0:2].copy().view(np.float16).astype(np.float32); dm = a[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc = a[:, 4:16]; qs = a[:, 16:144]
        out = np.empty((a.shape[0], 256), np.float32)
        for j in range(8):
            if j < 4: s6 = sc[:, j] & 63; m6 = sc[:, j + 4] & 63
            else: s6 = (sc[:, j + 4] & 15) | ((sc[:, j - 4] >> 6) << 4); m6 = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
            q = qs[:, 32 * (j // 2):32 * (j // 2) + 32]; q = (q >> 4) if j & 1 else (q & 15)
            out[:, 32 * j:32 * j + 32] = d * s6[:, None].astype(np.float32) * q - dm * m6[:, None].astype(np.float32)
        return out.reshape(r1 - r0, cols)
    def q4k_cache(self, nm, path):
        """the whole matrix as a float16 .npy (memmap), written once"""
        import os
        dims, ty, off = self.t[nm]; cols, rows = dims[0], dims[1]
        if not os.path.exists(path):
            m = np.lib.format.open_memmap(path + '.tmp', mode='w+', dtype=np.float16, shape=(rows, cols))
            step = max(1, (64 << 20) // cols)
            for r in range(0, rows, step): m[r:min(rows, r + step)] = self.q4k_rows(nm, r, min(rows, r + step))
            m.flush(); del m; os.rename(path + '.tmp', path)
        return np.load(path, mmap_mode='r')
