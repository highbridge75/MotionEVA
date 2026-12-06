from typing import Optional

import numpy as np
import torch

from .model import MotionEVA


def _pad_words(mem: torch.Tensor, kp: torch.Tensor, ts: torch.Tensor, L: int) -> tuple:
    e = L - mem.shape[0]
    B = mem.shape[1]
    return (torch.cat((mem, mem.new_zeros(e, B, mem.shape[2])), 0), torch.cat((kp, kp.new_ones(B, e)), 1),
            torch.cat((ts, ts.new_zeros(B, e)), 1))


def _with_uncond(cond: tuple, uncond: tuple) -> tuple:
    L = max(cond[0].shape[0], uncond[0].shape[0])
    (mem, mkp, tseg), (mem_u, mkp_u, tseg_u) = _pad_words(*cond, L), _pad_words(*uncond, L)
    return torch.cat((mem, mem_u), 1), torch.cat((mkp, mkp_u), 0), torch.cat((tseg, tseg_u), 0)


def _words(model: MotionEVA, texts: list) -> tuple:
    mems = [model.word_memory(model.word_embedding_dec, t) for t in texts]
    tseg = torch.cat([torch.full_like(kp, k, dtype=torch.long) for k, (_, kp) in enumerate(mems)], 1)
    return torch.cat([mm for mm, _ in mems], 0), torch.cat([kp for _, kp in mems], 1), tseg


def _draw(B: int, D: int, device: torch.device, noise: Optional[list]) -> torch.Tensor:
    if noise is None:
        return torch.randn(B, D, device=device)
    return torch.cat([torch.randn(r, D, device=device, generator=g) for g, r in noise])


def _cfg_weight(k: torch.Tensor, target_guidance_scale: float, ramp_latents: Optional[float]):
    if ramp_latents is None:
        return target_guidance_scale
    k = k.float()
    r = torch.full_like(k, float(ramp_latents))
    return (1.0 + (target_guidance_scale - 1.0) * ((k + 1) / r).clamp(max=1.0))[:, None]


@torch.no_grad()
def sample_ab(model: MotionEVA, lat_a: torch.Tensor, lat_b: torch.Tensor, text_a: tuple, text_b: tuple,
              uncond: Optional[tuple] = None, target_guidance_scale: Optional[float] = None,
              ramp_latents: Optional[float] = None, attn_window: Optional[int] = None, kv_cache: bool = True,
              temperature: float = 1.0, noise: Optional[list] = None, return_latents: bool = False):
    dev = lat_a.device
    B = lat_a.shape[0]
    m, n = lat_a, lat_b
    assert bool((m >= 1).all()), "every clip needs at least one latent of the first prompt"
    cfg = target_guidance_scale is not None
    if cfg and uncond is None:
        raise ValueError('classifier-free guidance needs the unconditional text (uncond)')
    tot = m + n
    N = int(tot.max())
    D = model.latent_dim

    mem, mkp, tseg = model.seg_words('dec', text_a, text_b)
    if cfg:
        mem, mkp, tseg = _with_uncond((mem, mkp, tseg), model.seg_words('dec', uncond, uncond))
    two = (lambda t: torch.cat((t, t), 0)) if cfg else (lambda t: t)

    S_max = 1 + N + 1
    lat = torch.zeros(B, S_max, D, device=dev)
    pseg = torch.zeros(B, S_max, dtype=torch.long, device=dev)
    is_lat = torch.zeros(B, S_max, dtype=torch.bool, device=dev)
    is_bos = torch.zeros(B, S_max, dtype=torch.bool, device=dev)
    is_switch = torch.zeros(B, S_max, dtype=torch.bool, device=dev)
    is_bos[:, 0] = True
    length = torch.full((B,), 1, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.long, device=dev)
    ar = torch.arange(B, device=dev)

    def run(S):
        x = model.embed_seq(two(lat[:, :S]), two(is_bos[:, :S]), two(is_switch[:, :S]))
        kpm = None
        if attn_window is None:
            kpm = torch.arange(S, device=dev)[None] >= two(length)[:, None]
        return model.run_stack(model.decoder, x.permute(1, 0, 2), model.causal_mask(S, dev, attn_window), kpm,
                               mem, mkp, model.cross_block(two(pseg[:, :S]), tseg))

    if kv_cache:
        if model.training:
            raise RuntimeError('kv_cache is for sampling in eval mode')
        layers = model.decoder.layers()
        rows = 2 * B if cfg else B
        sa = layers[0].self_attn
        caches = [(lat.new_zeros(rows, sa.nhead, S_max + 1, sa.head_dim),
                   lat.new_zeros(rows, sa.nhead, S_max + 1, sa.head_dim)) for _ in layers]
        cached = torch.zeros(B, dtype=torch.long, device=dev)

    def run_last():
        if not kv_cache:
            h = run(int(length.max()))
            last = (two(length) - 1).clamp(min=0)
            return h[last, torch.arange(last.shape[0], device=dev)][:, None]
        K = int((length - cached).max())
        pos = length[:, None] - K + torch.arange(K, device=dev)[None]
        new = pos >= cached[:, None]
        pos = torch.where(new, pos, torch.full_like(pos, S_max))
        g = pos.clamp(max=S_max - 1)
        x = model.embed_seq(two(lat.gather(1, g[..., None].expand(-1, -1, D))), two(is_bos.gather(1, g)),
                            two(is_switch.gather(1, g)))
        h = model.decoder.cached(x.permute(1, 0, 2), caches, two(pos), int(length.max()), mem,
                                 model.cross_block(two(pseg.gather(1, g)), tseg), mkp, attn_window)
        cached.copy_(length)
        return h[-1][:, None]

    for _ in range(N):
        act = done < tot
        if not act.any():
            break
        ins = act & (done == m) & (n > 0) & ~is_switch.any(1)
        bi, Li = ar[ins], length[ins]
        is_switch[bi, Li] = True
        pseg[bi, Li] = 1
        length[ins] += 1
        nxt_seg = (done >= m).long()
        eps = _draw(B, D, dev, noise)
        hl = run_last()
        mu, logvar = model.prior_mu(hl)[:, 0], model.prior_sigma(hl)[:, 0]
        if cfg:
            w = _cfg_weight(torch.where(done >= m, done - m, done), target_guidance_scale, ramp_latents)
            mu = mu[B:] + w * (mu[:B] - mu[B:])
            logvar = logvar[:B]
        z = mu + (0.5 * logvar).exp() * temperature * eps
        b, L = ar[act], length[act]
        lat[b, L] = z[act]
        is_lat[b, L] = True
        pseg[b, L] = nxt_seg[act]
        length[act] += 1
        done[act] += 1

    h = run(int(length.max()))[:, :B].permute(1, 0, 2)
    h_lat = h.new_zeros(B, N, h.shape[2])
    z = lat.new_zeros(B, N, D)
    for i in range(B):
        idx = torch.nonzero(is_lat[i])[:, 0]
        h_lat[i, :len(idx)] = h[i, idx]
        z[i, :len(idx)] = lat[i, idx]
    feats = model.proj_motion(model.temporal_up(h_lat))
    fmask = torch.arange(N * model.time_ds, device=dev)[None] < (tot * model.time_ds)[:, None]
    feats[~fmask] = 0
    if return_latents:
        return feats, z
    return feats


@torch.no_grad()
def sample_long(model: MotionEVA, lats: torch.Tensor, texts: list, uncond: Optional[tuple] = None,
                target_guidance_scale: Optional[float] = None, ramp_latents: Optional[float] = None,
                attn_window: Optional[int] = None, temperature: float = 1.0, noise: Optional[list] = None,
                return_latents: bool = False):
    dev = lats.device
    B, K = lats.shape
    cfg = target_guidance_scale is not None
    if cfg and uncond is None:
        raise ValueError('classifier-free guidance needs the unconditional text (uncond)')
    if len(texts) != K:
        raise ValueError(f'{len(texts)} captions for lats with {K} columns')
    real = lats > 0
    if not bool(real[:, 0].all()):
        raise ValueError('every row needs at least one latent of caption 1')
    if bool((real[:, 1:] & ~real[:, :-1]).any()):
        raise ValueError('padding captions must come last')
    ends = lats.cumsum(1)
    tot = ends[:, -1]
    N = int(tot.max())
    D = model.latent_dim
    W = attn_window

    mem, mkp, tseg = _words(model, texts)
    if cfg:
        mem, mkp, tseg = _with_uncond((mem, mkp, tseg), _words(model, [uncond] * K))
    two = (lambda t: torch.cat((t, t), 0)) if cfg else (lambda t: t)

    S_max = 1 + N + (K - 1)
    lat = torch.zeros(B, S_max, D, device=dev)
    pseg = torch.zeros(B, S_max, dtype=torch.long, device=dev)
    is_lat = torch.zeros(B, S_max, dtype=torch.bool, device=dev)
    is_bos = torch.zeros(B, S_max, dtype=torch.bool, device=dev)
    is_switch = torch.zeros(B, S_max, dtype=torch.bool, device=dev)
    is_bos[:, 0] = True
    length = torch.ones(B, dtype=torch.long, device=dev)
    done = torch.zeros(B, dtype=torch.long, device=dev)
    n_switch = torch.zeros(B, dtype=torch.long, device=dev)
    ar = torch.arange(B, device=dev)
    h_store = None
    cstart = torch.cat((torch.zeros_like(ends[:, :1]), ends[:, :-1]), 1) + 1 + torch.arange(K, device=dev)[None]

    def run_window():
        nonlocal h_store
        c = pseg.gather(1, (length - 1)[:, None])[:, 0]
        prev = (c - 1).clamp(min=0)
        floor = cstart.gather(1, prev[:, None])[:, 0]
        Lw = 1 + length - floor
        Lm = int(Lw.max())
        k = torch.arange(Lm, device=dev)[None]
        idx = torch.where(k == 0, torch.zeros_like(k), floor[:, None] + k - 1)
        valid = k < Lw[:, None]
        g = torch.where(valid, idx, torch.zeros_like(idx)).clamp(max=S_max - 1)
        qseg = torch.where(k == 0, prev[:, None], pseg.gather(1, g))
        x = model.embed_seq(two(lat.gather(1, g[..., None].expand(-1, -1, D))), two(is_bos.gather(1, g)),
                            two(is_switch.gather(1, g)))
        hs = model.run_stack(model.decoder, x.permute(1, 0, 2), model.causal_mask(Lm, dev, W), None,
                             mem, mkp, model.cross_block(two(qseg), tseg))
        last = two(Lw - 1)
        hl = hs[last, torch.arange(last.shape[0], device=dev)]
        if h_store is None:
            h_store = hl.new_zeros(B, S_max, hl.shape[-1])
        h_store[ar, length - 1] = hl[:B]
        return hl[:, None]

    for _ in range(N):
        act = done < tot
        if not act.any():
            break
        nxt = (done[:, None] >= ends).sum(1).clamp(max=K - 1)
        ins = act & (nxt > n_switch)
        if bool(ins.any()):
            run_window()
            bi, Li = ar[ins], length[ins]
            is_switch[bi, Li] = True
            pseg[bi, Li] = nxt[ins]
            length[ins] += 1
            n_switch[ins] += 1
        eps = _draw(B, D, dev, noise)
        hl = run_window()
        mu, logvar = model.prior_mu(hl)[:, 0], model.prior_sigma(hl)[:, 0]
        if cfg:
            start = torch.where(nxt > 0, ends.gather(1, (nxt - 1).clamp(min=0)[:, None])[:, 0],
                                torch.zeros_like(nxt))
            w = _cfg_weight(done - start, target_guidance_scale, ramp_latents)
            mu = mu[B:] + w * (mu[:B] - mu[B:])
            logvar = logvar[:B]
        z = mu + (0.5 * logvar).exp() * temperature * eps
        b, L_ = ar[act], length[act]
        lat[b, L_] = z[act]
        is_lat[b, L_] = True
        pseg[b, L_] = nxt[act]
        length[act] += 1
        done[act] += 1

    run_window()
    h_lat = h_store.new_zeros(B, N, h_store.shape[2])
    z_out = lat.new_zeros(B, N, D)
    for i in range(B):
        idx = torch.nonzero(is_lat[i])[:, 0]
        h_lat[i, :len(idx)] = h_store[i, idx]
        z_out[i, :len(idx)] = lat[i, idx]
    feats = model.proj_motion(model.temporal_up(h_lat))
    fmask = torch.arange(N * model.time_ds, device=dev)[None] < (tot * model.time_ds)[:, None]
    feats[~fmask] = 0
    if return_latents:
        return feats, z_out
    return feats


class LatentStream:
    up_latents = 5

    def __init__(self, model: MotionEVA, target_guidance_scale: Optional[float] = None,
                 ramp_latents: Optional[float] = None, attn_window: Optional[int] = None, temperature: float = 1.0,
                 ring: bool = False) -> None:
        if model.training:
            raise RuntimeError('LatentStream is for sampling in eval mode')
        if ring and attn_window is None:
            raise ValueError('a ring cache needs an attention window')
        self.model = model
        self.target_guidance_scale, self.ramp_latents = target_guidance_scale, ramp_latents
        self.attn_window = attn_window
        self.temperature = temperature
        self.ring = ring
        self.rows = 1 if target_guidance_scale is None else 2
        self.device = model.bos_tok.device

    def begin(self, texts: list, uncond: Optional[tuple], generator: torch.Generator, max_positions: int) -> None:
        sa = self.model.decoder.layers()[0].self_attn
        # Parallel KV Cache: an additional KV cache that holds only the motion context of the current prompt
        self.n_caches = 2 if len(texts) > 2 or self.ring else 1
        shape = (self.rows * self.n_caches, sa.nhead, max_positions, sa.head_dim)
        self.caches = [(torch.zeros(shape, device=self.device), torch.zeros(shape, device=self.device))
                       for _ in self.model.decoder.layers()]
        if self.ring:
            if max_positions <= self.attn_window:
                raise ValueError(f'a ring cache of {max_positions} positions is not longer than the attention window')
            self.kpos = np.full((self.rows * self.n_caches, max_positions), -1, dtype=np.int64)
        self.texts, self.uncond, self.gen = texts, uncond, generator
        self.hist, self.switch_idx, self.cap, self.k = [], [], None, 0
        self.cached_ids, self.main, self.last, self.h_last, self.mems = [(), ()], 0, None, None, {}
        self.saved = {0: (0, None, 0)}

    def commit(self, n_kept: int) -> None:
        self.saved[n_kept] = (len(self.hist), self.cap, self.k)
        if self.ring:
            for n in [n for n in self.saved if 0 < n < n_kept - 64]:
                del self.saved[n]

    def rollback(self, n_kept: int) -> None:
        n, self.cap, self.k = self.saved[n_kept]
        del self.hist[n:]
        self.switch_idx = [i for i in self.switch_idx if i < n]
        self.cached_ids = [c[:next((p for p, i in enumerate(c) if isinstance(i, int) and i >= n), len(c))]
                           for c in self.cached_ids]
        self.last = None

    def main_context(self) -> tuple:
        n = len(self.hist)
        if not self.switch_idx:
            return [('bos', self.cap)] + list(range(n)), [self.cap]
        last_sw = self.switch_idx[-1]
        caps = [self.hist[last_sw - 1][1], self.cap]
        prev = range(last_sw) if len(self.switch_idx) == 1 else range(self.switch_idx[-2] + 1, last_sw)
        return [('bos', caps[0])] + list(prev) + list(range(last_sw, n)), caps

    def parallel_context(self):
        if self.n_caches == 1 or not self.switch_idx:
            return None
        return [('bos', self.cap)] + list(range(self.switch_idx[-1] + 1, len(self.hist))), [self.cap]

    def _memory(self, key: tuple) -> tuple:
        if key not in self.mems:
            parts = []
            for caps in key:
                mem = _words(self.model, [self.texts[c] for c in caps])
                if self.rows == 2:
                    mem = _with_uncond(mem, _words(self.model, [self.uncond] * len(caps)))
                parts.append(mem)
            L = max(p[0].shape[0] for p in parts)
            parts = [_pad_words(*p, L) for p in parts]
            mem = (torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts], 0),
                   torch.cat([p[2] for p in parts], 0))
            self.mems[key] = mem + ([lay.multihead_attn.memory_kv(mem[0]) for lay in self.model.decoder.layers()],)
        return self.mems[key]

    def _run(self, jobs: list) -> dict:
        m, dev, R = self.model, self.device, self.rows
        jobs = sorted(jobs, key=lambda j: j[0])
        two = (lambda t: torch.cat((t, t), 0)) if R == 2 else (lambda t: t)
        zero = torch.zeros(m.latent_dim, device=dev)
        lat, is_bos, is_switch, qseg, pos = [], [], [], [], []
        for _, ids, p0, caps in jobs:
            if len(ids) > self.caches[0][0].shape[2]:
                raise RuntimeError(f'a window of {len(ids)} positions does not fit the cache')
            new = ids[p0:]
            seg = {c: i for i, c in enumerate(caps)}
            z = [self.hist[i][2] if isinstance(i, int) and self.hist[i][0] == 'z' else zero for i in new]
            lat.append(two(torch.stack(z)[None]))
            is_bos.append(two(torch.tensor([[not isinstance(i, int) for i in new]], device=dev)))
            is_switch.append(two(torch.tensor([[isinstance(i, int) and self.hist[i][0] == 'switch' for i in new]],
                                              device=dev)))
            qseg.append(two(torch.tensor([[seg[self.hist[i][1]] if isinstance(i, int) else 0 for i in new]],
                                         device=dev)))
            pos.append(two(torch.arange(p0, len(ids), device=dev)[None]))
        caches = self.caches
        if len(jobs) < self.n_caches:
            r = R * jobs[0][0]
            caches = [(k[r:r + R], v[r:r + R]) for k, v in self.caches]
        mem, mkp, tseg, kv = self._memory(tuple(tuple(j[3]) for j in jobs))
        x = m.embed_seq(torch.cat(lat), torch.cat(is_bos), torch.cat(is_switch))
        h = m.decoder.cached(x.permute(1, 0, 2), caches, torch.cat(pos), max(len(j[1]) for j in jobs), mem,
                             m.cross_block(torch.cat(qseg), tseg), mkp, self.attn_window, kv)
        return {j[0]: h[:, R * n:R * (n + 1)] for n, j in enumerate(jobs)}

    def _run_ring(self, jobs: list) -> dict:
        m, dev, R = self.model, self.device, self.rows
        jobs = sorted(jobs, key=lambda j: j[0])
        two = (lambda t: torch.cat((t, t), 0)) if R == 2 else (lambda t: t)
        zero = torch.zeros(m.latent_dim, device=dev)
        lat, is_bos, is_switch, qseg, pos = [], [], [], [], []
        for _, ids, p0, caps in jobs:
            new = ids[p0:]
            seg = {c: i for i, c in enumerate(caps)}
            z = [self.hist[i][2] if isinstance(i, int) and self.hist[i][0] == 'z' else zero for i in new]
            lat.append(two(torch.stack(z)[None]))
            is_bos.append(two(torch.tensor([[not isinstance(i, int) for i in new]], device=dev)))
            is_switch.append(two(torch.tensor([[isinstance(i, int) and self.hist[i][0] == 'switch' for i in new]],
                                              device=dev)))
            qseg.append(two(torch.tensor([[seg[self.hist[i][1]] if isinstance(i, int) else 0 for i in new]],
                                         device=dev)))
            pos += [np.arange(p0, len(ids))] * R
        caches, rows = self.caches, list(range(R * self.n_caches))
        if len(jobs) < self.n_caches:
            r = R * jobs[0][0]
            caches, rows = [(k[r:r + R], v[r:r + R]) for k, v in self.caches], list(range(r, r + R))
        mem, mkp, tseg, kv = self._memory(tuple(tuple(j[3]) for j in jobs))
        x = m.embed_seq(torch.cat(lat), torch.cat(is_bos), torch.cat(is_switch)).permute(1, 0, 2)
        qseg, pos = torch.cat(qseg), np.stack(pos)
        C = self.kpos.shape[1]
        step = C - self.attn_window + 1
        hs = []
        for a in range(0, pos.shape[1], step):
            pc = pos[:, a:a + step]
            for i, r in enumerate(rows):
                self.kpos[r, pc[i] % C] = pc[i]
            pos_c = torch.from_numpy(np.ascontiguousarray(pc)).to(dev)
            hs.append(m.decoder.cached(x[a:a + step], caches, pos_c, C, mem, m.cross_block(qseg[:, a:a + step], tseg),
                                       mkp, self.attn_window, kv, torch.from_numpy(self.kpos[rows]).to(dev)))
        h = torch.cat(hs, 0)
        return {j[0]: h[:, R * n:R * (n + 1)] for n, j in enumerate(jobs)}

    def _keep(self, slot: int, p0: int) -> int:
        kp = self.kpos[self.rows * slot]
        while p0 > 0:
            need = np.arange(max(0, p0 - self.attn_window + 1), p0)
            miss = need[kp[need % len(kp)] != need]
            if not len(miss):
                break
            p0 = int(miss.max())
        return p0

    @staticmethod
    def _lcp(c: tuple, ids: list) -> int:
        n = 0
        for a, b in zip(c, ids):
            if a != b:
                break
            n += 1
        return n

    def _sync(self) -> None:
        ids, caps = self.main_context()
        lcp = [self._lcp(c, ids) for c in self.cached_ids]
        if lcp[1 - self.main] > lcp[self.main]:
            self.main = 1 - self.main
        p0 = lcp[self.main]
        if p0 == len(ids) and tuple(ids) != self.last:
            p0 -= 1
        if self.ring:
            p0 = self._keep(self.main, p0)
        jobs = [(self.main, ids, p0, caps)] if p0 < len(ids) else []
        par = self.parallel_context()
        if par is not None:
            q0 = self._lcp(self.cached_ids[1 - self.main], par[0])
            if self.ring:
                q0 = self._keep(1 - self.main, q0)
            if q0 < len(par[0]):
                jobs.append((1 - self.main, par[0], q0, par[1]))
        if not jobs:
            return
        if len(self.mems) > 16:
            self.mems = {}
        run = self._run_ring if self.ring else self._run
        if len(jobs) == 2 and len(jobs[0][1]) - jobs[0][2] != len(jobs[1][1]) - jobs[1][2]:
            out = {**run(jobs[:1]), **run(jobs[1:])}
        else:
            out = run(jobs)
        for slot, ids_, _, _ in jobs:
            self.cached_ids[slot] = tuple(ids_)
        if p0 < len(ids):
            h = out[self.main]
            for j, i in enumerate(ids[p0:]):
                if isinstance(i, int) and self.hist[i][0] == 'z' and self.hist[i][3] is None:
                    self.hist[i][3] = h[j, :1]
            self.last = tuple(ids)
            self.h_last = h[-1][:, None]

    def _noise(self) -> torch.Tensor:
        return torch.randn(1, self.model.latent_dim, device=self.device, generator=self.gen)

    def _sample(self) -> torch.Tensor:
        m = self.model
        eps = self._noise()
        mu, logvar = m.prior_mu(self.h_last)[:, 0], m.prior_sigma(self.h_last)[:, 0]
        if self.rows == 2:
            w = _cfg_weight(torch.tensor([self.k], device=self.device), self.target_guidance_scale, self.ramp_latents)
            mu = mu[1:] + w * (mu[:1] - mu[1:])
            logvar = logvar[:1]
        return (mu + (0.5 * logvar).exp() * self.temperature * eps)[0]

    @torch.no_grad()
    def step(self, cap: int) -> torch.Tensor:
        if cap != self.cap:
            if self.hist:
                self.switch_idx.append(len(self.hist))
                self.hist.append(['switch', cap, None, None])
            self.cap, self.k = cap, 0
        self._sync()
        self.hist.append(['z', cap, self._sample(), None])
        self._sync()
        self.k += 1
        hw = torch.stack([e[3] for e in self.hist if e[0] == 'z'][-self.up_latents:], 1)
        return self.model.proj_motion(self.model.temporal_up(hw))[0, -self.model.time_ds:]
