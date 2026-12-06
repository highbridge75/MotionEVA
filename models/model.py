from typing import Optional

import torch
import torch.nn as nn
from torch.distributions.distribution import Distribution

from .layers import DecoderLayer, SkipTransformer, TemporalDown, TemporalUp


class MotionEVA(nn.Module):

    def __init__(self, nfeats: int, latent_dim: int = 64, hidden_dim: int = 512, ff_size: int = 1024,
                 num_layers: int = 13, num_heads: int = 8, dropout: float = 0.1, word_dim: int = 768,
                 time_ds: int = 4, time_stride: int = 2, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.nfeats = nfeats
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.skel_embedding = nn.Linear(nfeats, hidden_dim)
        self.latent_embedding = nn.Linear(latent_dim, hidden_dim)
        self.word_embedding_enc = nn.Linear(word_dim, hidden_dim)
        self.word_embedding_dec = nn.Linear(word_dim, hidden_dim)

        def build_stack() -> SkipTransformer:
            norm = nn.LayerNorm(hidden_dim, eps=1e-5)
            layer = DecoderLayer(hidden_dim, num_heads, ff_size, dropout, 1e-5, theta=rope_theta)
            return SkipTransformer(layer, num_layers, norm)

        self.encoder = build_stack()
        self.decoder = build_stack()
        self.post_mu = nn.Linear(hidden_dim, latent_dim)
        self.post_sigma = nn.Linear(hidden_dim, latent_dim)
        self.prior_mu = nn.Linear(hidden_dim, latent_dim)
        self.prior_sigma = nn.Linear(hidden_dim, latent_dim)
        self.proj_motion = nn.Linear(hidden_dim, nfeats)

        n_levels, f = 0, 1
        while f < time_ds:
            f *= time_stride
            n_levels += 1
        if f != time_ds:
            raise ValueError(f"time_ds={time_ds} is not a power of time_stride={time_stride}.")
        self.time_ds = time_ds
        self.temporal_down = TemporalDown(hidden_dim, n_levels, time_stride)
        self.temporal_up = TemporalUp(hidden_dim, n_levels, time_stride)

        self.bos_tok = nn.Parameter(torch.empty(hidden_dim))
        nn.init.normal_(self.bos_tok, std=0.02)
        self.switch_tok = nn.Parameter(torch.empty(hidden_dim))
        nn.init.normal_(self.switch_tok, std=0.02)

    @staticmethod
    def causal_mask(size: int, device: torch.device, window: Optional[int] = None) -> torch.Tensor:
        mask = torch.ones((size, size), dtype=torch.bool, device=device).triu(diagonal=1)
        if window is not None:
            mask |= torch.ones((size, size), dtype=torch.bool, device=device).tril(diagonal=-window)
        return mask

    @staticmethod
    def normal(mu: torch.Tensor, logvar: torch.Tensor) -> Distribution:
        return torch.distributions.Normal(mu.float(), (0.5 * logvar.float()).exp())

    def latent_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return mask[:, ::self.time_ds]

    def word_memory(self, proj: nn.Module, text: tuple) -> tuple:
        word, word_mask = text
        return proj(word).permute(1, 0, 2), ~word_mask

    def seg_words(self, which: str, text_a: tuple, text_b: tuple) -> tuple:
        proj = getattr(self, f'word_embedding_{which}')
        mem_a, kp_a = self.word_memory(proj, text_a)
        mem_b, kp_b = self.word_memory(proj, text_b)
        tseg = torch.cat((torch.zeros_like(kp_a, dtype=torch.long), torch.ones_like(kp_b, dtype=torch.long)), 1)
        return torch.cat((mem_a, mem_b), 0), torch.cat((kp_a, kp_b), 1), tseg

    @staticmethod
    def cross_block(qseg: torch.Tensor, tseg: torch.Tensor) -> torch.Tensor:
        return tseg[:, None, :] != qseg[:, :, None]

    @staticmethod
    def run_stack(stack: SkipTransformer, xseq, attn_mask, kpm, memory, mem_kpm, xmask) -> torch.Tensor:
        return stack(xseq, memory, tgt_mask=attn_mask, memory_mask=xmask, tgt_key_padding_mask=kpm,
                     memory_key_padding_mask=mem_kpm)

    def layout(self, m: torch.Tensor, nlat: torch.Tensor, N: int) -> tuple:
        k = torch.arange(N, device=m.device)[None]
        has_switch = nlat > m
        pos = 1 + k + (has_switch[:, None] & (k >= m[:, None])).long()
        length = 1 + nlat + has_switch.long()
        S = 1 + N + 1
        return pos, length, has_switch, S

    def embed_seq(self, lat: torch.Tensor, is_bos: torch.Tensor, is_switch: torch.Tensor) -> torch.Tensor:
        x = self.latent_embedding(lat)
        x = torch.where(is_bos[..., None], self.bos_tok.to(x.dtype), x)
        return torch.where(is_switch[..., None], self.switch_tok.to(x.dtype), x)

    def encode(self, features: torch.Tensor, mask: torch.Tensor, m: torch.Tensor, text_a: tuple,
               text_b: tuple) -> tuple:
        assert features.shape[1] % self.time_ds == 0
        x = self.temporal_down(self.skel_embedding(features))
        B, N = x.shape[:2]
        lat_mask = self.latent_mask(mask)
        attn_mask = self.causal_mask(N, x.device)
        mem, mkp, tseg = self.seg_words('enc', text_a, text_b)
        pseg = (torch.arange(N, device=x.device)[None] >= m[:, None]).long()
        h = self.run_stack(self.encoder, x.permute(1, 0, 2), attn_mask, ~lat_mask, mem, mkp,
                           self.cross_block(pseg, tseg))
        dist = self.normal(self.post_mu(h).permute(1, 0, 2), self.post_sigma(h).permute(1, 0, 2))
        return dist.rsample(), dist

    def decode(self, z: torch.Tensor, mask: torch.Tensor, m: torch.Tensor, text_a: tuple,
               text_b: tuple) -> tuple:
        B, N, D = z.shape
        dev = z.device
        assert bool((m >= 1).all()), "every clip needs at least one latent of the first prompt"
        nlat = self.latent_mask(mask).sum(1)
        pos, length, has_switch, S = self.layout(m, nlat, N)
        lat_seg = (torch.arange(N, device=dev)[None] >= m[:, None]).long()
        lat = z.new_zeros(B, S, D).scatter(1, pos[..., None].expand(B, N, D), z)
        pseg = torch.zeros(B, S, dtype=torch.long, device=dev).scatter(1, pos, lat_seg)
        idx = torch.arange(S, device=dev)[None]
        is_bos = idx == 0
        is_switch = has_switch[:, None] & (idx == (1 + m)[:, None])
        pseg = torch.where(is_switch, torch.ones_like(pseg), pseg)
        x = self.embed_seq(lat, is_bos.expand(B, S), is_switch)
        mem, mkp, tseg = self.seg_words('dec', text_a, text_b)
        kpm = idx >= length[:, None]
        smask = self.causal_mask(S, dev)
        h = self.run_stack(self.decoder, x.permute(1, 0, 2), smask, kpm, mem, mkp,
                           self.cross_block(pseg, tseg)).permute(1, 0, 2)
        H = h.shape[2]
        feats = self.proj_motion(self.temporal_up(torch.gather(h, 1, pos[..., None].expand(B, N, H))))
        feats[~mask] = 0
        h_src = torch.gather(h, 1, (pos - 1).clamp(min=0)[..., None].expand(B, N, H))
        return feats, self.normal(self.prior_mu(h_src), self.prior_sigma(h_src))

    def forward(self, features: torch.Tensor, mask: torch.Tensor, m: torch.Tensor, text_a: tuple,
                text_b: tuple) -> tuple:
        z, post = self.encode(features, mask, m, text_a, text_b)
        feats, prior = self.decode(z, mask, m, text_a, text_b)
        return feats, z, post, prior


def load_checkpoint(path: str, map_location='cpu') -> MotionEVA:
    ck = torch.load(path, map_location=map_location, weights_only=True)
    model = MotionEVA(**ck['config'])
    model.load_state_dict(ck['model'])
    return model
