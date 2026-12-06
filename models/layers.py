# Parts derived from Wan2.2 and T2M-GPT (Apache 2.0) through CMDM and modified; see THIRD_PARTY_NOTICES.txt.
import copy
import math
from typing import Optional

import torch
import torch.nn as nn

_ROPE_CACHE: dict = {}


def rope_freqs(seq_len: int, head_dim: int, device: torch.device, theta: float = 10000.0) -> torch.Tensor:
    assert head_dim % 2 == 0, f"RoPE needs an even head dimension, got {head_dim}."
    key = (head_dim, theta, str(device))
    cached = _ROPE_CACHE.get(key)
    if cached is None or cached.shape[0] < seq_len:
        length = max(seq_len, 512, 0 if cached is None else cached.shape[0] * 2)
        exponent = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
        angles = torch.outer(torch.arange(length, dtype=torch.float32, device=device),
                             torch.pow(torch.tensor(theta, device=device), -exponent))
        cached = torch.polar(torch.ones_like(angles), angles)
        _ROPE_CACHE[key] = cached
    return cached[:seq_len]


def rope_apply(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    b, h, s, d = x.shape
    xc = torch.view_as_complex(x.float().reshape(b, h, s, d // 2, 2))
    out = torch.view_as_real(xc * freqs.view(1, 1, s, -1)).flatten(3)
    return out.type_as(x)


class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).type_as(x) * self.weight


class RoPEAttention(nn.Module):

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0, theta: float = 10000.0) -> None:
        super().__init__()
        assert d_model % nhead == 0, f"d_model {d_model} is not divisible by nhead {nhead}."
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        assert self.head_dim % 2 == 0, f"RoPE needs an even head dimension, got {self.head_dim}."
        self.theta = theta
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.norm_q = RMSNorm(d_model)
        self.norm_k = RMSNorm(d_model)

    def project_qk(self, query: torch.Tensor, key: torch.Tensor) -> tuple:
        return self.norm_q(self.q_proj(query)), self.norm_k(self.k_proj(key))

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        s, b, _ = x.shape
        return x.view(s, b, self.nhead, self.head_dim).permute(1, 2, 0, 3)

    @staticmethod
    def _merge_masks(attn_mask: Optional[torch.Tensor],
                     key_padding_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        merged = None
        if attn_mask is not None:
            if attn_mask.dim() == 3:
                merged = attn_mask.unsqueeze(1)
            else:
                merged = attn_mask.unsqueeze(0).unsqueeze(0)
        if key_padding_mask is not None:
            kp = key_padding_mask.unsqueeze(1).unsqueeze(1)
            merged = kp if merged is None else (merged | kp)
        return merged

    def memory_kv(self, memory: torch.Tensor) -> tuple:
        return self._heads(self.norm_k(self.k_proj(memory))), self._heads(self.v_proj(memory))

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, rope: bool = True,
                attn_mask: Optional[torch.Tensor] = None, key_padding_mask: Optional[torch.Tensor] = None,
                kv: Optional[tuple] = None) -> torch.Tensor:
        sq, bs, _ = query.shape
        if kv is None:
            qp, kp = self.project_qk(query, key)
            q = self._heads(qp)
            k = self._heads(kp)
            v = self._heads(self.v_proj(value))
        else:
            q, (k, v) = self._heads(self.norm_q(self.q_proj(query))), kv
        if rope:
            q = rope_apply(q, rope_freqs(q.shape[2], self.head_dim, q.device, self.theta))
            k = rope_apply(k, rope_freqs(k.shape[2], self.head_dim, k.device, self.theta))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self._merge_masks(attn_mask, key_padding_mask)
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        attn = self.attn_drop(scores.softmax(dim=-1))
        out = torch.matmul(attn, v)
        out = out.permute(2, 0, 1, 3).reshape(sq, bs, self.d_model)
        return self.out_proj(out)

    def cached(self, h: torch.Tensor, cache: tuple, pos: torch.Tensor, n_keys: int,
               attn_window: Optional[int] = None, key_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        if key_pos is not None:
            return self.cached_ring(h, cache, pos, key_pos, attn_window)
        qp, kp = self.project_qk(h, h)
        q, k, v = self._heads(qp), self._heads(kp), self._heads(self.v_proj(h))
        fr = rope_freqs(cache[0].shape[2], self.head_dim, h.device, self.theta)[pos][:, None]

        def rot(x):
            r_, h_, k_, d_ = x.shape
            return torch.view_as_real(torch.view_as_complex(x.float().reshape(r_, h_, k_, d_ // 2, 2)) * fr) \
                .flatten(3).type_as(x)
        q, k = rot(q), rot(k)
        idx = pos[:, None, :, None].expand(-1, k.shape[1], -1, k.shape[3])
        cache[0].scatter_(2, idx, k)
        cache[1].scatter_(2, idx, v)
        keys = torch.arange(n_keys, device=h.device)
        block = keys[None, None] > pos[:, :, None]
        if attn_window is not None:
            block |= keys[None, None] <= pos[:, :, None] - attn_window
        scores = torch.matmul(q, cache[0][:, :, :n_keys].transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(block[:, None], float('-inf'))
        out = torch.matmul(scores.softmax(dim=-1), cache[1][:, :, :n_keys])
        return self.out_proj(out.permute(2, 0, 1, 3).reshape(h.shape[0], h.shape[1], self.d_model))

    def cached_ring(self, h: torch.Tensor, cache: tuple, pos: torch.Tensor, key_pos: torch.Tensor,
                    attn_window: Optional[int] = None) -> torch.Tensor:
        qp, kp = self.project_qk(h, h)
        q, k, v = self._heads(qp), self._heads(kp), self._heads(self.v_proj(h))
        fr = rope_freqs(int(pos.max()) + 1, self.head_dim, h.device, self.theta)[pos][:, None]

        def rot(x):
            r_, h_, k_, d_ = x.shape
            return torch.view_as_real(torch.view_as_complex(x.float().reshape(r_, h_, k_, d_ // 2, 2)) * fr) \
                .flatten(3).type_as(x)
        q, k = rot(q), rot(k)
        idx = (pos % cache[0].shape[2])[:, None, :, None].expand(-1, k.shape[1], -1, k.shape[3])
        cache[0].scatter_(2, idx, k)
        cache[1].scatter_(2, idx, v)
        keys, query = key_pos[:, None, :], pos[:, :, None]
        block = (keys < 0) | (keys > query)
        if attn_window is not None:
            block |= keys <= query - attn_window
        scores = torch.matmul(q, cache[0].transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(block[:, None], float('-inf'))
        out = torch.matmul(scores.softmax(dim=-1), cache[1])
        return self.out_proj(out.permute(2, 0, 1, 3).reshape(h.shape[0], h.shape[1], self.d_model))


class FeedForward(nn.Module):

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class DecoderLayer(nn.Module):

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float, norm_eps: float = 1e-5,
                 theta: float = 10000.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.self_attn = RoPEAttention(d_model, nhead, dropout, theta)
        self.multihead_attn = RoPEAttention(d_model, nhead, dropout, theta)
        self.ffn = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model, eps=norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None, tgt_key_padding_mask: Optional[torch.Tensor] = None,
                memory_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(tgt)
        tgt = tgt + self.dropout1(self.self_attn(h, h, h, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask))
        h = self.norm2(tgt)
        tgt = tgt + self.dropout2(self.multihead_attn(h, memory, memory, rope=False, attn_mask=memory_mask,
                                                      key_padding_mask=memory_key_padding_mask))
        return tgt + self.dropout3(self.ffn(self.norm3(tgt)))

    def cached(self, x: torch.Tensor, cache: tuple, pos: torch.Tensor, n_keys: int, memory: torch.Tensor,
               memory_mask: torch.Tensor, memory_key_padding_mask: torch.Tensor,
               attn_window: Optional[int] = None, memory_kv: Optional[tuple] = None,
               key_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.self_attn.cached(self.norm1(x), cache, pos, n_keys, attn_window, key_pos)
        x = x + self.multihead_attn(self.norm2(x), memory, memory, rope=False, attn_mask=memory_mask,
                                    key_padding_mask=memory_key_padding_mask, kv=memory_kv)
        return x + self.ffn(self.norm3(x))


class SkipTransformer(nn.Module):

    def __init__(self, layer: DecoderLayer, num_layers: int, norm: nn.Module) -> None:
        super().__init__()
        assert num_layers % 2 == 1
        self.d_model = layer.d_model
        self.num_layers = num_layers
        self.norm = norm
        num_block = (num_layers - 1) // 2
        self.input_blocks = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_block)])
        self.middle_block = copy.deepcopy(layer)
        self.output_blocks = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_block)])
        linear = nn.Linear(2 * self.d_model, self.d_model)
        self.linear_blocks = nn.ModuleList([copy.deepcopy(linear) for _ in range(num_block)])
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def layers(self) -> list:
        return list(self.input_blocks) + [self.middle_block] + list(self.output_blocks)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None, tgt_key_padding_mask: Optional[torch.Tensor] = None,
                memory_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        kw = dict(tgt_mask=tgt_mask, memory_mask=memory_mask, tgt_key_padding_mask=tgt_key_padding_mask,
                  memory_key_padding_mask=memory_key_padding_mask)
        x = tgt
        xs = []
        for module in self.input_blocks:
            x = module(x, memory, **kw)
            xs.append(x)
        x = self.middle_block(x, memory, **kw)
        for module, linear in zip(self.output_blocks, self.linear_blocks):
            x = torch.cat([x, xs.pop()], dim=-1)
            x = linear(x)
            x = module(x, memory, **kw)
        return self.norm(x)

    def cached(self, x: torch.Tensor, caches: list, pos: torch.Tensor, n_keys: int, memory: torch.Tensor,
               memory_mask: torch.Tensor, memory_key_padding_mask: torch.Tensor,
               attn_window: Optional[int] = None, memory_kv: Optional[list] = None,
               key_pos: Optional[torch.Tensor] = None) -> torch.Tensor:
        layers = self.layers()
        nb = len(self.input_blocks)
        args = (memory, memory_mask, memory_key_padding_mask, attn_window)
        kv = memory_kv or [None] * len(layers)
        xs = []
        for i in range(nb):
            x = layers[i].cached(x, caches[i], pos, n_keys, *args, kv[i], key_pos)
            xs.append(x)
        x = layers[nb].cached(x, caches[nb], pos, n_keys, *args, kv[nb], key_pos)
        for j, linear in enumerate(self.linear_blocks):
            x = linear(torch.cat([x, xs.pop()], dim=-1))
            x = layers[nb + 1 + j].cached(x, caches[nb + 1 + j], pos, n_keys, *args, kv[nb + 1 + j], key_pos)
        return self.norm(x)


class CausalConv1d(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1,
                 dilation: int = 1) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation + (1 - stride)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=0, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TemporalDown(nn.Module):

    def __init__(self, hidden_dim: int, n_levels: int, stride: int) -> None:
        super().__init__()
        blocks = [CausalConv1d(hidden_dim, hidden_dim, 3, 1, 1), nn.GELU()]
        for _ in range(n_levels):
            blocks += [CausalConv1d(hidden_dim, hidden_dim, stride * 2, stride, 1), nn.GELU()]
        blocks.append(CausalConv1d(hidden_dim, hidden_dim, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.permute(0, 2, 1)).permute(0, 2, 1)


class NearestUpsample1d(nn.Upsample):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.bfloat16:
            return x.repeat_interleave(int(self.scale_factor), dim=-1)
        return super().forward(x)


class TemporalUp(nn.Module):

    def __init__(self, hidden_dim: int, n_levels: int, stride: int) -> None:
        super().__init__()
        blocks = [CausalConv1d(hidden_dim, hidden_dim, 3, 1, 1), nn.GELU()]
        for _ in range(n_levels):
            blocks += [NearestUpsample1d(scale_factor=stride, mode='nearest'),
                       CausalConv1d(hidden_dim, hidden_dim, 3, 1, 1), nn.GELU()]
        blocks.append(CausalConv1d(hidden_dim, hidden_dim, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.permute(0, 2, 1)).permute(0, 2, 1)
