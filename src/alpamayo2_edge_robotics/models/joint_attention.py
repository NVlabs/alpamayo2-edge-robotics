# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention shared by the backbone and the action expert.

The backbone and the expert are decoders of equal depth and key/value head geometry. At
every depth the backbone attends causally to its own tokens, and the expert attends to the
backbone's keys and values of that depth followed by its own. The backbone never sees the
expert, so its keys and values are computed once per observation and reused by every
denoising step.

Rows of a batch are packed end to end without padding. ``cu_seqlens`` holds the cumulative
row lengths, so row ``i`` owns tokens ``cu_seqlens[i]:cu_seqlens[i + 1]``.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers.models.cosmos3_edge.modeling_cosmos3_edge import apply_rotary_pos_emb


def _flash_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, causal: bool, scale: float):
    from flash_attn import flash_attn_varlen_func

    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max()),
        max_seqlen_k=int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max()),
        softmax_scale=scale,
        causal=causal,
    )


def _sdpa_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, causal: bool, scale: float):
    out = torch.empty_like(q)
    groups = q.shape[1] // k.shape[1]
    for row in range(cu_seqlens_q.shape[0] - 1):
        queries = slice(cu_seqlens_q[row], cu_seqlens_q[row + 1])
        keys = slice(cu_seqlens_k[row], cu_seqlens_k[row + 1])
        # (tokens, heads, width) -> (1, heads, tokens, width), repeating each key head for
        # the query heads that share it.
        attended = F.scaled_dot_product_attention(
            q[queries].transpose(0, 1)[None],
            k[keys].transpose(0, 1).repeat_interleave(groups, dim=0)[None],
            v[keys].transpose(0, 1).repeat_interleave(groups, dim=0)[None],
            is_causal=causal,
            scale=scale,
        )
        out[queries] = attended[0].transpose(0, 1)
    return out


ATTENTION: dict[str, Callable[..., torch.Tensor]] = {
    "flash_attention_2": _flash_attention,
    "sdpa": _sdpa_attention,
}
"""Kernels by Transformers ``attn_implementation`` name. FlashAttention needs BF16 or FP16."""


@dataclass
class PrefixCache:
    """The backbone's rotated keys and values at every depth for one packed batch."""

    keys_values: list[tuple[torch.Tensor, torch.Tensor]]
    cu_seqlens: torch.Tensor


def _project(layer: torch.nn.Module, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Return the layer's rotated queries and keys, and its values, as (tokens, heads, width)."""
    attention = layer.self_attn
    normed = layer.input_layernorm(hidden)
    tokens = normed.shape[0]
    q = attention.q_proj(normed).view(tokens, -1, attention.head_dim)
    k = attention.k_proj(normed).view(tokens, -1, attention.head_dim)
    v = attention.v_proj(normed).view(tokens, -1, attention.head_dim)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
    # Rotation can promote the projections to FP32; the kernels take the parameter dtype.
    return q.to(v.dtype), k.to(v.dtype), v


def _residual(layer: torch.nn.Module, hidden: torch.Tensor, attended: torch.Tensor):
    hidden = hidden + layer.self_attn.o_proj(attended.reshape(attended.shape[0], -1))
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


def encode_prefix(
    layers: Sequence[torch.nn.Module],
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cu_seqlens: torch.Tensor,
    kernel: str,
) -> PrefixCache:
    """Run the backbone over its packed tokens and keep each depth's keys and values."""
    attend = ATTENTION[kernel]
    keys_values = []
    for layer in layers:
        q, k, v = _project(layer, hidden, cos, sin)
        keys_values.append((k, v))
        if len(keys_values) == len(layers):
            break  # Nothing reads the last layer's output.
        attended = attend(q, k, v, cu_seqlens, cu_seqlens, True, layer.self_attn.scaling)
        hidden = _residual(layer, hidden, attended)
    return PrefixCache(keys_values, cu_seqlens)


def decode_with_prefix(
    layers: Sequence[torch.nn.Module],
    hidden: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cu_seqlens: torch.Tensor,
    prefix: PrefixCache,
    kernel: str,
) -> torch.Tensor:
    """Run the expert over its packed tokens; each row attends to its prefix and to itself."""
    attend = ATTENTION[kernel]
    if len(layers) != len(prefix.keys_values):
        raise ValueError("The expert and the backbone must have the same depth")
    device = cu_seqlens.device
    prefix_tokens = int(prefix.cu_seqlens[-1])
    index = torch.cat(
        [
            torch.arange(start, end, device=device)
            for row in range(cu_seqlens.shape[0] - 1)
            for start, end in (
                (int(prefix.cu_seqlens[row]), int(prefix.cu_seqlens[row + 1])),
                (prefix_tokens + int(cu_seqlens[row]), prefix_tokens + int(cu_seqlens[row + 1])),
            )
        ]
    )
    cu_seqlens_k = prefix.cu_seqlens + cu_seqlens
    for layer, (prefix_k, prefix_v) in zip(layers, prefix.keys_values, strict=True):
        q, k, v = _project(layer, hidden, cos, sin)
        k = torch.cat([prefix_k, k])[index]
        v = torch.cat([prefix_v, v])[index]
        attended = attend(q, k, v, cu_seqlens, cu_seqlens_k, False, layer.self_attn.scaling)
        hidden = _residual(layer, hidden, attended)
    return hidden
