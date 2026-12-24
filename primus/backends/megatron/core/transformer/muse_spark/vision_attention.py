###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Core attention of the Muse Spark vision tower: bidirectional attention within segments.

The tower attends within 32x32-patch windows (``window_attention`` layers) or within each
image / video frame (``full_attention`` layers), as HF ``MuseSparkVisionAttention`` does with
``cu_seqlens``. Megatron's ``SelfAttention`` runs the QKV projection, the 2D RoPE (passed as
``rotary_pos_emb``, rotate-half) and the output projection; this module is its
``core_attention``: it reads both segmentations from :class:`MuseSparkVisionPackedSeqParams`
and picks the one of its layer.

The math is the eager reference (HF ``eager_attention_forward`` per segment):
``softmax(q k^T * scale) v`` with ``scale = head_dim ** -0.5`` (``softmax_scale`` when set),
run per segment with ``torch.nn.functional.scaled_dot_product_attention`` (a fused kernel
on GPU, the math kernel on CPU). No mask inside a segment, no dropout. Segments of one length
(the full 32x32 windows of an image, the equal partial windows at its edges, equal frames) run
as one call with the segments as extra batch entries (``batch_equal``): the same math per
segment, fewer and larger kernel launches.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule

__all__ = [
    "MuseSparkVisionPackedSeqParams",
    "MuseSparkVisionCoreAttention",
    "segment_attention",
    "segment_bounds",
]


@dataclass
class MuseSparkVisionPackedSeqParams(PackedSeqParams):
    """The tower's two segmentations of the (window-ordered) patch sequence, as Python ints
    (read once per forward on the CPU: the layers make no device copy or sync).

    ``frame_bounds``: one segment per frame (``full_attention``); ``window_bounds``: one
    segment per window (``window_attention``). ``qkv_format`` is ``"sbhd"``: Megatron's
    attention then applies the RoPE per token (no THD reshaping)."""

    frame_bounds: Optional[list] = None
    window_bounds: Optional[list] = None

    def __post_init__(self):
        parent = getattr(super(), "__post_init__", None)
        if parent is not None:
            parent()
        # checked once here (as ints), not in each of the layers
        for name in ("frame_bounds", "window_bounds"):
            bounds = getattr(self, name)
            if bounds is not None:
                setattr(self, name, segment_bounds(bounds))


def segment_bounds(cu_seqlens, total=None) -> list:
    """``cu_seqlens`` (a tensor or a sequence) as a list of ints, checked: from 0, non-decreasing,
    ending at ``total`` when given. Raises ValueError otherwise."""
    bounds = [int(x) for x in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)]
    if (
        not bounds
        or bounds[0] != 0
        or (total is not None and bounds[-1] != total)
        or any(e < a for a, e in zip(bounds, bounds[1:]))
    ):
        raise ValueError(
            f"vision attention segments {bounds[:4]}...{bounds[-1:]} must start at 0 and be non-decreasing"
            + ("" if total is None else f" and end at {total}")
        )
    return bounds


@lru_cache(maxsize=32)
def _segment_plan(bounds: tuple, device):
    """How to run the segments of ``bounds`` in few attention calls: ``(perm, inverse, groups)``,
    or None when no two segments have the same length (one call per segment is all there is).

    ``groups``: ``(offset, length, count)``, the runs of ``count`` segments of ``length`` tokens
    in the token order that puts equal-length segments together (lengths in the order of their
    first segment). ``perm`` (int64 on ``device``) gathers the tokens into that order and
    ``inverse`` undoes it; both are None when the segments already are in that order. Cached per
    ``(bounds, device)``: every layer of a forward reads the same bounds."""
    starts = {}
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end > start:
            starts.setdefault(end - start, []).append(start)
    if all(len(v) == 1 for v in starts.values()):
        return None
    groups, order, offset = [], [], 0
    for length, at in starts.items():
        groups.append((offset, length, len(at)))
        offset += length * len(at)
        order.extend(at)
    if order == sorted(order):
        return None, None, tuple(groups)
    perm = torch.cat([torch.arange(a, a + n) for n, at in starts.items() for a in at])
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(perm.numel())
    return perm.to(device), inverse.to(device), tuple(groups)


def segment_attention(query, key, value, cu_seqlens, scale, checked=False, batch_equal=True):
    """Bidirectional attention within each ``[cu[i], cu[i+1])`` segment.

    ``query`` / ``key`` / ``value``: ``[s, b, heads, head_dim]`` with as many key / value heads
    as query heads (the tower has no GQA); returns ``[s, b, heads * head_dim]``.
    ``cu_seqlens``: a tensor or a list of ints, non-decreasing, from 0 to ``s``; with
    ``checked`` a list already checked by :func:`segment_bounds` (only its end is compared
    with ``s``). ``batch_equal``: segments of one length run as one attention call (see the
    module docstring); False runs one call per segment, the eager reference."""
    s, b, nh, hd = query.shape
    if key.shape[2] != nh or value.shape[2] != nh:
        raise ValueError(
            f"vision attention: {nh} query heads but {key.shape[2]} / {value.shape[2]} key / value heads"
        )
    # the key / value shapes on both paths: SDPA would accept another length and slice silently
    if key.shape[0] != s or value.shape[0] != s or key.shape[1] != b or value.shape[1] != b:
        raise ValueError(
            f"vision attention: query is {s}x{b} (s x b), key / value are "
            f"{tuple(key.shape[:2])} / {tuple(value.shape[:2])}"
        )
    if key.shape[3] != hd or value.shape[3] != hd:
        raise ValueError(
            f"vision attention: query head_dim {hd}, key / value head_dim {key.shape[3]} / {value.shape[3]}"
        )
    if checked:
        bounds = cu_seqlens
        if not bounds:
            raise ValueError("vision attention segments are empty: need at least [0]")
        if bounds[-1] != s:
            raise ValueError(f"vision attention segments end at {bounds[-1]}, the sequence has {s} tokens")
    else:
        bounds = segment_bounds(cu_seqlens, s)
    if s == 0:
        return query.new_zeros((0, b, nh * hd))
    plan = _segment_plan(tuple(bounds), query.device) if batch_equal else None
    if plan is not None:
        return _batched_segment_attention(query, key, value, plan, scale)
    # [s, b, h, d] -> [b, h, s, d]
    q, k, v = (t.permute(1, 2, 0, 3) for t in (query, key, value))
    outs = []
    with _sdpa_backends():
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end > start:
                outs.append(
                    F.scaled_dot_product_attention(
                        q[:, :, start:end], k[:, :, start:end], v[:, :, start:end], dropout_p=0.0, scale=scale
                    )
                )
    out = torch.cat(outs, dim=2)  # [b, h, s, d]
    return out.permute(2, 0, 1, 3).reshape(s, b, nh * hd)


def _batched_segment_attention(query, key, value, plan, scale):
    """:func:`segment_attention` with one call per segment length (``plan``:
    :func:`_segment_plan`)."""
    s, b, nh, hd = query.shape
    perm, inverse, groups = plan
    if perm is not None:
        query, key, value = (t.index_select(0, perm) for t in (query, key, value))
    if len(groups) == 1:
        parts = ((query,), (key,), (value,))
    else:
        # one split per tensor: its backward is one cat, where a slice per group fills a zero
        # tensor of the whole sequence and adds it to the others'
        sizes = [length * count for _, length, count in groups]
        parts = tuple(torch.split(t, sizes) for t in (query, key, value))
    outs = []
    with _sdpa_backends():
        for i, (_, length, count) in enumerate(groups):
            # count segments of length tokens: [count * length, b, h, d] -> [b * count, h, length, d]
            q, k, v = (
                p[i]
                .reshape(count, length, b, nh, hd)
                .permute(2, 0, 3, 1, 4)
                .reshape(b * count, nh, length, hd)
                for p in parts
            )
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=scale)
            outs.append(
                out.reshape(b, count, nh, length, hd)
                .permute(1, 3, 0, 2, 4)
                .reshape(count * length, b, nh * hd)
            )
    out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
    return out if inverse is None else out.index_select(0, inverse)


def _sdpa_backends():
    """The SDPA backends of the vision attention: any, unless deterministic algorithms are on
    (``deterministic_mode``): then the math backend, whose backward is deterministic (the fused
    flash / efficient backwards accumulate with atomics on ROCm, and torch does not flag them)."""
    import contextlib

    if not torch.are_deterministic_algorithms_enabled():
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    return sdpa_kernel([SDPBackend.MATH])


class MuseSparkVisionCoreAttention(MegatronModule):
    """``core_attention`` of the vision layers (see the module docstring). Built by
    Megatron's ``SelfAttention`` (its QKV / output projections, RoPE, TP and selective
    recompute) with Megatron's core-attention arguments.

    New math: bidirectional attention within variable-length segments that differ per
    layer (windows or frames) on an ``sbhd`` sequence whose RoPE is per token (2D axial).
    Megatron's ``DotProductAttention`` has no segments (no packed sequences), and its THD
    path (``TEDotProductAttention``) re-indexes the RoPE per segment, which breaks the 2D
    positions; so this module runs the eager reference per segment.

    Cost: one ``scaled_dot_product_attention`` call per segment length and layer (equal-size
    windows and frames share a call; ``vision_batch_segments: false`` gives the eager
    reference, one call per segment), so an image with partial windows or a micro-batch of
    images of different sizes still launches several small kernels per layer; a varlen
    kernel with per-token RoPE would replace these calls."""

    def __init__(
        self,
        config,
        layer_number: int,
        attn_mask_type=None,
        attention_type: str = "self",
        attention_dropout: Optional[float] = None,
        softmax_scale: Optional[float] = None,
        cp_comm_type: Optional[str] = None,
        pg_collection=None,
        **kwargs,
    ):
        super().__init__(config=config)
        # the vision config has no context parallelism (MuseSparkVisionTransformerConfig)
        # and no attention dropout (HF: 0.0; attention_dropout is refused when set)
        if attention_dropout or config.attention_dropout:
            raise ValueError("the Muse Spark vision attention has no dropout")
        self.layer_number = layer_number
        self.window = config.is_window_layer(layer_number)
        self.batch_equal = bool(getattr(config, "vision_batch_segments", True))
        if softmax_scale is None:
            softmax_scale = config.softmax_scale
        self.scale = softmax_scale if softmax_scale is not None else config.kv_channels**-0.5

    def forward(
        self,
        query,
        key,
        value,
        attention_mask=None,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params: Optional[MuseSparkVisionPackedSeqParams] = None,
    ):
        if attention_bias is not None:
            raise ValueError("the Muse Spark vision attention takes no attention bias")
        if packed_seq_params is None:
            raise ValueError(
                "the Muse Spark vision attention needs MuseSparkVisionPackedSeqParams (its segments)"
            )
        p = packed_seq_params
        cu = p.window_bounds if self.window else p.frame_bounds
        if cu is None:
            raise ValueError(
                f"vision layer {self.layer_number}: no {'window' if self.window else 'frame'} segments"
            )
        # checked by MuseSparkVisionPackedSeqParams.__post_init__
        return segment_attention(
            query, key, value, cu, self.scale, checked=True, batch_equal=self.batch_equal
        )
