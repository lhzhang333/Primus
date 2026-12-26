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

``flash`` (``muse_spark_vision_turbo_attention``) runs the same math on Primus-Turbo's gfx1250
flash-attention kernels (FlyDSL, bf16 operands on the matrix cores with fp32 accumulation)
instead: see :func:`_flash_plan` for how the segments become the kernels' batches. The kernels
take and return bf16, so an fp32 tower's queries, keys, values and attention output are rounded
to bf16 there (its weights, residual stream and norms stay fp32).
"""

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.module import MegatronModule

__all__ = [
    "MuseSparkVisionPackedSeqParams",
    "MuseSparkVisionCoreAttention",
    "segment_attention",
    "segment_bounds",
    "flash_unavailable_reason",
]

logger = logging.getLogger(__name__)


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


def segment_attention(query, key, value, cu_seqlens, scale, checked=False, batch_equal=True, flash=False):
    """Bidirectional attention within each ``[cu[i], cu[i+1])`` segment.

    ``query`` / ``key`` / ``value``: ``[s, b, heads, head_dim]`` with as many key / value heads
    as query heads (the tower has no GQA); returns ``[s, b, heads * head_dim]``.
    ``cu_seqlens``: a tensor or a list of ints, non-decreasing, from 0 to ``s``; with
    ``checked`` a list already checked by :func:`segment_bounds` (only its end is compared
    with ``s``). ``batch_equal``: segments of one length run as one attention call (see the
    module docstring); False runs one call per segment, the eager reference. ``flash``: run on
    Primus-Turbo's gfx1250 flash-attention kernels where they apply (:func:`_flash_plan`;
    one sequence, fp32 or bf16, on a gfx1250 GPU), else as without it."""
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
    if flash:
        out = _flash_segment_attention(query, key, value, bounds, scale)
        if out is not None:
            return out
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


# ---------------------------------------------------------------------------
# Primus-Turbo's gfx1250 flash attention (``flash``)
# ---------------------------------------------------------------------------

# The kernels' head dims; the tower's (96) is zero-padded to the next one, which leaves spare
# dims for the mask of the padded keys.
_FLASH_HEAD_DIMS = (64, 128)
# The kernels take query lengths in multiples of 64 (and key lengths of 32).
_FLASH_SEQ_MULTIPLE = 64
# The kernels address q and k through 1 GiB buffer descriptors: a call's q (bf16) stays below it.
_FLASH_MAX_BYTES = 1 << 30
# What one more kernel call costs, in padded-length^2 units of attention work: the launches of
# a forward + backward and the host time around them against the kernels' rate. Segments of
# different lengths share a call (the shorter ones padded) while that is cheaper than a call of
# their own.
_FLASH_CALL_OVERHEAD = 4 * 1024 * 1024
# The first spare head dim of a padded key; the queries carry 1.0 there, so the logit of a
# padded key is this times the softmax scale: far below any real logit, its weight is exactly 0.
_FLASH_PAD_KEY = -30000.0

# The kernels' entry points once resolved: (forward, backward), or why they cannot run (a str).
_FLASH_BACKEND = None
# Where the kernels' operands live: tensors on any other device type run without them.
_FLASH_DEVICE = "cuda"


def _resolve_flash_backend():
    try:
        from primus_turbo.pytorch.core.utils import is_gfx1250
        from primus_turbo.pytorch.kernels.attention import (
            attention_flydsl_gfx1250_mha_impl as impl,
        )

        if not torch.cuda.is_available() or not is_gfx1250():
            return "no gfx1250 GPU"
        probe = torch.empty(
            1, _FLASH_SEQ_MULTIPLE, 1, _FLASH_HEAD_DIMS[0], dtype=torch.bfloat16, device="meta"
        )
        reason = impl.flydsl_gfx1250_unsupported_reason(probe, probe, probe, False)
        if reason is not None:
            return str(reason)
        return impl.flash_attn_flydsl_gfx1250_forward_impl, impl.flash_attn_flydsl_gfx1250_backward_impl
    except Exception as exc:  # noqa: BLE001 -- no Primus-Turbo, or one without these kernels
        return f"{type(exc).__name__}: {exc}"


def flash_unavailable_reason() -> Optional[str]:
    """None when Primus-Turbo's gfx1250 flash-attention kernels can run here, else why not.
    Resolved once per process; the reason is logged once."""
    global _FLASH_BACKEND
    if _FLASH_BACKEND is None:
        _FLASH_BACKEND = _resolve_flash_backend()
        if isinstance(_FLASH_BACKEND, str):
            logger.warning(
                "Muse Spark vision attention: Primus-Turbo's gfx1250 flash attention is not used "
                f"({_FLASH_BACKEND}); the segments run with scaled_dot_product_attention"
            )
    return _FLASH_BACKEND if isinstance(_FLASH_BACKEND, str) else None


def _flash_head_dim(head_dim: int) -> Optional[int]:
    """The kernel head dim for the tower's: the next one above it (at least one spare dim, for
    the padded keys' mask), None when there is none."""
    for dim in _FLASH_HEAD_DIMS:
        if head_dim < dim:
            return dim
    return None


class _FlashCall(NamedTuple):
    """One kernel call: ``count`` segments as its batch, each ``length`` rows."""

    count: int
    length: int  # the segments' padded length, a multiple of _FLASH_SEQ_MULTIPLE
    offset: int  # the first token, when the call reads the sequence in place (rows is None)
    rows: Optional[torch.Tensor]  # [count * length] int64: each row's token, the pad row for padding


class _FlashPlan(NamedTuple):
    calls: tuple
    # [tokens] int64: each token's row among the calls' rows (in call order); None: they are the tokens
    out_rows: Optional[torch.Tensor]
    pad_row: bool  # a call pads: q / k / v get one more row, the pad row


@lru_cache(maxsize=64)
def _flash_plan(bounds: tuple, heads: int, kernel_dim: int, device):
    """How the segments of ``bounds`` run on the flash-attention kernels: a :class:`_FlashPlan`,
    or None when a segment is too long for one call.

    The kernels take equal-length sequences as a batch ``[count, length, heads, kernel_dim]``
    with ``length`` a multiple of 64. Each segment is padded to such a length; a padded key
    carries ``_FLASH_PAD_KEY`` in a spare head dim, which removes it from every softmax, and a
    padded query's row is dropped. Segments of different padded lengths share a call, padded
    to the longest, when that costs less than another call (``_FLASH_CALL_OVERHEAD``): the
    partition of the sorted lengths into runs that minimises calls * overhead + rows * length.
    A call whose segments are full and adjacent reads the sequence in place; any other call
    gathers its rows (``rows``), and ``out_rows`` gathers the tokens back. Cached per
    ``(bounds, heads, kernel_dim, device)``: every layer of a forward reads the same bounds."""
    step = _FLASH_SEQ_MULTIPLE
    total = bounds[-1]
    segments = [(a, e - a) for a, e in zip(bounds[:-1], bounds[1:]) if e > a]

    def padded(n):
        return -(-n // step) * step

    counts = {}
    for _, n in segments:
        counts[padded(n)] = counts.get(padded(n), 0) + 1
    lengths = sorted(counts)
    # best[j]: the cheapest way to run the j shortest lengths; a run i..j-1 is one call of lengths[j-1]
    best, cut = [0.0], [0]
    for j in range(1, len(lengths) + 1):
        best.append(float("inf"))
        cut.append(0)
        rows = 0
        for i in range(j - 1, -1, -1):
            rows += counts[lengths[i]]
            cost = best[i] + _FLASH_CALL_OVERHEAD + rows * lengths[j - 1] ** 2
            if cost < best[j]:
                best[j], cut[j] = cost, i
    call_length, j = {}, len(lengths)
    while j > 0:
        for i in range(cut[j], j):
            call_length[lengths[i]] = lengths[j - 1]
        j = cut[j]
    groups = {}
    for start, n in segments:
        groups.setdefault(call_length[padded(n)], []).append((start, n))
    max_rows = _FLASH_MAX_BYTES // (2 * kernel_dim * heads)
    calls, placed, base = [], [], 0
    for length in sorted(groups):
        most = max_rows // length
        if most == 0:
            return None
        group = groups[length]
        for first in range(0, len(group), most):
            chunk = group[first : first + most]
            in_place = all(n == length for _, n in chunk) and all(
                b[0] == a[0] + length for a, b in zip(chunk, chunk[1:])
            )
            rows = None
            if not in_place:
                rows = torch.full((len(chunk), length), total, dtype=torch.int64)
                for i, (start, n) in enumerate(chunk):
                    rows[i, :n] = torch.arange(start, start + n)
                rows = rows.reshape(-1).to(device)
            calls.append(_FlashCall(len(chunk), length, chunk[0][0], rows))
            placed.extend((start, n, base + i * length) for i, (start, n) in enumerate(chunk))
            base += len(chunk) * length
    if len(calls) == 1 and calls[0].rows is None:
        out_rows = None  # one in-place call: its rows are the tokens
    else:
        out_rows = torch.empty(total, dtype=torch.int64)
        for start, n, row in placed:
            out_rows[start : start + n] = torch.arange(row, row + n)
        out_rows = out_rows.to(device)
    return _FlashPlan(tuple(calls), out_rows, any(c.rows is not None for c in calls))


def _flash_tokens(parts, plan, head_dim, dtype):
    """The calls' row tensors ``[rows, heads, kernel_dim]`` as ``[tokens, heads, head_dim]`` in
    ``dtype``: a new tensor."""
    rows = parts[0] if len(parts) == 1 else torch.cat(parts)
    rows = rows[:, :, :head_dim]
    if plan.out_rows is not None:
        rows = rows.index_select(0, plan.out_rows)
        return rows if rows.dtype == dtype else rows.to(dtype)
    return rows.contiguous() if rows.dtype == dtype else rows.to(dtype)


class _SegmentFlashAttention(torch.autograd.Function):
    """Segment attention on the flash-attention kernels: ``[tokens, heads, head_dim]`` query /
    key / value (fp32 or bf16) to the attention output, same shape and dtype.

    Forward: q / k / v as bf16 with the head dim zero-padded to the kernels' (one copy each),
    then per call (:func:`_flash_plan`) a view or a row gather and the forward kernel. With a
    pad row: the queries carry 1.0 in the spare dims and the pad row's key ``_FLASH_PAD_KEY``
    in the first of them, so a padded key gets weight 0 in every real query's softmax and real
    keys are untouched (their spare dims are 0). Backward: the output gradient packed the same
    way (zero in the pad row, so a padded query passes nothing on), the backward kernels, and
    the real rows of dq / dk / dv gathered back: every token is one row of one call, so no
    scatter-add is needed. Padded keys take no gradient (their weights are 0)."""

    @staticmethod
    def forward(ctx, query, key, value, plan, scale, kernel_dim, backend):
        s, nh, hd = query.shape
        pad = (0, kernel_dim - hd, 0, 0, 0, 1) if plan.pad_row else (0, kernel_dim - hd)
        q = F.pad(query.to(torch.bfloat16), pad, value=1.0 if plan.pad_row else 0.0)
        k = F.pad(key.to(torch.bfloat16), pad)
        v = F.pad(value.to(torch.bfloat16), pad)
        if plan.pad_row:
            k[s, :, hd] = _FLASH_PAD_KEY
        saved, outs = [], []
        for call in plan.calls:
            shape = (call.count, call.length, nh, kernel_dim)
            if call.rows is None:
                end = call.offset + call.count * call.length
                qc, kc, vc = (t[call.offset : end].view(shape) for t in (q, k, v))
            else:
                qc, kc, vc = (t.index_select(0, call.rows).view(shape) for t in (q, k, v))
            out, lse = backend[0](qc, kc, vc, scale, False, -1)
            saved.append((qc, kc, vc, out, lse))
            outs.append(out.view(-1, nh, kernel_dim))
        # with the saved tensors, not as attributes of ctx: a backward without retain_graph
        # releases them, where attributes would live as long as the graph does
        ctx.save_for_backward(*(t for call in saved for t in call))
        ctx.plan, ctx.scale, ctx.backend = plan, scale, backend
        ctx.sizes = (hd, kernel_dim, query.dtype)
        return _flash_tokens(outs, plan, hd, query.dtype)

    @staticmethod
    def backward(ctx, dout):
        plan = ctx.plan
        hd, kernel_dim, dtype = ctx.sizes
        nh = dout.shape[1]
        pad = (0, kernel_dim - hd, 0, 0, 0, 1) if plan.pad_row else (0, kernel_dim - hd)
        d = F.pad(dout.to(torch.bfloat16), pad)
        grads = ([], [], [])
        saved = ctx.saved_tensors
        for i, call in enumerate(plan.calls):
            qc, kc, vc, out, lse = saved[5 * i : 5 * i + 5]
            shape = (call.count, call.length, nh, kernel_dim)
            if call.rows is None:
                dc = d[call.offset : call.offset + call.count * call.length].view(shape)
            else:
                dc = d.index_select(0, call.rows).view(shape)
            for parts, g in zip(grads, ctx.backend[1](dc, qc, kc, vc, out, lse, ctx.scale, False, False, -1)):
                parts.append(g.view(-1, nh, kernel_dim))
        dq, dk, dv = (_flash_tokens(parts, plan, hd, dtype) for parts in grads)
        return dq, dk, dv, None, None, None, None


def _flash_segment_attention(query, key, value, bounds, scale):
    """:func:`segment_attention` on the flash-attention kernels, or None when they do not apply
    (more than one sequence in the batch, a dtype other than fp32 / bf16, tensors that are not
    on the GPU, a head dim without a kernel, kernels that cannot run here, a segment too long
    for one call)."""
    s, b, nh, hd = query.shape
    if b != 1 or query.dtype not in (torch.float32, torch.bfloat16):
        return None
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return None
    if query.device.type != _FLASH_DEVICE or key.device != query.device or value.device != query.device:
        return None
    kernel_dim = _flash_head_dim(hd)
    if kernel_dim is None or flash_unavailable_reason() is not None:
        return None
    plan = _flash_plan(tuple(bounds), nh, kernel_dim, query.device)
    if plan is None:
        return None
    out = _SegmentFlashAttention.apply(
        query.reshape(s, nh, hd),
        key.reshape(s, nh, hd),
        value.reshape(s, nh, hd),
        plan,
        float(scale),
        kernel_dim,
        _FLASH_BACKEND,
    )
    return out.view(s, b, nh * hd)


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
    images of different sizes still launches several small kernels per layer.
    ``vision_turbo_attention`` (``muse_spark_vision_turbo_attention``) runs the segments on
    Primus-Turbo's gfx1250 flash-attention kernels instead, usually one call per layer
    (:func:`_flash_plan`); where they do not apply the layer runs as above."""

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
        self.flash = bool(getattr(config, "vision_turbo_attention", False))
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
            query, key, value, cu, self.scale, checked=True, batch_equal=self.batch_equal, flash=self.flash
        )
