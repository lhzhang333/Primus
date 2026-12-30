###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark logit soft-cap ``cap * tanh(x * m / cap)`` as Triton kernels, bitwise the eager ops.

The eager soft-cap (HF order) rounds each step to the logits' dtype::

    t1 = round(x * m);  t2 = round(t1 / cap);  t3 = round(tanh(t2));  z = round(t3 * cap)

and its autograd::

    g1 = round(g * cap);  g2 = round(g1 * round(1 - t3 * t3));  g3 = round(g2 / cap);  dx = round(g3 * m)

(``aten.tanh_backward`` rounds ``1 - t3 * t3`` before the product on some builds, e.g. gfx1250 / ROCm torch
2.14 nightly; others compute ``g1 * (1 - t3 * t3)`` in fp32 and round once. :func:`tanh_backward_rounds`
probes the installed torch once per device and the kernels follow it).

The two divisions by ``cap`` are ``aten.div`` by a scalar, which torch's GPU kernel computes as the product with
``fl32(1 / cap)`` (its CPU kernel divides): that is not the correctly rounded quotient for every ``cap`` (0.3: 1008
of the 65536 bf16 values differ; 20: none). Each is one function of a bf16 value, so :func:`cap_reciprocal` runs
the kernels' product against the eager division on all 65536 of them, once per ``cap`` and device: where they agree
the kernels multiply (the correctly rounded division is about a third of their time on gfx1250), else they divide.

* :func:`fused_softcap`: one kernel per pass (the forward writes z, the backward recomputes t3 from x).
* :func:`softcap_cross_entropy`: the soft-cap folded into the deferred TE cross entropy
  (``te_patches/cross_entropy_deferred_patches.py``, or a TE that defers its gradient itself: the same
  statistics and rounding). The forward reads x and never writes z; the backward
  chains the cross-entropy gradient of z (rounded like the installed TE: ``round_once``, as the deferred cross
  entropy decides) through the soft-cap backward and writes dx over x. Loss and dx are bitwise those of the
  soft-cap followed by the deferred cross entropy: the reductions keep TE's geometry, and both passes compute z
  like :func:`fused_softcap`, whose one-time check against the eager ops covers every bf16 value.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from primus.backends.megatron.core.fusions import bitwise_check
from primus.backends.megatron.patches.te_patches.cross_entropy_deferred_patches import (
    IGNORE_INDEX,
    MAX_BLOCK,
    NUM_WARPS,
)

__all__ = [
    "fused_softcap",
    "softcap_cross_entropy",
    "softcap_cross_entropy_matches",
    "softcap_matches_eager",
    "cap_reciprocal",
    "tanh_backward_rounds",
]

# elementwise passes: the launch config changes no value
ELEMENTWISE_BLOCK = 2048
SOFTCAP_NUM_WARPS = 4
CE_GRAD_NUM_WARPS = 16
# bf16 aten.tanh_backward is wrong past the last multiple of 4096 elements on gfx1250 (ROCm torch 2.14
# nightly), so the eager reference of the one-time check only sees whole 4096-element blocks
CHECK_BLOCK = 4096
CHECK_ELEMENTS = 64 * CHECK_BLOCK
# leading sequence positions the cross-entropy check takes from the real logits
CHECK_ROWS = 16

_TANH_BWD_ROUNDS = {}
_RECIPROCALS = {}


def tanh_backward_rounds(device) -> bool:
    """Whether bf16 ``aten.tanh_backward`` on ``device`` rounds ``1 - t * t`` to bf16 before the product (else it
    computes ``g * (1 - t * t)`` in fp32 and rounds once). Probed once per device on one whole 4096-element block.
    """
    device = torch.device(device)
    rounds = _TANH_BWD_ROUNDS.get(device)
    if rounds is None:
        t = torch.tanh(3 * bitwise_check.randn((CHECK_BLOCK,), device, seed=1)).bfloat16()
        g = (20 * bitwise_check.randn((CHECK_BLOCK,), device, seed=2)).bfloat16()
        eager = torch.ops.aten.tanh_backward(g, t)
        tf = t.float()
        once = (g.float() * (1 - tf * tf)).bfloat16()
        rounds = _TANH_BWD_ROUNDS[device] = not torch.equal(eager, once)
    return rounds


@triton.jit
def _div_cap(v, cap, inv, MUL_INV: tl.constexpr):
    # the eager bf16(v / cap) of a bf16 value v, as fp32; MUL_INV: it is the product with inv (cap_reciprocal)
    if MUL_INV:
        q = v * inv
    else:
        q = tl.math.div_rn(v, cap)
    return q.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _div_cap_kernel(V, Q, n, cap, inv, MUL_INV: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(V + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Q + offs, _div_cap(v, cap, inv, MUL_INV).to(tl.bfloat16), mask=mask)


def _every_bf16(device) -> torch.Tensor:
    """All 65536 bf16 values (16 whole 4096-element blocks), in the order of their bit patterns."""
    return torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)


def cap_reciprocal(cap: float, device) -> float:
    """``fl32(1 / cap)`` where the kernels' product of a bf16 value with it has the bits of the eager division by
    ``cap`` on ``device`` for all 65536 bf16 values (decided once per ``cap`` and device by running both), so
    the kernels multiply; else 0.0: they divide, correctly rounded."""
    cap = float(cap)
    inv = _RECIPROCALS.get(cap)
    if inv is None:
        inv = float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(cap, dtype=torch.float32))
        inv = _RECIPROCALS[cap] = inv if math.isfinite(inv) else 0.0
    if inv == 0.0:
        return 0.0
    device = torch.device(device)

    def product():
        v = _every_bf16(device)
        q = torch.empty_like(v)
        with torch.cuda.device(device):
            _div_cap_kernel[(triton.cdiv(65536, ELEMENTWISE_BLOCK),)](
                v, q, 65536, cap, inv, MUL_INV=True, BLOCK=ELEMENTWISE_BLOCK, num_warps=SOFTCAP_NUM_WARPS
            )
        return [q]

    ok = bitwise_check.passed(
        "muse_spark_softcap_reciprocal", product, lambda: [_every_bf16(device) / cap], key=(cap, device)
    )
    return inv if ok else 0.0


@triton.jit
def _softcap_z(x, m, cap, inv, MUL_INV: tl.constexpr):
    t1 = (x * m).to(tl.bfloat16).to(tl.float32)
    t2 = _div_cap(t1, cap, inv, MUL_INV)
    t3 = libdevice.tanh(t2).to(tl.bfloat16).to(tl.float32)
    return t3, (t3 * cap).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _softcap_dx(g, t3, m, cap, inv, ROUND_DT: tl.constexpr, MUL_INV: tl.constexpr):
    g1 = (g * cap).to(tl.bfloat16).to(tl.float32)
    dt = 1.0 - t3 * t3
    if ROUND_DT:
        dt = dt.to(tl.bfloat16).to(tl.float32)
    g2 = (g1 * dt).to(tl.bfloat16).to(tl.float32)
    g3 = _div_cap(g2, cap, inv, MUL_INV)
    return (g3 * m).to(tl.bfloat16)


@triton.jit
def _softcap_fwd_kernel(X, Z, n, m, cap, inv, MUL_INV: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    _, z = _softcap_z(x, m, cap, inv, MUL_INV)
    tl.store(Z + offs, z.to(tl.bfloat16), mask=mask)


@triton.jit
def _softcap_bwd_kernel(
    X, G, DX, n, m, cap, inv, ROUND_DT: tl.constexpr, MUL_INV: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    t3, _ = _softcap_z(x, m, cap, inv, MUL_INV)
    tl.store(DX + offs, _softcap_dx(g, t3, m, cap, inv, ROUND_DT, MUL_INV), mask=mask)


class _FusedSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, m, cap):
        x = x.contiguous()
        z = torch.empty_like(x)
        n = x.numel()
        inv = cap_reciprocal(cap, x.device)
        with torch.cuda.device(x.device):
            _softcap_fwd_kernel[(triton.cdiv(n, ELEMENTWISE_BLOCK),)](
                x, z, n, m, cap, inv, MUL_INV=inv != 0.0, BLOCK=ELEMENTWISE_BLOCK, num_warps=SOFTCAP_NUM_WARPS
            )
        ctx.save_for_backward(x)
        ctx.m, ctx.cap = m, cap
        return z

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        g = g.contiguous()
        dx = torch.empty_like(x)
        n = x.numel()
        inv = cap_reciprocal(ctx.cap, x.device)
        with torch.cuda.device(x.device):
            _softcap_bwd_kernel[(triton.cdiv(n, ELEMENTWISE_BLOCK),)](
                x, g, dx, n, ctx.m, ctx.cap, inv, ROUND_DT=tanh_backward_rounds(x.device), MUL_INV=inv != 0.0,
                BLOCK=ELEMENTWISE_BLOCK, num_warps=SOFTCAP_NUM_WARPS,
            )  # fmt: skip
        return dx, None, None


def fused_softcap(x: torch.Tensor, m: float, cap: float) -> torch.Tensor:
    """``cap * tanh(x * m / cap)`` of bf16 CUDA logits, bitwise the eager ops (forward and gradient)."""
    return _FusedSoftcap.apply(x, float(m), float(cap))


@triton.jit
def _softcap_ce_stats_kernel(
    X, Y, STATS, LOSS, n_cols, m, cap, inv, IGNORE: tl.constexpr, MUL_INV: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    X += row * n_cols
    y = tl.load(Y + row)
    # the deferred cross entropy's fp32 online recurrence, exp and reduction geometry, over z
    mx = float("-inf")
    d = 0.0
    for i in range(0, n_cols, BLOCK):
        offsets = i + tl.arange(0, BLOCK)
        mask = offsets < n_cols
        x = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
        _, z = _softcap_z(x, m, cap, inv, MUL_INV)
        z = tl.where(mask, z, float("-inf"))
        m_new = tl.maximum(mx, tl.max(z))
        d = d * tl.exp(mx - m_new) + tl.sum(tl.exp(z - m_new))
        mx = m_new
    tl.store(STATS + row * 2, mx)
    tl.store(STATS + row * 2 + 1, d)
    valid = (y >= 0) & (y < n_cols)
    xy = tl.load(X + y, valid, other=0.0).to(tl.float32)
    _, zy = _softcap_z(xy, m, cap, inv, MUL_INV)
    zy = tl.where(valid, zy, float("-inf"))
    loss = -(zy - mx - tl.log(d))
    tl.store(LOSS + row, tl.where(y == IGNORE, 0.0, loss))


@triton.jit
def _softcap_ce_grad_kernel(
    X,
    Y,
    STATS,
    UPSTREAM,
    n_cols,
    m,
    cap,
    inv,
    IGNORE: tl.constexpr,
    ROUND_ONCE: tl.constexpr,
    ROUND_DT: tl.constexpr,
    IGNORED_ZERO: tl.constexpr,
    MUL_INV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    X += row * n_cols
    y = tl.load(Y + row)
    mx = tl.load(STATS + row * 2)
    d = tl.load(STATS + row * 2 + 1)
    upstream = tl.load(UPSTREAM + row).to(tl.float32)
    for i in range(0, n_cols, BLOCK):
        offsets = i + tl.arange(0, BLOCK)
        mask = offsets < n_cols
        x = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
        t3, z = _softcap_z(x, m, cap, inv, MUL_INV)
        p = tl.exp(z - mx) / d
        # the deferred cross entropy's gradient roundings
        if ROUND_ONCE:
            target_grad = p - 1.0
        else:
            p = p.to(tl.bfloat16).to(tl.float32)
            target_grad = (p - 1.0).to(tl.bfloat16).to(tl.float32)
        unscaled = tl.where(offsets == y, target_grad, p)
        unscaled = tl.where(y == IGNORE, 0.0, unscaled)
        g = (unscaled * upstream).to(tl.bfloat16).to(tl.float32)
        if IGNORED_ZERO:
            # a TE that defers by itself stores +0.0 on an ignored row, not 0.0 * upstream
            g = tl.where(y == IGNORE, 0.0, g)
        tl.store(X + offsets, _softcap_dx(g, t3, m, cap, inv, ROUND_DT, MUL_INV), mask)


class _SoftcapCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, target, m, cap, round_once, ignored_zero):
        vocab = x.shape[-1]
        rows = target.numel()
        block = min(MAX_BLOCK, triton.next_power_of_2(vocab))
        stats = torch.empty((rows, 2), dtype=torch.float32, device=x.device)
        loss = torch.empty(target.shape, dtype=torch.float32, device=x.device)
        inv = cap_reciprocal(cap, x.device)
        with torch.cuda.device(x.device):
            _softcap_ce_stats_kernel[(rows,)](
                x, target, stats, loss, vocab, m, cap, inv,
                IGNORE=IGNORE_INDEX, MUL_INV=inv != 0.0, BLOCK=block, num_warps=NUM_WARPS,
            )  # fmt: skip
        ctx.save_for_backward(x.detach(), target, stats)
        ctx.block, ctx.m, ctx.cap, ctx.round_once = block, m, cap, bool(round_once)
        ctx.ignored_zero = bool(ignored_zero)
        ctx.consumed = False
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        if ctx.consumed:
            raise RuntimeError("the soft-capped deferred cross entropy supports one backward per forward")
        ctx.consumed = True
        x, target, stats = ctx.saved_tensors
        grad_output = grad_output.float().contiguous()
        inv = cap_reciprocal(ctx.cap, x.device)
        with torch.cuda.device(x.device):
            _softcap_ce_grad_kernel[(target.numel(),)](
                x, target, stats, grad_output, x.shape[-1], ctx.m, ctx.cap, inv,
                IGNORE=IGNORE_INDEX, ROUND_ONCE=ctx.round_once, ROUND_DT=tanh_backward_rounds(x.device),
                IGNORED_ZERO=ctx.ignored_zero, MUL_INV=inv != 0.0, BLOCK=min(ELEMENTWISE_BLOCK, ctx.block),
                num_warps=CE_GRAD_NUM_WARPS,
            )  # fmt: skip
        torch.autograd.graph.increment_version(x)
        return x, None, None, None, None, None


def softcap_cross_entropy(
    x: torch.Tensor, target: torch.Tensor, m: float, cap: float, round_once: bool, ignored_zero: bool = False
) -> torch.Tensor:
    """``loss[t] = CE(cap * tanh(x[t] * m / cap), target[t])`` (fp32, IGNORE_INDEX -> 0) for contiguous bf16 logits
    ``x`` ``[..., V]`` and int64 ``target`` ``[...]``; the backward writes dx over ``x``. ``round_once``: the
    deferred cross entropy's gradient rounding for the installed TE. ``ignored_zero``: its gradient of an ignored
    row is +0.0 (a TE that defers by itself), not ``0.0 * upstream`` (the deferred patch, as TE before)."""
    return _SoftcapCrossEntropy.apply(x, target, float(m), float(cap), bool(round_once), bool(ignored_zero))


def softcap_matches_eager(logits: torch.Tensor, m: float, cap: float, eager) -> bool:
    """Whether :func:`fused_softcap` is bit-identical to ``eager(x, m, cap)`` in this process (decided once per
    ``(m, cap, dtype)``): on the leading whole 4096-element blocks of ``logits``, wide random values and every
    bf16 value (z is one function of the logit: the cross entropy's kernels compute it the same way)."""

    def probe():
        flat = logits.detach().reshape(-1)[:CHECK_ELEMENTS]
        flat = flat[: flat.numel() // CHECK_BLOCK * CHECK_BLOCK]
        wide = (300 * bitwise_check.randn((CHECK_ELEMENTS,), logits.device)).to(logits.dtype)
        return (torch.cat([flat, wide, _every_bf16(logits.device).to(logits.dtype)]),)

    return bitwise_check.passed(
        "muse_spark_triton_softcap",
        lambda: bitwise_check.outputs_and_grads(lambda x: fused_softcap(x, m, cap), *probe()),
        lambda: bitwise_check.outputs_and_grads(lambda x: eager(x, m, cap), *probe()),
        key=(float(m), float(cap), logits.dtype),
    )


def softcap_cross_entropy_matches(
    logits: torch.Tensor,
    target: torch.Tensor,
    m: float,
    cap: float,
    round_once: bool,
    cross_entropy,
    tp_group,
    ignored_zero: bool = False,
) -> bool:
    """Whether :func:`softcap_cross_entropy` is bit-identical to :func:`fused_softcap` followed by
    ``cross_entropy(z, target, tp_group, False)`` (Megatron's ``te_parallel_cross_entropy``: the deferred one, which
    checks itself against TE, or a TE that defers by itself) in this process, decided once per
    ``(vocab, m, cap, round_once, ignored_zero)``: on the leading
    positions of the real logits and as many wide random ones with one ignored label."""

    def probe():
        x, y = logits[:CHECK_ROWS].detach(), target[:CHECK_ROWS]
        wide = (300 * bitwise_check.randn(x.shape, x.device)).to(x.dtype)
        y_ignored = y.clone()
        y_ignored.view(-1)[0] = IGNORE_INDEX
        return torch.cat([x, wide]), torch.cat([y, y_ignored])

    return bitwise_check.passed(
        "muse_spark_softcap_cross_entropy",
        lambda: bitwise_check.outputs_and_grads(
            lambda x, y: softcap_cross_entropy(x, y, m, cap, round_once, ignored_zero), *probe()
        ),
        lambda: bitwise_check.outputs_and_grads(
            lambda x, y: cross_entropy(fused_softcap(x, m, cap), y, tp_group, False), *probe()
        ),
        key=(logits.shape[-1], float(m), float(cap), bool(round_once), bool(ignored_zero)),
    )
