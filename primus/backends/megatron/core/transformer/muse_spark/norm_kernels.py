###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark centered norm and gated residual, forward and backward, as Triton kernels
(``muse_spark_triton_norms``).

With ``muse_spark_compile_norms`` and ``muse_spark_norm_wgrad_accum`` each of these regions is a pair of
``torch.compile`` graphs (``norm_wgrad_accum.py``). Inductor emits one kernel per reduction, so a backward is a
pass over the rows for the input gradient plus one over the columns per weight gradient, each reading the
activations again, and a gated residual evaluates the gate's sigmoids and square root for every element. The
kernels here read each activation of a region once (``x32`` = ``x.float()``, ``round`` = a cast to the
activation dtype, ``r = rsqrt(mean(v**2) + eps)`` of the normalized row ``v``)::

    centered norm        y   = round(x32 * r * gain)                      gain = 1 + w, formed in w's dtype (HF)
       backward          dx  = round(r * (gn - n * mean(gn * n)))         n = x32 * r, gn = g32 * gain
                         dw  = sum_rows(g32 * n)
    gated residual       out = round(alpha * res32 + beta * post)         post = round(u * r); u = branch32, or
       backward          d_res    = round(alpha * g32)                    round(branch32 * post_gain) with a post weight
                         d_branch = through round(beta * g32) and the post norm (and its gain)
                         d_alpha  = sum_rows(g32 * res32), d_beta = sum_rows(g32 * post), d post weight

``alpha`` / ``beta`` (``norms.residual_gate_coeffs``) come from a kernel over the gate's ``H`` elements, once per
call. These are the formulas and the rounding points of the regions in ``compiled_norms.py``, i.e. of the eager
modules in ``norms.py``; only the order of the FP32 sums differs (a row's mean of squares, the sums over the
rows), so an output is the region's up to one rounding step of the activation dtype in a few elements per
million, and a weight gradient up to FP32 rounding. The order is fixed: results repeat from run to run.

The row count is a runtime argument: a new sequence length compiles nothing, where every compiled region
compiles a graph per shape pattern (``compiled_norms.compiled``).

A backward program walks its share of the rows and keeps its own FP32 partial of each sum over the rows; a
second kernel sums the partials in a fixed order and adds the gradient into the parameter's ``main_grad``
(``norm_wgrad_accum.py``), rounded to the parameter's dtype as the ``param.grad`` Megatron would add. The forward
saves ``r`` per row for the backward.

The functions take contiguous 2-D ``[T, H]`` tensors and launch nothing for ``T == 0``; ``usable`` says which
inputs they cover. The module loads without Triton (``usable`` is then False).
"""

from __future__ import annotations

import contextlib

import torch

from primus.backends.megatron.core.transformer.muse_spark import (
    post_expert_norm as _pen,
)

try:  # Triton ships with the ROCm / CUDA torch builds; the CPU path does not need it
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs
    triton = None
    tl = None

__all__ = ["usable", "centered_fwd", "centered_bwd", "gated_fwd", "gated_bwd"]

# Launch tuning, from a sweep on MI455X at 4096 x 8192 BF16. A program is one block of
# ``post_expert_norm._launch_cfg`` (one row of width 8192 on 16 warps).
_FWD_PROGRAMS_PER_SM = 4  # forward grid: programs per SM / CU, each walking its rows (0: one tile each)
_BWD_PROGRAMS_PER_SM = 2  # backward grid; each program leaves a row of FP32 partials for the second kernel
_ACCUM_BLOCK, _ACCUM_ROWS = 64, 128  # partials -> main_grad kernels: columns per program, partials per step
_COEF_BLOCK = 1024  # gate coefficient kernel: columns per program


if triton is not None:

    @triton.jit
    def _centered_fwd_kernel(
        X, W, OUT, RSTD, T, H, tiles_per_prog, eps, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        cols = tl.arange(0, BLOCK_H)
        cmask = cols < H
        dt = X.dtype.element_ty
        gain = (
            (1.0 + tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32))
            .to(W.dtype.element_ty)
            .to(tl.float32)
        )  # 1 + w in w's dtype (centered_gain)
        first = tl.program_id(0).to(tl.int64) * tiles_per_prog * BLOCK_T
        offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
        for k in range(0, tiles_per_prog):
            rows = first + k * BLOCK_T + offs_t
            live = rows < T
            m = live[:, None] & cmask[None, :]
            at = rows[:, None] * H + cols[None, :]
            x = tl.load(X + at, mask=m, other=0.0).to(tl.float32)
            r = tl.math.div_rn(1.0, tl.sqrt_rn(tl.sum(x * x, axis=1) / H + eps))
            tl.store(OUT + at, ((x * r[:, None]) * gain[None, :]).to(dt), mask=m)
            tl.store(RSTD + rows, r, mask=live)

    @triton.jit
    def _centered_bwd_kernel(
        X, W, G, RSTD, DX, DWP, T, H, tiles_per_prog, BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr
    ):
        # each program keeps its own FP32 partial of dw (one row of DWP)
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        cmask = cols < H
        dt = X.dtype.element_ty
        gain = (
            (1.0 + tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32))
            .to(W.dtype.element_ty)
            .to(tl.float32)
        )
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        first = pid * tiles_per_prog * BLOCK_T
        offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
        for k in range(0, tiles_per_prog):
            rows = first + k * BLOCK_T + offs_t
            live = rows < T
            m = live[:, None] & cmask[None, :]
            at = rows[:, None] * H + cols[None, :]
            r = tl.load(RSTD + rows, mask=live, other=0.0)
            n = tl.load(X + at, mask=m, other=0.0).to(tl.float32) * r[:, None]
            g = tl.load(G + at, mask=m, other=0.0).to(tl.float32)
            acc += tl.sum(g * n, axis=0)  # dead rows add 0
            gn = g * gain[None, :]
            c = tl.sum(gn * n, axis=1) / H
            tl.store(DX + at, (r[:, None] * (gn - n * c[:, None])).to(dt), mask=m)
        tl.store(DWP + pid * H + cols, acc, mask=cmask)

    @triton.jit
    def _gate_coef_kernel(GATE, COEF, H, temperature, BLOCK: tl.constexpr):
        # COEF[0] = alpha, COEF[1] = beta (norms.residual_gate_coeffs)
        cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = cols < H
        w = tl.load(GATE + cols, mask=m, other=0.0).to(tl.float32) / temperature
        beta = tl.sigmoid(w)
        alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 1e-3))
        tl.store(COEF + cols, alpha, mask=m)
        tl.store(COEF + H + cols, beta, mask=m)

    @triton.jit
    def _gated_fwd_kernel(
        B,
        R,
        PW,
        COEF,
        OUT,
        RSTD,
        T,
        H,
        tiles_per_prog,
        eps,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
        SCALED: tl.constexpr,
    ):
        cols = tl.arange(0, BLOCK_H)
        cmask = cols < H
        dt = B.dtype.element_ty
        alpha = tl.load(COEF + cols, mask=cmask, other=0.0)
        beta = tl.load(COEF + H + cols, mask=cmask, other=0.0)
        if SCALED:  # the input-scaled post norm: 1 + w in w's dtype
            pw1 = (
                (1.0 + tl.load(PW + cols, mask=cmask, other=0.0).to(tl.float32))
                .to(PW.dtype.element_ty)
                .to(tl.float32)
            )
        first = tl.program_id(0).to(tl.int64) * tiles_per_prog * BLOCK_T
        offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
        for k in range(0, tiles_per_prog):
            rows = first + k * BLOCK_T + offs_t
            live = rows < T
            m = live[:, None] & cmask[None, :]
            at = rows[:, None] * H + cols[None, :]
            u = tl.load(B + at, mask=m, other=0.0).to(tl.float32)
            if SCALED:
                u = (u * pw1[None, :]).to(dt).to(tl.float32)
            r = tl.math.div_rn(1.0, tl.sqrt_rn(tl.sum(u * u, axis=1) / H + eps))
            post = (u * r[:, None]).to(dt).to(tl.float32)
            res = tl.load(R + at, mask=m, other=0.0).to(tl.float32)
            tl.store(OUT + at, (alpha[None, :] * res + beta[None, :] * post).to(dt), mask=m)
            tl.store(RSTD + rows, r, mask=live)

    @triton.jit
    def _gated_bwd_kernel(
        B,
        R,
        PW,
        COEF,
        G,
        RSTD,
        DB,
        DR,
        PART,
        T,
        H,
        n_prog,
        tiles_per_prog,
        BLOCK_T: tl.constexpr,
        BLOCK_H: tl.constexpr,
        SCALED: tl.constexpr,
    ):
        # PART[0] / PART[1] / PART[2] ([n_prog, H] each): this program's FP32 partials of d_alpha, d_beta and
        # (SCALED) the post weight's gradient
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_H)
        cmask = cols < H
        dt = B.dtype.element_ty
        alpha = tl.load(COEF + cols, mask=cmask, other=0.0)
        beta = tl.load(COEF + H + cols, mask=cmask, other=0.0)
        if SCALED:
            pw1 = (
                (1.0 + tl.load(PW + cols, mask=cmask, other=0.0).to(tl.float32))
                .to(PW.dtype.element_ty)
                .to(tl.float32)
            )
            acc_p = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_a = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc_b = tl.zeros([BLOCK_H], dtype=tl.float32)
        first = pid * tiles_per_prog * BLOCK_T
        offs_t = tl.arange(0, BLOCK_T).to(tl.int64)
        for k in range(0, tiles_per_prog):
            rows = first + k * BLOCK_T + offs_t
            live = rows < T
            m = live[:, None] & cmask[None, :]
            at = rows[:, None] * H + cols[None, :]
            r = tl.load(RSTD + rows, mask=live, other=0.0)
            b = tl.load(B + at, mask=m, other=0.0).to(tl.float32)
            if SCALED:
                u = (b * pw1[None, :]).to(dt).to(tl.float32)
            else:
                u = b
            n = u * r[:, None]
            post = n.to(dt).to(tl.float32)
            g = tl.load(G + at, mask=m, other=0.0).to(tl.float32)
            res = tl.load(R + at, mask=m, other=0.0).to(tl.float32)
            tl.store(DR + at, (alpha[None, :] * g).to(dt), mask=m)
            acc_a += tl.sum(g * res, axis=0)  # dead rows add 0
            acc_b += tl.sum(g * post, axis=0)
            # the branch: through the rounded post norm, so its gradient is rounded too
            dpost = (beta[None, :] * g).to(dt).to(tl.float32)
            c = tl.sum(dpost * n, axis=1) / H
            du = r[:, None] * (dpost - n * c[:, None])
            if SCALED:
                du = du.to(dt).to(tl.float32)
                acc_p += tl.sum(du * b, axis=0)
                tl.store(DB + at, (du * pw1[None, :]).to(dt), mask=m)
            else:
                tl.store(DB + at, du.to(dt), mask=m)
        tl.store(PART + pid * H + cols, acc_a, mask=cmask)
        tl.store(PART + (n_prog + pid) * H + cols, acc_b, mask=cmask)
        if SCALED:
            tl.store(PART + (2 * n_prog + pid) * H + cols, acc_p, mask=cmask)

    @triton.jit
    def _gate_accum_kernel(
        PART,
        GATE,
        MAIN,
        n_prog,
        H,
        temperature,
        G_TY: tl.constexpr,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        # main_grad += round(d gate) from the backward programs' d_alpha / d_beta partials, ROWS partials per
        # step in a fixed order; round: to the gate's dtype
        cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = cols < H
        rows = tl.arange(0, ROWS)
        d_alpha = tl.zeros([BLOCK], dtype=tl.float32)
        d_beta = tl.zeros([BLOCK], dtype=tl.float32)
        for r0 in range(0, n_prog, ROWS):
            r = r0 + rows
            mm = (r < n_prog)[:, None] & m[None, :]
            d_alpha += tl.sum(
                tl.load(PART + r.to(tl.int64)[:, None] * H + cols[None, :], mask=mm, other=0.0), axis=0
            )
            d_beta += tl.sum(
                tl.load(PART + (r.to(tl.int64) + n_prog)[:, None] * H + cols[None, :], mask=mm, other=0.0),
                axis=0,
            )
        # through alpha = sqrt(clamp(sigmoid(-w) * (1 + beta), 1e-3)) and beta = sigmoid(w), w = gate / T
        w = tl.load(GATE + cols, mask=m, other=0.0).to(tl.float32) / temperature
        beta = tl.sigmoid(w)
        sm = tl.sigmoid(-w)
        q = sm * (1.0 + beta)
        alpha = tl.sqrt(tl.maximum(q, 1e-3))
        d_q = tl.where(q >= 1e-3, d_alpha * 0.5 / alpha, 0.0)
        d_w = (d_beta + d_q * sm) * beta * (1.0 - beta) - d_q * (1.0 + beta) * sm * (1.0 - sm)
        main = tl.load(MAIN + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(
            MAIN + cols,
            (main + (d_w / temperature).to(G_TY).to(tl.float32)).to(MAIN.dtype.element_ty),
            mask=m,
        )


_PARAM_DTYPES = (torch.float32, torch.bfloat16)


def usable(x, *params) -> bool:
    """Inputs the kernels cover: BF16 GPU activations with at least one row of a width up to
    ``MAX_FUSED_HIDDEN``, and each of ``params`` (a norm weight or a gate; None is skipped) a contiguous FP32 /
    BF16 vector of that width on the same GPU."""
    if triton is None or not (
        x.is_cuda and x.dtype == torch.bfloat16 and x.numel() > 0 and x.shape[-1] <= _pen.MAX_FUSED_HIDDEN
    ):
        return False
    return all(
        p is None
        or (
            p.device == x.device
            and p.dtype in _PARAM_DTYPES
            and p.dim() == 1
            and p.shape[0] == x.shape[-1]
            and p.is_contiguous()
        )
        for p in params
    )


def _grid(t, h, device, per_sm):
    """(BLOCK_H, BLOCK_T, num_warps, programs, tiles per program) for ``t`` rows of width ``h``."""
    block, block_t, warps = _pen._launch_cfg(h)
    tiles = triton.cdiv(t, block_t)
    n_prog = tiles if per_sm <= 0 else max(1, min(tiles, per_sm * _sms(device)))
    return block, block_t, warps, n_prog, triton.cdiv(tiles, n_prog)


_SMS = {}


def _sms(device) -> int:
    n = _SMS.get(device)
    if n is None:
        try:
            n = torch.cuda.get_device_properties(device).multi_processor_count
        except Exception:  # noqa: BLE001 - e.g. the Triton interpreter on CPU
            n = _pen._FALLBACK_SMS
        _SMS[device] = n
    return n


def _on(device):
    # launch on the tensors' GPU (CPU tensors: the Triton interpreter)
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def centered_fwd(x, weight, eps):
    """``centered_norm_math(x, centered_gain(weight), eps)`` for ``x`` ``[T, H]``: ``(out, rstd)``, ``rstd`` the
    rows' FP32 ``rsqrt(mean(x**2) + eps)`` for :func:`centered_bwd`."""
    t, h = x.shape
    out = torch.empty_like(x)
    rstd = torch.empty(t, dtype=torch.float32, device=x.device)
    if t:
        block, block_t, warps, n_prog, tiles = _grid(t, h, x.device, _FWD_PROGRAMS_PER_SM)
        with _on(x.device):
            _centered_fwd_kernel[(n_prog,)](
                x, weight, out, rstd, t, h, tiles, float(eps), BLOCK_T=block_t, BLOCK_H=block, num_warps=warps
            )
    return out, rstd


def centered_bwd(x, weight, g, rstd, main):
    """Backward of :func:`centered_fwd` for the output gradient ``g``: returns dx and adds dw, rounded to the
    weight's dtype, into ``main`` (the weight's ``main_grad``)."""
    t, h = x.shape
    dx = torch.empty_like(x)
    if t:
        block, block_t, warps, n_prog, tiles = _grid(t, h, x.device, _BWD_PROGRAMS_PER_SM)
        dwp = torch.empty((n_prog, h), dtype=torch.float32, device=x.device)
        with _on(x.device):
            _centered_bwd_kernel[(n_prog,)](
                x, weight, g, rstd, dx, dwp, t, h, tiles, BLOCK_T=block_t, BLOCK_H=block, num_warps=warps
            )
            _add_partials(dwp, main, n_prog, h, weight.dtype)
    return dx


def _add_partials(dwp, main, n_prog, h, param_dtype):
    """``main += round(sum of the n_prog partial rows of dwp)`` (``post_expert_norm._dw_accum_kernel``)."""
    _pen._dw_accum_kernel[(triton.cdiv(h, _ACCUM_BLOCK),)](
        dwp, main, n_prog, h, W_TY=_pen._TL_DTYPE[param_dtype], BLOCK=_ACCUM_BLOCK, ROWS=_ACCUM_ROWS
    )


def gated_fwd(branch, residual, gate, post_weight, temperature, eps):
    """``gated_residual_math`` for ``branch`` / ``residual`` ``[T, H]`` (``post_weight``: the input-scaled post
    norm's weight, None for the weightless post norm): ``(out, rstd, coef)``; ``rstd`` (the post norm's per-row
    factor) and ``coef`` (``[2, H]`` FP32: alpha, beta) go to :func:`gated_bwd`."""
    t, h = branch.shape
    out = torch.empty_like(residual)
    rstd = torch.empty(t, dtype=torch.float32, device=branch.device)
    coef = torch.empty((2, h), dtype=torch.float32, device=branch.device)
    if t:
        block, block_t, warps, n_prog, tiles = _grid(t, h, branch.device, _FWD_PROGRAMS_PER_SM)
        scaled = post_weight is not None
        with _on(branch.device):
            _gate_coef_kernel[(triton.cdiv(h, _COEF_BLOCK),)](
                gate, coef, h, float(temperature), BLOCK=_COEF_BLOCK
            )
            _gated_fwd_kernel[(n_prog,)](
                branch,
                residual,
                post_weight if scaled else gate,  # not read without SCALED
                coef,
                out,
                rstd,
                t,
                h,
                tiles,
                float(eps),
                BLOCK_T=block_t,
                BLOCK_H=block,
                SCALED=scaled,
                num_warps=warps,
            )
    return out, rstd, coef


def gated_bwd(branch, residual, gate, post_weight, g, rstd, coef, temperature, gate_main, post_main):
    """Backward of :func:`gated_fwd` for the output gradient ``g``: returns (d branch, d residual) and adds the
    gate's and the post weight's gradients, rounded to their dtypes, into ``gate_main`` / ``post_main`` (their
    ``main_grad``)."""
    t, h = branch.shape
    d_branch = torch.empty_like(branch)
    d_residual = torch.empty_like(residual)
    if t:
        block, block_t, warps, n_prog, tiles = _grid(t, h, branch.device, _BWD_PROGRAMS_PER_SM)
        scaled = post_weight is not None
        part = torch.empty((3 if scaled else 2, n_prog, h), dtype=torch.float32, device=branch.device)
        with _on(branch.device):
            _gated_bwd_kernel[(n_prog,)](
                branch,
                residual,
                post_weight if scaled else gate,  # not read without SCALED
                coef,
                g,
                rstd,
                d_branch,
                d_residual,
                part,
                t,
                h,
                n_prog,
                tiles,
                BLOCK_T=block_t,
                BLOCK_H=block,
                SCALED=scaled,
                num_warps=warps,
            )
            _gate_accum_kernel[(triton.cdiv(h, _ACCUM_BLOCK),)](
                part,
                gate,
                gate_main,
                n_prog,
                h,
                float(temperature),
                G_TY=_pen._TL_DTYPE[gate.dtype],
                BLOCK=_ACCUM_BLOCK,
                ROWS=_ACCUM_ROWS,
            )
            if scaled:
                _add_partials(part[2], post_main, n_prog, h, post_weight.dtype)
    return d_branch, d_residual
