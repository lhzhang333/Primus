###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Triton kernels around the Muse Spark vision tower's flash attention: one launch each for

- ``pack_qkv``: the QKV linear's output ``[tokens, heads * 3 * head_dim]`` (per head ``q | k | v``, as
  Megatron's ``SelfAttention`` lays it out; fp32 or bf16) to the flash-attention kernels' operands
  ``q / k / v [rows, heads, kernel_dim]`` in bf16: the split, the rotate-half RoPE of q and k (fp32 math on
  fp32 ``cos`` / ``sin`` tables, one rounding to bf16), the head dim zero-padded to the kernels', the rows
  gathered and padded per segment (``rows``: the token of each row, anything outside ``[0, tokens)`` a pad
  row) and the padded keys' mask (the queries carry 1.0 in the first spare head dim and a pad row's key
  ``pad_key``, so a padded key leaves every softmax; a pad row's query, key and value are zero otherwise);
- ``unpack_out``: the kernels' output rows back to ``[tokens, heads * head_dim]`` in the tower's dtype;
- ``pack_grad``: the output gradient to the kernels' rows (zero in pad rows and spare dims);
- ``unpack_qkv_grad``: the kernels' dq / dk / dv rows back to the gradient of the QKV linear's output, with
  the transpose of the rotation.

They replace about twenty elementwise / cat / pad / gather launches per layer and direction with two, which
matters because the tower's step is bound by the host's launch rate once its attention runs on the flash
kernels. A program is one row: its loads and stores are masked to the tensors' real extents and a row index
outside ``[0, tokens)`` reads token 0 and writes nothing, so no ``rows`` content can address memory outside
the tensors (their shapes are checked on the host before every launch).

``reference_*`` are the same operations in plain torch (any device): the specification the kernels are
checked against on the card, and the stand-ins of the CPU unit tests.
"""

import torch
import triton
import triton.language as tl

__all__ = [
    "pack_qkv",
    "unpack_out",
    "pack_grad",
    "unpack_qkv_grad",
    "reference_pack_qkv",
    "reference_unpack_out",
    "reference_pack_grad",
    "reference_unpack_qkv_grad",
]

_WARPS = 4


@triton.jit
def _pack_qkv_kernel(
    X,
    COS,
    SIN,
    ROWS,
    Q,
    K,
    V,
    tokens,
    pad_key,
    NH: tl.constexpr,
    HD: tl.constexpr,
    KD: tl.constexpr,
    HB: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    t = tl.load(ROWS + r).to(tl.int64)
    pad = (t < 0) | (t >= tokens)
    t = tl.where(pad, 0, t)
    h = tl.arange(0, HB)[:, None]
    i = tl.arange(0, KD)[None, :]
    real = i < HD
    live = (h < NH) & real
    low = i < HD // 2
    partner = tl.where(low, i + HD // 2, i - HD // 2)
    c = tl.load(COS + t * HD + i, mask=real, other=0.0)
    s = tl.load(SIN + t * HD + i, mask=real, other=0.0)
    s = tl.where(low, -s, s)  # rotate-half: y = x cos + cat(-x2, x1) sin
    src = X + t * (NH * 3 * HD) + h * (3 * HD)
    dst = (r * NH + h) * KD + i
    stored = (h < NH) & (i < KD)

    x = tl.load(src + i, mask=live, other=0.0).to(tl.float32)
    xp = tl.load(src + partner, mask=live, other=0.0).to(tl.float32)
    q = tl.where(pad, 0.0, x * c + xp * s)
    q = tl.where(i == HD, 1.0, q)
    tl.store(Q + dst, q.to(tl.bfloat16), mask=stored)

    x = tl.load(src + HD + i, mask=live, other=0.0).to(tl.float32)
    xp = tl.load(src + HD + partner, mask=live, other=0.0).to(tl.float32)
    k = tl.where(pad, 0.0, x * c + xp * s)
    k = tl.where(pad & (i == HD), pad_key, k)
    tl.store(K + dst, k.to(tl.bfloat16), mask=stored)

    v = tl.load(src + 2 * HD + i, mask=live, other=0.0).to(tl.float32)
    v = tl.where(pad, 0.0, v)
    tl.store(V + dst, v.to(tl.bfloat16), mask=stored)


@triton.jit
def _unpack_out_kernel(
    O, ROWS, Y, tokens, NH: tl.constexpr, HD: tl.constexpr, KD: tl.constexpr, HB: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    t = tl.load(ROWS + r).to(tl.int64)
    ok = (t >= 0) & (t < tokens)
    t = tl.where(ok, t, 0)
    h = tl.arange(0, HB)[:, None]
    i = tl.arange(0, KD)[None, :]
    live = (h < NH) & (i < HD)
    o = tl.load(O + (r * NH + h) * KD + i, mask=live, other=0.0)
    tl.store(Y + t * (NH * HD) + h * HD + i, o.to(Y.dtype.element_ty), mask=live & ok)


@triton.jit
def _pack_grad_kernel(
    G, ROWS, D, tokens, NH: tl.constexpr, HD: tl.constexpr, KD: tl.constexpr, HB: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    t = tl.load(ROWS + r).to(tl.int64)
    ok = (t >= 0) & (t < tokens)
    t = tl.where(ok, t, 0)
    h = tl.arange(0, HB)[:, None]
    i = tl.arange(0, KD)[None, :]
    live = (h < NH) & (i < HD)
    g = tl.load(G + t * (NH * HD) + h * HD + i, mask=live & ok, other=0.0)
    tl.store(D + (r * NH + h) * KD + i, g.to(tl.bfloat16), mask=(h < NH) & (i < KD))


@triton.jit
def _unpack_qkv_grad_kernel(
    DQ,
    DK,
    DV,
    COS,
    SIN,
    ROWS,
    DX,
    tokens,
    NH: tl.constexpr,
    HD: tl.constexpr,
    KD: tl.constexpr,
    HB: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    t = tl.load(ROWS + r).to(tl.int64)
    ok = (t >= 0) & (t < tokens)
    t = tl.where(ok, t, 0)
    h = tl.arange(0, HB)[:, None]
    i = tl.arange(0, KD)[None, :]
    real = i < HD
    live = (h < NH) & real
    low = i < HD // 2
    partner = tl.where(low, i + HD // 2, i - HD // 2)
    c = tl.load(COS + t * HD + i, mask=real, other=0.0)
    sp = tl.load(SIN + t * HD + partner, mask=real, other=0.0)
    sp = tl.where(low, sp, -sp)  # the transpose of the rotation: dx = dy cos + cat(dy2 sin2, -dy1 sin1)
    src = (r * NH + h) * KD
    dst = DX + t * (NH * 3 * HD) + h * (3 * HD)
    stored = live & ok

    g = tl.load(DQ + src + i, mask=live, other=0.0).to(tl.float32)
    gp = tl.load(DQ + src + partner, mask=live, other=0.0).to(tl.float32)
    tl.store(dst + i, (g * c + gp * sp).to(DX.dtype.element_ty), mask=stored)

    g = tl.load(DK + src + i, mask=live, other=0.0).to(tl.float32)
    gp = tl.load(DK + src + partner, mask=live, other=0.0).to(tl.float32)
    tl.store(dst + HD + i, (g * c + gp * sp).to(DX.dtype.element_ty), mask=stored)

    g = tl.load(DV + src + i, mask=live, other=0.0)
    tl.store(dst + 2 * HD + i, g.to(DX.dtype.element_ty), mask=stored)


def _head_block(heads: int) -> int:
    """The programs' head extent: the next power of two (Triton's arange); the rest is masked."""
    return 1 << max(heads - 1, 0).bit_length()


def _check(cond: bool, what: str):
    if not cond:
        raise ValueError(f"vision_pack: {what}")


def _check_common(rows, heads, head_dim, kernel_dim):
    _check(rows.dim() == 1 and rows.dtype == torch.int32 and rows.is_contiguous(), "rows must be 1-D int32")
    _check(0 < head_dim < kernel_dim and head_dim % 2 == 0, "need an even head_dim below kernel_dim")
    _check(kernel_dim & (kernel_dim - 1) == 0 and heads > 0, "kernel_dim must be a power of two")


def _check_tables(cos, sin, tokens, head_dim):
    for t in (cos, sin):
        _check(
            t.dtype == torch.float32 and t.is_contiguous() and tuple(t.shape) == (tokens, head_dim),
            f"cos / sin must be contiguous fp32 [{tokens}, {head_dim}]",
        )


def _check_matrix(t, shape, name):
    _check(
        t.dtype in (torch.float32, torch.bfloat16) and t.is_contiguous() and tuple(t.shape) == shape,
        f"{name} must be contiguous fp32 / bf16 {list(shape)}, got {t.dtype} {list(t.shape)}",
    )


def _check_rows_block(t, rows, heads, kernel_dim, name):
    _check(
        t.dtype == torch.bfloat16 and t.is_contiguous() and t.numel() == rows.numel() * heads * kernel_dim,
        f"{name} must be contiguous bf16 with {rows.numel()} x {heads} x {kernel_dim} elements",
    )


def pack_qkv(x, cos, sin, rows, heads, head_dim, kernel_dim, pad_key):
    """q, k, v as one bf16 tensor ``[3, rows, heads, kernel_dim]`` from the QKV linear's output
    ``x [tokens, heads * 3 * head_dim]`` (see the module docstring)."""
    tokens = x.shape[0]
    _check_common(rows, heads, head_dim, kernel_dim)
    _check_matrix(x, (tokens, heads * 3 * head_dim), "x")
    _check_tables(cos, sin, tokens, head_dim)
    n = rows.numel()
    qkv = torch.empty((3, n, heads, kernel_dim), dtype=torch.bfloat16, device=x.device)
    if n:
        _pack_qkv_kernel[(n,)](
            x,
            cos,
            sin,
            rows,
            qkv[0],
            qkv[1],
            qkv[2],
            tokens,
            float(pad_key),
            NH=heads,
            HD=head_dim,
            KD=kernel_dim,
            HB=_head_block(heads),
            num_warps=_WARPS,
        )
    return qkv


def unpack_out(o, rows, y, heads, head_dim):
    """``y [tokens, heads * head_dim]`` (fp32 or bf16) ``<-`` the real rows of the kernels' output ``o``
    (bf16, ``rows.numel()`` rows of ``heads x kernel_dim``); the rows of the other calls are left alone."""
    kernel_dim = o.shape[-1]
    _check_common(rows, heads, head_dim, kernel_dim)
    _check_rows_block(o, rows, heads, kernel_dim, "o")
    _check_matrix(y, (y.shape[0], heads * head_dim), "y")
    if rows.numel():
        _unpack_out_kernel[(rows.numel(),)](
            o,
            rows,
            y,
            y.shape[0],
            NH=heads,
            HD=head_dim,
            KD=kernel_dim,
            HB=_head_block(heads),
            num_warps=_WARPS,
        )
    return y


def pack_grad(g, rows, heads, head_dim, kernel_dim):
    """The output gradient ``g [tokens, heads * head_dim]`` as the kernels' rows ``[rows, heads, kernel_dim]``
    (bf16; zero in pad rows and spare dims)."""
    _check_common(rows, heads, head_dim, kernel_dim)
    _check_matrix(g, (g.shape[0], heads * head_dim), "g")
    n = rows.numel()
    d = torch.empty((n, heads, kernel_dim), dtype=torch.bfloat16, device=g.device)
    if n:
        _pack_grad_kernel[(n,)](
            g,
            rows,
            d,
            g.shape[0],
            NH=heads,
            HD=head_dim,
            KD=kernel_dim,
            HB=_head_block(heads),
            num_warps=_WARPS,
        )
    return d


def unpack_qkv_grad(dq, dk, dv, cos, sin, rows, dx, heads, head_dim):
    """``dx [tokens, heads * 3 * head_dim]`` (fp32 or bf16) ``<-`` the real rows of the kernels' dq / dk / dv
    (bf16), q's and k's through the transpose of the rotation."""
    kernel_dim = dq.shape[-1]
    tokens = dx.shape[0]
    _check_common(rows, heads, head_dim, kernel_dim)
    for t, name in ((dq, "dq"), (dk, "dk"), (dv, "dv")):
        _check_rows_block(t, rows, heads, kernel_dim, name)
    _check_matrix(dx, (tokens, heads * 3 * head_dim), "dx")
    _check_tables(cos, sin, tokens, head_dim)
    if rows.numel():
        _unpack_qkv_grad_kernel[(rows.numel(),)](
            dq,
            dk,
            dv,
            cos,
            sin,
            rows,
            dx,
            tokens,
            NH=heads,
            HD=head_dim,
            KD=kernel_dim,
            HB=_head_block(heads),
            num_warps=_WARPS,
        )
    return dx


# ---------------------------------------------------------------------------
# the same operations in plain torch
# ---------------------------------------------------------------------------


def _real(rows, tokens):
    """(the rows that are tokens, their tokens as int64)."""
    ok = (rows >= 0) & (rows < tokens)
    return ok, rows[ok].long()


def _rotate(t, cos, sin):
    """Rotate-half RoPE of ``t [tokens, heads, head_dim]`` (fp32) by the tables ``[tokens, head_dim]``."""
    half = t.shape[-1] // 2
    rot = torch.cat((-t[..., half:], t[..., :half]), dim=-1)
    return t * cos[:, None, :] + rot * sin[:, None, :]


def _unrotate(g, cos, sin):
    """The transpose of :func:`_rotate`."""
    half = g.shape[-1] // 2
    gs = g * sin[:, None, :]
    return g * cos[:, None, :] + torch.cat((gs[..., half:], -gs[..., :half]), dim=-1)


def reference_pack_qkv(x, cos, sin, rows, heads, head_dim, kernel_dim, pad_key):
    tokens = x.shape[0]
    ok, tok = _real(rows, tokens)
    xf = x.reshape(tokens, heads, 3, head_dim).float()
    parts = (_rotate(xf[:, :, 0], cos, sin), _rotate(xf[:, :, 1], cos, sin), xf[:, :, 2])
    out = []
    for part in parts:
        full = torch.zeros((rows.numel(), heads, kernel_dim), dtype=torch.float32, device=x.device)
        full[ok, :, :head_dim] = part[tok]
        out.append(full)
    out[0][:, :, head_dim] = 1.0
    out[1][~ok, :, head_dim] = pad_key
    return torch.stack(out).to(torch.bfloat16)


def reference_unpack_out(o, rows, y, heads, head_dim):
    ok, tok = _real(rows, y.shape[0])
    rows_of = o.reshape(rows.numel(), heads, -1)[ok][:, :, :head_dim]
    y[tok] = rows_of.reshape(-1, heads * head_dim).to(y.dtype)
    return y


def reference_pack_grad(g, rows, heads, head_dim, kernel_dim):
    ok, tok = _real(rows, g.shape[0])
    d = torch.zeros((rows.numel(), heads, kernel_dim), dtype=torch.bfloat16, device=g.device)
    d[ok, :, :head_dim] = g[tok].reshape(-1, heads, head_dim).to(torch.bfloat16)
    return d


def reference_unpack_qkv_grad(dq, dk, dv, cos, sin, rows, dx, heads, head_dim):
    tokens = dx.shape[0]
    ok, tok = _real(rows, tokens)
    n = rows.numel()
    parts = [t.reshape(n, heads, -1)[ok][:, :, :head_dim].float() for t in (dq, dk, dv)]
    parts[0] = _unrotate(parts[0], cos[tok], sin[tok])
    parts[1] = _unrotate(parts[1], cos[tok], sin[tok])
    dx[tok] = torch.stack(parts, dim=2).reshape(-1, heads * 3 * head_dim).to(dx.dtype)
    return dx
