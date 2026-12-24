###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Muse Spark norm weights and residual gates: their gradients added into ``main_grad`` by the
backward kernels that compute them (``muse_spark_norm_wgrad_accum``).

Megatron's DDP backward hook adds every parameter's gradient into its ``main_grad`` with one
``add_``. A norm weight or a residual gate has a few thousand elements, so that is one kernel
launch for a few KB of work, per parameter and micro-batch, after the backward kernel that
reduced the gradient over the rows. With the switch on, that reduction ends with
``main_grad += round(dw)`` itself (``round``: to the parameter's dtype, as the ``param.grad``
that Megatron would add), in:

* the Triton ``post_expert_norm`` backward (``post_expert_norm.py``): the per-expert post norm and
  the input-scaled post-MoE norm on the fused path;
* the ``torch.compile`` regions (``muse_spark_compile_norms``) of the centered norms and of the
  gated residuals (``compiled_norms.py``): their backward is written out and compiled on its own,
  so Inductor's weight-gradient reduction kernel performs the add;
* with ``muse_spark_triton_norms``, the Triton kernels of those two regions (``norm_kernels.py``)
  in place of the compiled graphs: one kernel per pass, whose backward programs keep partials of
  the sums over the rows that a second kernel adds up.

The parameter then gets an uninitialized gradient with ``grad_added_to_main_grad`` set, which
Megatron's hook drops unread (it still fires, so the bucket bookkeeping and
``register_grad_ready`` are unchanged), as Primus-Turbo's fused-wgrad GEMMs do. It is allocated
without a kernel and referenced by autograd only, so ``AccumulateGrad`` keeps it without a copy.

The weight-gradient reductions run in a fixed order but not in the order of the paths they
replace (a ``torch.sum`` over per-program partials, AOTAutograd's backward graph), so the
gradients differ from those paths in the last bits; they are deterministic. A parameter
without a usable ``main_grad`` (no Megatron DDP, FSDP2, CPU) takes the paths above unchanged.
"""

import torch
from torch.autograd.function import once_differentiable

from primus.backends.megatron.core.transformer.muse_spark import norm_kernels
from primus.backends.megatron.core.transformer.muse_spark.centered_norm import (
    centered_gain,
)
from primus.backends.megatron.core.transformer.muse_spark.compiled_norms import (
    centered_norm_bwd_accum_math,
    centered_norm_math,
    compiled,
    gated_residual_bwd_accum_math,
    gated_residual_math,
)

__all__ = ["accum_target", "hand_over", "centered_norm_accum", "gated_residual_accum"]


def accum_target(param):
    """``param.main_grad`` when the backward may add ``param``'s gradient into it, else None: a
    contiguous FP32 / BF16 buffer of the parameter's shape on its GPU, with Megatron's
    ``grad_added_to_main_grad`` flag present."""
    if param is None or not param.requires_grad:
        return None
    main = getattr(param, "main_grad", None)
    if (
        main is None
        or not hasattr(param, "grad_added_to_main_grad")
        or not main.is_cuda
        or main.device != param.device
        or main.dtype not in (torch.float32, torch.bfloat16)
        or main.shape != param.shape
        or not main.is_contiguous()
    ):
        return None
    return main


def _target_now(param):
    main = accum_target(param)
    if main is None:
        raise RuntimeError(
            "muse_spark_norm_wgrad_accum: a parameter's main_grad went away between the forward and the backward"
        )
    return main


def hand_over(param):
    """The gradient autograd gives ``param`` once its real gradient is in ``main_grad``."""
    param.grad_added_to_main_grad = True
    return torch.empty_like(param)


class _CenteredNormAccum(torch.autograd.Function):
    """``compiled(centered_norm_math)`` forward; the written-out backward, compiled, adds dw into
    the weight's ``main_grad``."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        gain = centered_gain(weight)  # HF's gain, rounded in the weight's dtype outside the compiled region
        ctx.save_for_backward(x, weight, gain)
        ctx.eps = eps
        return compiled(centered_norm_math)(x, gain, eps)

    @staticmethod
    def backward(ctx, g):
        x, weight, gain = ctx.saved_tensors
        dx = compiled(centered_norm_bwd_accum_math)(x, gain, g, ctx.eps, _target_now(weight), weight.dtype)
        return dx, hand_over(weight), None


class _GatedResidualAccum(torch.autograd.Function):
    """``compiled(gated_residual_math)`` forward; the written-out backward, compiled, adds the gate's
    and the post-norm weight's gradients into their ``main_grad``."""

    @staticmethod
    def forward(ctx, branch, residual, gate, post_weight, temperature, eps):
        post_gain = None if post_weight is None else centered_gain(post_weight)
        ctx.save_for_backward(branch, residual, gate, post_weight, post_gain)
        ctx.temperature, ctx.eps = temperature, eps
        return compiled(gated_residual_math)(branch, residual, gate, post_gain, temperature, eps)

    @staticmethod
    def backward(ctx, g):
        branch, residual, gate, post_weight, post_gain = ctx.saved_tensors
        post_main = None if post_weight is None else _target_now(post_weight)
        d_branch, d_residual = compiled(gated_residual_bwd_accum_math)(
            branch,
            residual,
            gate,
            post_gain,
            g,
            ctx.temperature,
            ctx.eps,
            _target_now(gate),
            post_main,
            None if post_weight is None else post_weight.dtype,
        )
        d_post = None if post_weight is None else hand_over(post_weight)
        return d_branch, d_residual, hand_over(gate), d_post, None, None


class _CenteredNormKernels(torch.autograd.Function):
    """The centered norm as Triton kernels (``norm_kernels.py``): one forward kernel; one backward kernel that
    also reduces dw, and the add of its partials into the weight's ``main_grad``."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        rows = x.contiguous()
        out, rstd = norm_kernels.centered_fwd(rows.view(-1, rows.shape[-1]), weight, eps)
        ctx.save_for_backward(rows, weight, rstd)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        x, weight, rstd = ctx.saved_tensors
        h = x.shape[-1]
        dx = norm_kernels.centered_bwd(
            x.view(-1, h), weight, g.contiguous().view(-1, h), rstd, _target_now(weight)
        )
        return dx.view(x.shape), hand_over(weight), None


class _GatedResidualKernels(torch.autograd.Function):
    """The gated residual as Triton kernels (``norm_kernels.py``): the gate coefficients and one forward
    kernel; one backward kernel that also reduces the sums for the gate and the post-norm weight, and the adds
    of its partials into their ``main_grad``."""

    @staticmethod
    def forward(ctx, branch, residual, gate, post_weight, temperature, eps):
        b, r = branch.contiguous(), residual.contiguous()
        h = b.shape[-1]
        out, rstd, coef = norm_kernels.gated_fwd(
            b.view(-1, h), r.view(-1, h), gate, post_weight, temperature, eps
        )
        ctx.save_for_backward(b, r, gate, post_weight, rstd, coef)
        ctx.temperature = temperature
        return out.view(residual.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        b, r, gate, post_weight, rstd, coef = ctx.saved_tensors
        h = b.shape[-1]
        d_branch, d_residual = norm_kernels.gated_bwd(
            b.view(-1, h),
            r.view(-1, h),
            gate,
            post_weight,
            g.contiguous().view(-1, h),
            rstd,
            coef,
            ctx.temperature,
            _target_now(gate),
            None if post_weight is None else _target_now(post_weight),
        )
        d_post = None if post_weight is None else hand_over(post_weight)
        return d_branch.view(b.shape), d_residual.view(r.shape), hand_over(gate), d_post, None, None


def centered_norm_accum(x, weight, eps, kernels=False):
    """``compiled(centered_norm_math)(x, centered_gain(weight), eps)``, its weight gradient added into
    ``weight.main_grad``; None when that buffer is not usable (the caller runs its own path).
    ``kernels`` (``muse_spark_triton_norms``): the Triton kernels instead of the compiled graphs, for the
    inputs they cover."""
    if not (x.is_cuda and torch.is_grad_enabled() and accum_target(weight) is not None):
        return None
    if kernels and norm_kernels.usable(x, weight):
        return _CenteredNormKernels.apply(x, weight, eps)
    return _CenteredNormAccum.apply(x, weight, eps)


def gated_residual_accum(branch, residual, gate, post_weight, temperature, eps, kernels=False):
    """``compiled(gated_residual_math)(...)``, the gate's and the post-norm weight's gradients added
    into their ``main_grad``; None when one of those buffers is not usable (the caller runs its own path).
    ``kernels`` (``muse_spark_triton_norms``): the Triton kernels instead of the compiled graphs, for the
    inputs they cover."""
    if not (branch.is_cuda and torch.is_grad_enabled() and accum_target(gate) is not None):
        return None
    if post_weight is not None and accum_target(post_weight) is None:
        return None
    if (
        kernels
        and residual.shape == branch.shape
        and residual.dtype == branch.dtype
        and residual.device == branch.device
        and norm_kernels.usable(branch, gate, post_weight)
    ):
        return _GatedResidualKernels.apply(branch, residual, gate, post_weight, temperature, eps)
    return _GatedResidualAccum.apply(branch, residual, gate, post_weight, temperature, eps)
