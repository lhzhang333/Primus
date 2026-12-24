###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""``muse_spark_triton_norms``: the centered norm and the gated residual as Triton kernels (``norm_kernels.py``,
their autograd functions in ``norm_wgrad_accum.py``).

CPU: the kernels under the Triton interpreter (``TRITON_INTERPRET=1``, a subprocess) against autograd of the
region math in ``compiled_norms.py`` (outputs, input gradients, what lands in ``main_grad``), the inputs they
cover and the switch. GPU: the compiled kernels against the same math in BF16, their determinism, and the modules
taking them.
"""

import inspect
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.core.transformer.muse_spark import compiled_norms as cn
from primus.backends.megatron.core.transformer.muse_spark import norm_kernels as nk
from primus.backends.megatron.core.transformer.muse_spark import norm_wgrad_accum as nwa
from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_post_expert_norm import (
    _interpreter_limit,
)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
ROOT = Path(__file__).resolve().parents[5]


def _case(shape, dt, device, scaled, gate0, seed):
    """Both regions as the kernels run them and autograd of the region math: {name: (got, want)}."""
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand(*s):
        return torch.randn(*s, generator=gen, device=device)

    h, temperature, eps, post_eps = shape[-1], 0.3, 1e-5, 1e-8
    x, g = (rand(*shape) * 3).to(dt).requires_grad_(), rand(*shape).to(dt)
    w = (rand(h) * 0.3).to(dt).requires_grad_()
    ref = cn.centered_norm_math(x, (w + 1.0).float(), eps)
    dx_ref, dw_ref = torch.autograd.grad(ref, (x, w), g)
    with torch.no_grad():
        out, rstd = nk.centered_fwd(x, w, eps)
        main = torch.full((h,), 0.25, device=device)  # what is there stays
        dx = nk.centered_bwd(x, w, g, rstd, main)
    assert out.dtype == dx.dtype == dt
    pairs = {"norm": (out, ref), "norm dx": (dx, dx_ref), "norm dw": (main - 0.25, dw_ref)}
    # the gated residual: weightless or input-scaled post norm
    branch, residual = (rand(*shape) * 2).to(dt).requires_grad_(), rand(*shape).to(dt).requires_grad_()
    gate = (gate0 + 0.2 * rand(h)).requires_grad_()
    post = (rand(h) * 0.3).to(dt).requires_grad_() if scaled else None
    post_gain = None if post is None else (post + 1.0).float()
    ref = cn.gated_residual_math(branch, residual, gate, post_gain, temperature, post_eps)
    want = torch.autograd.grad(ref, (branch, residual, gate) + ((post,) if scaled else ()), g)
    with torch.no_grad():
        out, rstd, coef = nk.gated_fwd(branch, residual, gate, post, temperature, post_eps)
        gate_main = torch.zeros(h, device=device)
        post_main = torch.zeros(h, device=device) if scaled else None
        got = nk.gated_bwd(branch, residual, gate, post, g, rstd, coef, temperature, gate_main, post_main)
    assert out.dtype == got[0].dtype == got[1].dtype == dt
    pairs["residual"] = (out, ref)
    names = ("d branch", "d residual", "d gate", "d post weight")
    pairs.update(zip(names, zip(got + (gate_main, post_main), want)))
    return pairs


def _rel(a, b):
    a, b = a.detach().double(), b.detach().double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


_INTERP = (
    "import torch\n"
    "from primus.backends.megatron.core.transformer.muse_spark import compiled_norms as cn\n"
    "from primus.backends.megatron.core.transformer.muse_spark import norm_kernels as nk\n"
    + "".join(inspect.getsource(f) for f in (_case, _rel))
    + r"""
# [rows, H]: one row, several rows per tile, a width that is no power of two, more tiles than programs (a program
# walks several, the last ones past the end), one row per tile
shapes = ((1, 64), (7, 96), (33, 130), (150, 96), (9, 4100))
for dt, tol in ((torch.float32, 2e-5), (torch.float16, 3e-3)):
    for shape in shapes:
        for scaled in (False, True):
            for gate0 in (-0.9, 3.0):  # 3.0: the alpha clamp at 1e-3 is active in most columns
                for name, (a, b) in _case(shape, dt, "cpu", scaled, gate0, sum(shape)).items():
                    e = _rel(a, b)
                    # the gate's gradient is a difference of sums over the rows
                    assert e <= tol * (40 if name == "d gate" else 1), (name, dt, shape, scaled, gate0, e)
# no rows: nothing is launched, nothing is added
x, w, main = torch.empty(0, 64), torch.zeros(64), torch.ones(64)
out, rstd = nk.centered_fwd(x, w, 1e-5)
assert out.shape == nk.centered_bwd(x, w, x, rstd, main).shape == (0, 64) and bool((main == 1).all())
print("ok")
"""
)


def test_the_kernels_match_autograd_of_the_region_math_in_the_interpreter():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in sys.path if p])
    r = subprocess.run([sys.executable, "-c", _INTERP], env=env, capture_output=True, text=True)
    reason = _interpreter_limit(r.stderr) if r.returncode else None
    if reason:
        pytest.skip(
            f"this Triton build's interpreter cannot run the kernels ({reason}); the GPU tests cover them"
        )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-3000:]


class _ReportsCuda(torch.Tensor):
    """A CPU tensor that says it is on the GPU, so the other clauses decide."""

    @property
    def is_cuda(self):
        return True


def test_the_inputs_the_kernels_cover():
    if nk.triton is None:
        pytest.skip("triton is not installed")
    x = torch.zeros(4, 64, dtype=torch.bfloat16).as_subclass(_ReportsCuda)
    w, gate = torch.zeros(64, dtype=torch.bfloat16), torch.zeros(64)
    assert nk.usable(x, w) and nk.usable(x, gate, None) and nk.usable(x, gate, w)
    assert not nk.usable(torch.zeros(4, 64, dtype=torch.bfloat16), w)  # CPU
    assert not nk.usable(torch.zeros(4, 64).as_subclass(_ReportsCuda), w)  # FP32 activations
    assert not nk.usable(torch.zeros(0, 64, dtype=torch.bfloat16).as_subclass(_ReportsCuda), w)  # no rows
    wide = nk._pen.MAX_FUSED_HIDDEN + 1
    assert not nk.usable(
        torch.zeros(1, wide, dtype=torch.bfloat16).as_subclass(_ReportsCuda), torch.zeros(wide)
    )
    assert not nk.usable(x, torch.zeros(63))  # another width
    assert not nk.usable(x, torch.zeros(64, dtype=torch.float16))
    assert not nk.usable(x, torch.zeros(128)[::2])  # not contiguous


def _gated_cfg(**kw):
    return SimpleNamespace(
        hidden_size=256,
        post_norm_eps=1e-8,
        residual_gate_temperature=0.3,
        residual_gate_init_value=-0.9,
        sequence_parallel=False,
        **kw,
    )


@pytest.mark.parametrize("text, on", [(None, False), ("false", False), ("true", True)])
def test_the_switch_is_parsed_strictly(text, on):
    from primus.backends.megatron.core.transformer.muse_spark import norms

    cfg = _gated_cfg(muse_spark_triton_norms=text)
    assert norms.MuseSparkCenteredRMSNorm(cfg, 256).triton_norms is on
    assert norms.MuseSparkGatedResidual(cfg, "mlp").triton_norms is on
    with pytest.raises(ValueError, match="muse_spark_triton_norms"):
        norms.MuseSparkCenteredRMSNorm(SimpleNamespace(hidden_size=8, muse_spark_triton_norms="ture"), 8)


def test_the_entry_points_still_decline_without_a_usable_main_grad():
    x = torch.randn(4, 8)
    w = torch.nn.Parameter(torch.zeros(8))
    assert nwa.centered_norm_accum(x, w, 1e-5, True) is None
    assert nwa.gated_residual_accum(x, x, w, None, 0.3, 1e-6, True) is None


@needs_gpu
@pytest.mark.parametrize("shape", [(600, 1024), (37, 1000), (70, 8192), (1, 4096)])
@pytest.mark.parametrize("scaled", [False, True], ids=["weightless_post", "scaled_post"])
def test_the_kernels_match_the_region_math_on_the_gpu(shape, scaled):
    # BF16 at widths with several rows per tile (1024), a column mask (1000) and one row per tile (the released
    # 8192; 4096): the region's values up to the order of the FP32 sums
    runs = [_case(shape, torch.bfloat16, "cuda", scaled, -0.9, 3) for _ in range(2)]
    for name, (got, want) in runs[0].items():
        assert torch.equal(got, runs[1][name][0]), name  # deterministic
        a, b = got.float(), want.float()  # (a main_grad is FP32, the reference .grad the parameter's dtype)
        assert _rel(a, b) <= 1e-2, name
        if name in ("norm", "residual", "d residual"):  # no cancellation: few elements differ ...
            assert float((a != b).float().mean()) <= 1e-3, name
        if name in ("norm", "d residual"):  # ... and a product chain is one BF16 step off at most
            assert bool(((a - b).abs() <= b.abs() * 2.0**-7).all()), name


@needs_gpu
def test_the_modules_take_the_kernels_with_the_switch():
    from primus.backends.megatron.core.transformer.muse_spark import norms

    cfg = _gated_cfg(
        muse_spark_compile_norms=True, muse_spark_norm_wgrad_accum=True, muse_spark_triton_norms=True
    )
    norm = norms.MuseSparkCenteredRMSNorm(cfg, 256).cuda().bfloat16()
    residual = norms.MuseSparkGatedResidual(cfg, "mlp").cuda().bfloat16()
    params = (norm.weight, residual.gate, residual.post_norm.weight)
    assert [p.dtype for p in params] == [torch.bfloat16, torch.float32, torch.bfloat16]
    for p in params:
        p.main_grad = torch.zeros(256, device="cuda")
        p.grad_added_to_main_grad = False
    x = torch.randn(32, 2, 256, device="cuda").bfloat16().requires_grad_()  # [s, b, h], as the layers pass it
    g = torch.randn(32, 2, 256, device="cuda").bfloat16()
    y = norm(x)
    out = residual.gated(y, x)
    assert type(y.grad_fn).__name__ == "_CenteredNormKernelsBackward"
    assert type(out.grad_fn).__name__ == "_GatedResidualKernelsBackward"
    (dx,) = torch.autograd.grad(out, (x,), g)
    assert all(p.grad_added_to_main_grad is True for p in params)
    # the same call on the region math: the output, the input gradient and what went into main_grad
    ref = cn.gated_residual_math(
        cn.centered_norm_math(x, (norm.weight + 1.0).float(), norm.eps),
        x,
        residual.gate,
        (residual.post_norm.weight + 1.0).float(),
        0.3,
        1e-8,
    )
    want = torch.autograd.grad(ref, (x,) + params, g)
    for got, ref_value in zip((out, dx) + tuple(p.main_grad for p in params), (ref,) + want):
        assert got.shape == ref_value.shape and _rel(got, ref_value.float()) <= 2e-2
