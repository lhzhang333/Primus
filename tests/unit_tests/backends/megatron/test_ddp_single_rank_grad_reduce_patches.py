###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.patches import (
    ddp_single_rank_grad_reduce_patches as patch,
)
from primus.core.patches import PatchContext

SUM = torch.distributed.ReduceOp.SUM
AVG = torch.distributed.ReduceOp.AVG
MAX = torch.distributed.ReduceOp.MAX


class _Group:
    def __init__(self, size):
        self.size = size


class _Calls:
    """A collective that records its calls and returns a marker."""

    def __init__(self, result="work"):
        self.calls = []
        self.result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


@pytest.fixture(autouse=True)
def _world_sizes(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: group.size)


def _ctx(**params):
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


def test_the_patch_is_opt_in():
    assert not patch._enabled(_ctx())
    assert not patch._enabled(_ctx(ddp_skip_single_rank_grad_reduce=False))
    assert patch._enabled(_ctx(ddp_skip_single_rank_grad_reduce=True))


@pytest.mark.parametrize("op", [SUM, AVG])
@pytest.mark.parametrize("async_op", [False, True])
def test_one_rank_reduce_scatter_in_place_issues_nothing(op, async_op):
    original = _Calls()
    reduce_scatter = patch.wrap_reduce_scatter(original)
    grads = torch.arange(12, dtype=torch.float32)
    before = grads.clone()
    shard = grads[:12]

    work = reduce_scatter(shard, grads, op=op, group=_Group(1), async_op=async_op)

    assert original.calls == []
    assert torch.equal(grads, before)
    if async_op:
        assert work.is_completed() and work.wait() is None
    else:
        assert work is None


def test_one_rank_reduce_scatter_copies_into_another_output():
    original = _Calls()
    reduce_scatter = patch.wrap_reduce_scatter(original)
    grads = torch.arange(12, dtype=torch.float32)
    out = torch.zeros(3, 4)

    assert reduce_scatter(out, grads, op=SUM, group=_Group(1), async_op=False) is None

    assert original.calls == []
    assert torch.equal(out.reshape(-1), grads)


def test_one_rank_reduce_scatter_runs_an_op_that_is_no_identity():
    original = _Calls()
    reduce_scatter = patch.wrap_reduce_scatter(original)
    grads = torch.arange(12, dtype=torch.float32)
    group = _Group(1)

    work = reduce_scatter(grads[:12], grads, op=MAX, group=group, async_op=True)

    # run at once (no coalescing manager collects it), the caller still gets a finished handle
    assert len(original.calls) == 1
    assert original.calls[0][1] == {"op": MAX, "group": group, "async_op": False}
    assert work.is_completed()


@pytest.mark.parametrize("async_op", [False, True])
def test_one_rank_all_gather_issues_nothing(async_op):
    original = _Calls()
    all_gather = patch.wrap_all_gather(original)
    params = torch.arange(8, dtype=torch.float32)
    before = params.clone()

    work = all_gather(params, params[:8], group=_Group(1), async_op=async_op)

    assert original.calls == []
    assert torch.equal(params, before)
    assert (work.is_completed() and work.wait() is None) if async_op else work is None

    out = torch.zeros(2, 4)
    all_gather(out, params, group=_Group(1), async_op=async_op)
    assert torch.equal(out.reshape(-1), before)


def test_one_rank_coalescing_manager_yields_a_finished_handle():
    original = _Calls()
    manager = patch.wrap_coalescing_manager(original)

    with manager(_Group(1), async_ops=True) as cm:
        pass

    assert original.calls == []
    assert cm.is_completed() and cm.wait() is None


@pytest.mark.parametrize("group", [None, _Group(2), _Group(4)])
def test_other_groups_keep_their_collectives(group):
    reduce_original, gather_original, manager_original = _Calls("rs"), _Calls("ag"), _Calls("cm")
    grads = torch.arange(12, dtype=torch.float32)

    assert (
        patch.wrap_reduce_scatter(reduce_original)(grads[:6], grads, op=SUM, group=group, async_op=True)
        == "rs"
    )
    assert patch.wrap_all_gather(gather_original)(grads, grads[:6], group=group, async_op=True) == "ag"
    assert patch.wrap_coalescing_manager(manager_original)(group, async_ops=True) == "cm"

    assert reduce_original.calls[0][1] == {"op": SUM, "group": group, "async_op": True}
    assert gather_original.calls[0][1] == {"group": group, "async_op": True}
    assert manager_original.calls == [((group,), {"device": None, "async_ops": True})]
