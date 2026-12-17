###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The unit-test conftest undoes a TF32 switch for matmul that a test leaves changed.

Each case below leaves one switch changed on purpose and checks that the case
before it did not reach it: the switches it starts with are the ones the first
case of this process started with.
"""

import pytest
import torch

from tests.unit_tests.conftest import _tf32_switches

_seen = []


def _allow_tf32_for_matmul():  # what the vision trainer's train() does on a GPU
    torch.backends.cuda.matmul.allow_tf32 = True


def _medium_matmul_precision():
    torch.set_float32_matmul_precision("medium")


def _per_backend_setting_only():  # torch >= 2.9: the other getters raise until this is undone
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32"


@pytest.mark.parametrize(
    "leave_changed",
    [
        _allow_tf32_for_matmul,
        _medium_matmul_precision,
        _per_backend_setting_only,
        None,
    ],
)
def test_switch_a_test_leaves_changed_does_not_reach_the_next_test(leave_changed):
    _seen.append(_tf32_switches())
    assert _seen[-1] is not None and _seen[-1] == _seen[0]
    if leave_changed is not None:
        leave_changed()


def test_without_torch_there_is_nothing_to_restore(monkeypatch):
    monkeypatch.setattr("tests.unit_tests.conftest.torch", None)
    assert _tf32_switches() is None
