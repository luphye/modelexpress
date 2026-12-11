# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Triton fused checksum must be bit-identical to the eager formulation.

safe_checksum's eager body is the reference: on CUDA the fused kernel is
validated against it on the first call, and every digest here is cross-checked
independently so a regression in either path fails loudly rather than
corrupting P2P transfers.
"""

import pytest
import torch

import modelexpress.tensor_utils as tensor_utils
from modelexpress.tensor_utils import (
    _eager_checksum_flat,
    _fused_checksum,
    safe_checksum,
    warm_fused_checksum,
)


def _reset_fused_state():
    tensor_utils._fused_checksum_state = None


def _digest_of(t):
    flat = t.detach().contiguous().reshape(-1).view(torch.uint8)
    return format(_eager_checksum_flat(flat), "08x")


def test_empty_tensor_digest_is_zero():
    assert safe_checksum(torch.zeros(0)) == "00000000"
    assert safe_checksum(torch.zeros(0, dtype=torch.bfloat16)) == "00000000"


def test_cpu_sizes_match_eager_reference():
    # The CPU path is eager either way; this guards the refactor of the eager
    # body into _eager_checksum_flat, including the >16MB multi-chunk case.
    for n in (1, 7, 4096, 3 * 1024 * 1024 + 17):
        t = torch.randint(0, 256, (n,), dtype=torch.uint8)
        assert safe_checksum(t) == _digest_of(t)


def test_high_byte_values_match_eager_reference():
    # Bytes >= 128 exercise the int8 sign-extension handling in the kernel
    # design; on CPU they simply confirm eager behavior is preserved.
    t = torch.full((1024,), 255, dtype=torch.uint8)
    assert safe_checksum(t) == _digest_of(t)
    t2 = torch.tensor([0, 127, 128, 255, 1, 254], dtype=torch.uint8)
    assert safe_checksum(t2) == _digest_of(t2)


def test_warm_helper_is_safe_on_cpu():
    # No CUDA locally: the warm helper must return False (fused unusable)
    # without raising and without corrupting the fused state.
    assert warm_fused_checksum("cpu") is False
    assert tensor_utils._fused_checksum_state is None


def test_fused_disabled_state_short_circuits(monkeypatch):
    monkeypatch.setattr(tensor_utils, "_fused_checksum_state", False)
    t = torch.arange(1024, dtype=torch.float32)
    flat = t.reshape(-1).view(torch.uint8)
    assert _fused_checksum(flat) is None
    assert safe_checksum(t) == _digest_of(t)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestFusedOnCUDA:
    def setup_method(self):
        _reset_fused_state()

    def test_bit_identity_vs_eager(self):
        cases = [
            torch.randint(0, 256, (1,), dtype=torch.uint8, device="cuda"),
            torch.randint(0, 256, (4096,), dtype=torch.uint8, device="cuda"),
            # A size that is not a multiple of the kernel's per-program payload.
            torch.randint(
                0, 256, (100_003,), dtype=torch.uint8, device="cuda"
            ),
            # Crosses the eager 16MB chunk boundary.
            torch.randint(
                0, 256,
                (17 * 1024 * 1024 + 3,), dtype=torch.uint8, device="cuda",
            ),
            # Bytes >= 128: the int8 load sign-extends before & 0xFF.
            torch.full(
                (65_537,), 255, dtype=torch.uint8, device="cuda"
            ),
            # Digests are over raw bytes of any dtype.
            torch.randn(777, device="cuda", dtype=torch.float32),
            torch.randn(511, device="cuda", dtype=torch.bfloat16),
        ]
        for t in cases:
            assert safe_checksum(t) == _digest_of(t), t.shape
        # The first call must have validated the fused path and left it on.
        assert tensor_utils._fused_checksum_state is True

    def test_non_contiguous_input_matches(self):
        base = torch.randint(
            0, 256, (256, 256), dtype=torch.uint8, device="cuda"
        )
        t = base.t()  # non-contiguous: safe_checksum copies via .contiguous()
        assert safe_checksum(t) == _digest_of(t)

    def test_mismatch_disables_fused_path(self, monkeypatch):
        from modelexpress import checksum_kernels

        monkeypatch.setattr(
            checksum_kernels, "triton_checksum", lambda flat: 12345
        )
        t = torch.randint(0, 256, (1024,), dtype=torch.uint8, device="cuda")
        flat = t.reshape(-1).view(torch.uint8)
        # The wrong kernel digest must be rejected: None falls back to eager.
        assert _fused_checksum(flat) is None
        assert tensor_utils._fused_checksum_state is False
        monkeypatch.undo()
        # safe_checksum still returns the correct digest while disabled.
        assert safe_checksum(t) == _digest_of(t)
