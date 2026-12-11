# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Triton fused kernel for the P2P tensor checksum (see tensor_utils.safe_checksum).

One kernel pass over the raw bytes replaces the eager formulation's ~110x
memory amplification (per-16MB-chunk arange / int64 cast / multiply / mask
temporaries materialize ~1.8GB of traffic per 16MB of payload). The digest
formula is unchanged and bit-identical:

    digest = (sum_i ((byte_i * ((i*2654435761 + 1) & 0xFFFFFFFF))
                    & 0xFFFFFFFF)) mod 2^32

Both int64 products wrap modulo 2^64 exactly like the eager torch ops
(the masked low 32 bits are unaffected by the wrap), and integer
modulo-2^32 addition is order independent, so the atomic reduction
yields the same digest regardless of scheduling.

The caller (tensor_utils._fused_checksum) validates the first fused
result against the eager digest on the same bytes and permanently
disables the fused path on mismatch, so a broken kernel or compile can
never silently corrupt a checksum.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger("modelexpress.checksum_kernels")

_MASK32 = 0xFFFFFFFF
# Elements per tl.arange tile. The whole tile is materialized in int64
# registers, so keep it small: 2048 elements = 16 int64 per thread at
# num_warps=4 (128 threads).
_BLOCK = 2048
# Tiles per program: 64KB of payload per program, which cuts the
# atomic_add count (and its same-address serialization) to
# n_bytes / 64K instead of n_bytes / BLOCK.
_TILES = 32

_kernel = None
_kernel_failed = False


def _load_kernel():
    """Compile (once) and cache the checksum kernel; None when triton is unusable."""
    global _kernel, _kernel_failed
    if _kernel is not None or _kernel_failed:
        return _kernel
    try:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["n_bytes"])
        def _weighted_byte_checksum(
            bytes_ptr,  # *i8: raw bytes of one tensor
            n_bytes,  # i64
            out_ptr,  # *i64: single accumulator, pre-zeroed by the caller
            BLOCK: tl.constexpr,
            TILES: tl.constexpr,
        ):
            pid = tl.program_id(0).to(tl.int64)
            base = pid * (BLOCK * TILES)
            acc = tl.zeros((), dtype=tl.int64)
            for tile in tl.static_range(TILES):
                offs = base + tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
                valid = offs < n_bytes
                # int8 sign-extends on load; & 0xFF recovers the unsigned byte.
                b = (
                    tl.load(bytes_ptr + offs, mask=valid, other=0).to(tl.int64)
                    & 0xFF
                )
                w = (offs * 2654435761 + 1) & 0xFFFFFFFF
                acc += tl.sum((b * w) & 0xFFFFFFFF, axis=0)
            tl.atomic_add(out_ptr, acc)

        _kernel = _weighted_byte_checksum
    except Exception as exc:
        _kernel_failed = True
        logger.info(
            "Triton fused checksum kernel unavailable (%s); "
            "the eager formulation will be used",
            exc,
        )
    return _kernel


def triton_checksum(flat_int8: torch.Tensor) -> int | None:
    """Digest of a flat int8 (raw-byte) CUDA tensor, or None when triton is unusable.

    Returns the low 32 bits of the position-weighted byte sum, matching
    safe_checksum's eager formula bit for bit. Raises propagate to the
    caller, which falls back to the eager path.
    """
    kernel = _load_kernel()
    if kernel is None:
        return None
    import triton

    n = flat_int8.numel()
    out = torch.zeros(1, dtype=torch.int64, device=flat_int8.device)
    grid = (triton.cdiv(n, _BLOCK * _TILES),)
    kernel[grid](flat_int8, n, out, BLOCK=_BLOCK, TILES=_TILES, num_warps=4)
    return int(out.item()) & _MASK32
