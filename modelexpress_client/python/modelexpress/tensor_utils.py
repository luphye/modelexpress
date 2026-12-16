# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tensor collection, inspection, and registration utilities for MxModelLoader."""

from __future__ import annotations

import json
import logging
import types
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import cast

import torch
import torch.nn as nn

from .accelerators import AcceleratorBackend, CudaAcceleratorBackend

logger = logging.getLogger("modelexpress.tensor_utils")


def _resolve_accelerator_backend(
    accelerator_backend: AcceleratorBackend | None,
) -> AcceleratorBackend:
    return accelerator_backend or CudaAcceleratorBackend()


# Bounds the int64 scratch per chunk to 8x this many bytes.
_CHECKSUM_CHUNK_BYTES = 16 * 1024 * 1024


def _eager_checksum_flat(flat: torch.Tensor) -> int:
    """Reference digest of a flat uint8 tensor.

    This is the original per-16MB-chunk formulation, kept as the bit-exact
    baseline the Triton kernel is checked against by
    tests/test_fused_checksum.py, and as the fallback path when triton
    or CUDA is unavailable.
    """
    total = torch.zeros((), device=flat.device, dtype=torch.int64)
    for start in range(0, flat.numel(), _CHECKSUM_CHUNK_BYTES):
        chunk = flat[start:start + _CHECKSUM_CHUNK_BYTES]
        idx = torch.arange(
            start, start + chunk.numel(), device=flat.device, dtype=torch.int64
        )
        weights = (idx * 2654435761 + 1) & 0xFFFFFFFF
        mixed = (chunk.to(torch.int64) * weights) & 0xFFFFFFFF
        total = (total + mixed.sum()) & 0xFFFFFFFF
    return int(total.item())


def _fused_checksum(flat: torch.Tensor) -> str | None:
    """Triton fused digest of a flat uint8 tensor; None when unavailable.

    Unavailable means a CPU-resident tensor, or triton missing / failing to
    compile or launch. Bit-identity with the eager formulation is enforced
    by tests/test_fused_checksum.py (both paths must produce the same
    digest, so a source's publish digests and a target's verify digests
    agree regardless of which path each side takes).
    """
    if flat.numel() == 0:
        return "00000000"
    if not flat.is_cuda:
        return None
    try:
        from .checksum_kernels import triton_checksum

        digest = triton_checksum(flat.view(torch.int8))
    except Exception as exc:
        logger.info(
            "Triton fused checksum raised (%s); using the eager formulation",
            exc,
        )
        return None
    if digest is None:
        return None
    return format(digest, "08x")


def warm_fused_checksum(device) -> bool:
    """Trigger (and validate) the triton checksum kernel on a tiny tensor.

    A cold triton compile costs ~1-2s of CPU time; calling this from a
    background thread at the start of a load lets the compile happen
    while the loader is busy with dummy-weight post-processing, instead
    of landing inside the transfer's verify step. Also a no-op when
    triton or the device is unavailable. Returns whether the fused path
    is usable.
    """
    try:
        import time as _time

        start = _time.perf_counter()
        t = torch.zeros(16, dtype=torch.uint8, device=device)
        usable = _fused_checksum(t) is not None
        logger.info(
            "[TIMING] checksum kernel warmup: %.2fs (fused path usable=%s)",
            _time.perf_counter() - start,
            usable,
        )
        return usable
    except Exception as exc:
        logger.info("checksum kernel warmup failed: %s", exc)
        return False


def safe_checksum(tensor: torch.Tensor) -> str:
    """Compute a fast fingerprint of tensor contents, staying on GPU when possible.

    Uses position-weighted mixing with Knuth's multiplicative constant so that
    permutations of the same bytes and compensating ±1 byte pairs produce
    different fingerprints — a plain byte sum collides on both.

    CUDA tensors use a Triton fused kernel (bit-identical to the eager
    formula, enforced by tests); CPU tensors and any triton failure fall
    back to the eager formulation.
    """
    try:
        t = tensor.detach().contiguous()
        if t.dim() == 0:
            t = t.unsqueeze(0)
        flat = t.reshape(-1).view(torch.uint8)
        fused = _fused_checksum(flat)
        if fused is not None:
            return fused
        return format(_eager_checksum_flat(flat), "08x")
    except Exception as e:
        return f"err:{e}"

# Memoized digests for publish-after-verify reuse. Keyed by
# (device, data_ptr, nbytes, dtype); invalidated whenever an RDMA write
# path rewrites local memory (see invalidate_tensor_checksum_cache).
_CHECKSUM_MEMO: dict[tuple[str, int, int, str], str] = {}


def invalidate_tensor_checksum_cache() -> None:
    """Drop all memoized digests: local tensor memory contents changed.

    Called by every NIXL path that writes into local memory (weight receive,
    reshard read batches), so a later safe_checksum_memoized call can never
    serve a digest computed over pre-write bytes.
    """
    _CHECKSUM_MEMO.clear()


def safe_checksum_memoized(tensor: torch.Tensor) -> str:
    """safe_checksum with a (device, data_ptr, size, dtype) memo.

    The RDMA receive path verifies every tensor digest right after the
    transfer, then the publish path recomputes the same digests seconds
    later over unchanged memory. The memo turns the second full 100+ GB
    checksum pass into dict lookups. Any path that rewrites tensor memory
    must call invalidate_tensor_checksum_cache() first.
    """
    key = (
        str(tensor.device),
        tensor.data_ptr(),
        tensor.numel() * tensor.element_size(),
        str(tensor.dtype),
    )
    digest = _CHECKSUM_MEMO.get(key)
    if digest is None:
        digest = safe_checksum(tensor)
        _CHECKSUM_MEMO[key] = digest
    return digest


@contextmanager
def capture_tensor_attrs(accelerator_backend: AcceleratorBackend):
    """Intercept bare accelerator tensor assignments during post-load processing.

    vLLM's post-processing (quant methods, attention backends) may create
    tensor attributes via plain setattr (e.g. self.W_UV = tensor) instead
    of register_buffer. These are invisible to named_parameters/named_buffers
    and would be missing from the RDMA manifest.

    This context manager patches nn.Module.__setattr__ to auto-promote such
    tensors to non-persistent buffers, making them discoverable by
    named_buffers() and thus included in the manifest.
    """
    original_setattr = nn.Module.__setattr__

    def capturing_setattr(self, name, value):
        if (isinstance(value, torch.Tensor)
                and not isinstance(value, nn.Parameter)
                and accelerator_backend.is_accel_tensor(value)
                and name not in self._parameters
                and name not in self._buffers
                and name not in self._modules):
            if hasattr(self, name):
                try:
                    delattr(self, name)
                except AttributeError:
                    pass
            self.register_buffer(name, value, persistent=False)
            logger.debug(
                "Captured bare accelerator tensor: %s.%s (shape=%s, dtype=%s)",
                type(self).__name__, name, list(value.shape), value.dtype,
            )
        else:
            original_setattr(self, name, value)

    nn.Module.__setattr__ = capturing_setattr
    try:
        yield
    finally:
        nn.Module.__setattr__ = original_setattr


def _has_own_dict(obj: object) -> bool:
    """Whether obj carries an instance dict worth walking.

    ``hasattr`` reaches ``__getattr__`` on objects without a real ``__dict__``,
    and a lazy proxy can raise there, so a raising probe means "not a
    container" rather than aborting the whole scan.
    """
    try:
        return hasattr(obj, "__dict__")
    except Exception:
        return False


def _find_hidden_accel_tensors(
    obj: object,
    visited: set[int],
    accelerator_backend: AcceleratorBackend,
    depth: int = 0,
    *,
    exclude: Callable[[object], bool] | None = None,
    _segments: tuple = (),
    record: list | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Recursively find accelerator tensors in a non-Module Python object graph.

    Known limitation: objects using ``__slots__`` are skipped because they
    lack ``__dict__``. No current vLLM quant class uses slots, but any
    upstream adoption would silently cause hidden tensors to be missed —
    which is exactly the bug class this function exists to fix.

    ``record`` (optional) collects ``(segments, tensor)`` pairs in addition to
    the flat names: ``segments`` is the ordered traversal of attribute names,
    dict keys, and list indices that reached the tensor, exactly as taken.
    adopt_hidden_tensors serializes them so a later process can replay the
    adoption without re-walking the graph. Values are either str attribute
    names / str(dict key) or int list indices.
    """
    if depth > 20 or id(obj) in visited:
        return []
    visited.add(id(obj))

    if exclude is not None and exclude(obj):
        return []

    results: list[tuple[str, torch.Tensor]] = []

    if isinstance(obj, torch.Tensor):
        tensor = cast(torch.Tensor, obj)
        if accelerator_backend.is_accel_tensor(tensor) and tensor.numel() > 0:
            results.append(("t", tensor))
            if record is not None:
                record.append((_segments, tensor))
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(list(obj)):
            for path, tensor in _find_hidden_accel_tensors(
                item,
                visited,
                accelerator_backend,
                depth + 1,
                exclude=exclude,
                _segments=(*_segments, ("i", i)),
                record=record,
            ):
                results.append((f"{i}_{path}", tensor))
    elif isinstance(obj, dict):
        # snapshot: traversal can trigger lazy attributes that mutate the
        # container we are walking (seen on SGLang's K3 object graph)
        for k, v in list(obj.items()):
            for path, tensor in _find_hidden_accel_tensors(
                v,
                visited,
                accelerator_backend,
                depth + 1,
                exclude=exclude,
                _segments=(*_segments, ("k", k)),
                record=record,
            ):
                results.append((f"{k}_{path}", tensor))
    elif not isinstance(obj, (type, nn.Module, types.ModuleType)) and _has_own_dict(
        obj
    ):
        # Module objects are import registries, not tensor containers, and
        # walking them trips lazy-import machinery (transformers' _LazyModule
        # raises for classes absent from the installed version). Any attribute
        # may also be a property that raises, so failures skip that attribute
        # rather than taking the whole registration down.
        for attr_name, attr_val in list(vars(obj).items()):
            if attr_name.startswith("__"):
                continue
            try:
                nested = _find_hidden_accel_tensors(
                    attr_val,
                    visited,
                    accelerator_backend,
                    depth + 1,
                    exclude=exclude,
                    _segments=(*_segments, ("a", attr_name)),
                    record=record,
                )
            except Exception as exc:
                logger.debug(
                    "Skipping attribute %s on %s while scanning for hidden "
                    "tensors: %s",
                    attr_name, type(obj).__name__, exc,
                )
                continue
            for path, tensor in nested:
                results.append((f"{attr_name}_{path}", tensor))

    return results


#: Attribute names never adopted into the RDMA manifest, however many
#: accelerator tensors they hold.
#:
#: ``kv_cache`` is runtime inference state, not weight-derived state. vLLM's
#: Mamba/GDN layers keep their conv/ssm state in a plain tuple
#: (``mamba/abstract.py``: ``self.kv_cache = tuple(states)``), which is exactly
#: the shape of object this function recurses into, so without an exclusion the
#: state tensors get adopted and published like weights. Three reasons not to:
#:
#:   * the target allocates its own KV cache and wakes it separately from
#:     weights, so a source's cache is never what it should be running on;
#:   * the entries are per-sequence state, meaningless to another replica; and
#:   * they are non-contiguous views into the KV-cache arena, so
#:     collect_module_tensors widens each to its whole underlying storage --
#:     1.48 GiB per layer against a 68 MB tensor. On a Qwen3-Next-80B restore
#:     that added 18.6 GB to the manifest and made registration fail outright:
#:     the arena is multi-handle VMM memory, and ibv_reg_mr rejects a range
#:     spanning cuMemCreate boundaries with EFAULT, which fails the whole
#:     transfer.
#:
#: Only reachable after a restore: on a cold load the attribute still holds
#: placeholder empty tensors, which are skipped for having no elements.
#:
#: ``aot_compiled_fn`` is the torch.compile artifact vLLM attaches to the model
#: after warmup. Its example inputs are accelerator tensors, so a reload --
#: which discovers tensors on an already compiled model -- would publish them
#: as weights: a cold-loaded target never has them, and a reloaded one would
#: have its own overwritten.
_NEVER_ADOPTED_ATTRS = frozenset({"kv_cache", "aot_compiled_fn"})


def adopt_hidden_tensors(
    model: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    exclude: Callable[[object], bool] | None = None,
    record: list | None = None,
) -> int:
    """Register hidden accelerator tensors as module buffers for RDMA transfer.

    process_weights_after_loading may create accelerator tensors stored on plain
    Python objects attached to modules (e.g. quant configs, kernel objects,
    dataclasses) rather than as nn.Module parameters or buffers. These are
    invisible to named_parameters()/named_buffers() and thus missing from
    the RDMA manifest, causing incorrect inference on the target.

    This function scans each module's non-Module attributes recursively for
    any accelerator tensors not already registered, and adopts them as
    non-persistent buffers so they appear in the manifest and get transferred.
    The optional exclude predicate skips engine-owned objects and their subtrees.

    Attributes named in _NEVER_ADOPTED_ATTRS are skipped: the scan is looking
    for weight-derived state, and not every tensor hanging off a module is that.

    ``record`` collects one JSON-serializable entry per adopted tensor (module
    path, attribute, structured resolution steps, buffer name, shape, dtype) so
    a compatible target can replay this adoption (adopt_hidden_tensors_from_map)
    without re-walking the object graph.
    """
    import time
    start = time.perf_counter()
    backend = _resolve_accelerator_backend(accelerator_backend)

    existing_ptrs: set[int] = set()
    for _, p in model.named_parameters():
        existing_ptrs.add(p.data_ptr())
    for _, b in model.named_buffers():
        existing_ptrs.add(b.data_ptr())

    adopted = 0
    for _module_name, module in model.named_modules():
        for attr_name in list(vars(module)):
            if attr_name in _NEVER_ADOPTED_ATTRS:
                continue
            attr_val = getattr(module, attr_name, None)
            if attr_val is None:
                continue
            if isinstance(attr_val, (torch.Tensor, nn.Parameter, nn.Module)):
                continue

            # The flat names and the structured segments come back index-
            # aligned: both are appended in the same branch of the finder.
            segments_record: list = []
            tensors = _find_hidden_accel_tensors(
                attr_val,
                visited=set(),
                accelerator_backend=backend,
                exclude=exclude,
                record=segments_record,
            )
            for idx, (tensor_path, tensor) in enumerate(tensors):
                if tensor.data_ptr() in existing_ptrs:
                    continue
                safe_path = (
                    tensor_path.replace(".", "__dot__")
                    .replace("[", "")
                    .replace("]", "")
                )
                buf_name = f"_mx_{attr_name}_{safe_path}"
                if hasattr(module, buf_name):
                    suffix = 0
                    while hasattr(module, f"{buf_name}_{suffix}"):
                        suffix += 1
                    buf_name = f"{buf_name}_{suffix}"
                module.register_buffer(buf_name, tensor, persistent=False)
                existing_ptrs.add(tensor.data_ptr())
                adopted += 1
                if record is not None and idx < len(segments_record):
                    record.append({
                        "module": _module_name,
                        "attr": attr_name,
                        "steps": [
                            _recordable_step(step)
                            for step in segments_record[idx][0]
                        ],
                        "buf": buf_name,
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                    })
                logger.debug(
                    "Adopted hidden tensor: %s.%s "
                    "(shape=%s, dtype=%s, from %s.%s)",
                    _module_name, buf_name,
                    list(tensor.shape), tensor.dtype,
                    type(attr_val).__name__, tensor_path,
                )

    elapsed = time.perf_counter() - start
    if adopted:
        logger.info(
            f"Adopted {adopted} hidden accelerator tensors as module buffers "
            f"in {elapsed:.3f}s"
        )
    else:
        logger.debug(f"No hidden accelerator tensors found ({elapsed:.3f}s)")
    return adopted


class HiddenTensorReplayError(RuntimeError):
    """A recorded hidden-tensor adoption entry could not be replayed.

    Raised by adopt_hidden_tensors_from_map when the local object graph does
    not match the recorded resolution steps (different build, changed layout,
    lazy state not yet materialized). Callers fall back to the full walk.
    """


def _recordable_step(step: tuple) -> list:
    """One traversal step as a JSON-safe [kind, value] pair.

    Dict keys can be any hashable (tuples, torch dtypes, ints); anything but
    str scalars is stored via str(). The replay matches dict keys by the same
    rendering, so this is lossless for resolution and keeps json.dumps from
    raising on non-serializable key objects.
    """
    kind, value = step
    if kind == "i":
        return [kind, int(value)]
    if isinstance(value, str):
        return [kind, value]
    return [kind, str(value)]


def _resolve_recorded_step(obj, step):
    """Resolve one recorded traversal step (kind, value) against ``obj``."""
    kind, value = step
    if kind == "a":
        try:
            return getattr(obj, value)
        except AttributeError as exc:
            raise HiddenTensorReplayError(
                f"attribute {value!r} not found on {type(obj).__name__}"
            ) from exc
    if kind == "i":
        try:
            return obj[int(value)]
        except (IndexError, TypeError, KeyError) as exc:
            raise HiddenTensorReplayError(
                f"index {value!r} not reachable in {type(obj).__name__}"
            ) from exc
    if kind == "k":
        # Dict keys round-trip through str(); match by rendered form so
        # tuple/int keys resolve as faithfully as string keys.
        for key in obj.keys():
            if str(key) == str(value):
                return obj[key]
        raise HiddenTensorReplayError(
            f"dict key {value!r} not found in {type(obj).__name__}"
        )
    raise HiddenTensorReplayError(f"unknown step kind {kind!r}")


def adopt_hidden_tensors_from_map(
    model: nn.Module,
    entries: list[dict],
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    exclude: Callable[[object], bool] | None = None,
) -> int:
    """Adopt hidden tensors by replaying recorded adoption entries.

    Each entry is one item of the ``record`` list produced by a source's
    adopt_hidden_tensors walk: (module, attr, steps, buf, shape, dtype). The
    resolution steps are followed against this model's own object graph and
    the reached tensor is registered under the recorded buffer name, so the
    tensor catalog matches the source's manifest without the multi-second
    walk.

    The pass is atomic: every entry is resolved and validated first, and only
    then are buffers registered, so a failure leaves no partial adoption for
    the caller's walk fallback to disentangle.

    Raises HiddenTensorReplayError when any entry does not resolve — the
    caller must fall back to adopt_hidden_tensors.
    """
    import time
    start = time.perf_counter()
    backend = _resolve_accelerator_backend(accelerator_backend)

    existing_ptrs: set[int] = set()
    for _, p in model.named_parameters():
        existing_ptrs.add(p.data_ptr())
    for _, b in model.named_buffers():
        existing_ptrs.add(b.data_ptr())

    resolved: list[tuple[nn.Module, str, torch.Tensor]] = []
    for entry in entries:
        module_name = entry.get("module", "")
        attr_name = entry.get("attr", "")
        buf_name = entry.get("buf", "")
        # The root module records an empty name; get_submodule("") resolves it.
        if attr_name == "" or buf_name == "":
            raise HiddenTensorReplayError(f"malformed entry: {entry!r}")
        try:
            module = model.get_submodule(module_name)
        except AttributeError as exc:
            raise HiddenTensorReplayError(
                f"module {module_name!r} not found"
            ) from exc
        if not hasattr(module, attr_name):
            raise HiddenTensorReplayError(
                f"attribute {attr_name!r} not found on module {module_name!r}"
            )
        obj = getattr(module, attr_name)
        if exclude is not None and exclude(obj):
            raise HiddenTensorReplayError(
                f"attribute {attr_name!r} on {module_name!r} excluded"
            )
        for step in entry.get("steps", []):
            if isinstance(obj, (nn.Module, type, types.ModuleType)):
                # The walk never descends through Modules or import registries;
                # a step crossing one means the graph diverged from the map.
                raise HiddenTensorReplayError(
                    f"step path crossed a {type(obj).__name__} on "
                    f"{module_name!r}"
                )
            obj = _resolve_recorded_step(obj, step)
        if not isinstance(obj, torch.Tensor):
            raise HiddenTensorReplayError(
                f"resolved steps of {module_name}.{attr_name} to "
                f"{type(obj).__name__}, not a tensor"
            )
        if not backend.is_accel_tensor(obj) or obj.numel() == 0:
            raise HiddenTensorReplayError(
                f"resolved tensor of {module_name}.{attr_name} is not a "
                f"non-empty accelerator tensor"
            )
        if list(obj.shape) != list(entry.get("shape", ())):
            raise HiddenTensorReplayError(
                f"shape mismatch for {module_name}.{buf_name}: recorded "
                f"{entry.get('shape')}, found {list(obj.shape)}"
            )
        if str(obj.dtype) != str(entry.get("dtype", "")):
            raise HiddenTensorReplayError(
                f"dtype mismatch for {module_name}.{buf_name}: recorded "
                f"{entry.get('dtype')}, found {str(obj.dtype)}"
            )
        if obj.data_ptr() in existing_ptrs:
            # Same storage already covered by a parameter, buffer, or an
            # earlier entry; the walk's ptr dedup would skip it too.
            continue
        if hasattr(module, buf_name):
            raise HiddenTensorReplayError(
                f"buffer name {buf_name!r} already occupied on {module_name!r}"
            )
        resolved.append((module, buf_name, obj))
        existing_ptrs.add(obj.data_ptr())

    for module, buf_name, tensor in resolved:
        module.register_buffer(buf_name, tensor, persistent=False)

    elapsed = time.perf_counter() - start
    if resolved:
        logger.info(
            f"Adopted {len(resolved)} hidden accelerator tensors from the "
            f"recorded map in {elapsed:.3f}s (walk skipped)"
        )
    return len(resolved)


_HIDDEN_TENSOR_MAP_SCHEMA_VERSION = 1


def serialize_hidden_tensor_entries(entries: list[dict]) -> str:
    """Serialize adoption entries for the tensor manifest's hidden_tensor_map."""
    return json.dumps(
        {"version": _HIDDEN_TENSOR_MAP_SCHEMA_VERSION, "entries": entries},
        separators=(",", ":"),
    )


def parse_hidden_tensor_map(map_json: str) -> list[dict]:
    """Parse a manifest's hidden-tensor adoption map into entries.

    Raises HiddenTensorReplayError on anything but the documented schema, so
    callers uniformly fall back to the walk.
    """
    try:
        payload = json.loads(map_json)
        if (
            not isinstance(payload, dict)
            or payload.get("version") != _HIDDEN_TENSOR_MAP_SCHEMA_VERSION
            or not isinstance(payload.get("entries"), list)
        ):
            raise ValueError("unexpected map schema")
        return payload["entries"]
    except (ValueError, TypeError) as exc:
        raise HiddenTensorReplayError(f"invalid hidden tensor map: {exc}") from exc


def adopt_hidden_tensors_cached(
    model: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    exclude: Callable[[object], bool] | None = None,
    hidden_tensor_map: str | None = None,
) -> tuple[int, str | None]:
    """Adopt hidden tensors, replaying a recorded map when one is available.

    The RDMA strategy passes the source worker's manifest map as
    ``hidden_tensor_map``: a successful replay skips the multi-second object-
    graph walk, and the (locally proven) map is returned for this worker's own
    publication. Any replay failure - absent map, schema drift, graph
    divergence, lazy state not materialized - falls back to the full walk and
    returns the freshly recorded map instead, so the next target inherits a
    valid map either way.

    Returns ``(adopted_count, map_json_or_None)``.
    """
    if hidden_tensor_map:
        try:
            entries = parse_hidden_tensor_map(hidden_tensor_map)
            adopted = adopt_hidden_tensors_from_map(
                model, entries, accelerator_backend, exclude=exclude
            )
            # The replay proved every entry against this very model: publish
            # the received map unchanged rather than re-walking to re-record.
            return adopted, hidden_tensor_map
        except HiddenTensorReplayError as exc:
            logger.warning(
                "Hidden tensor map replay failed (%s); falling back to the "
                "full object-graph walk",
                exc,
            )
    record: list = []
    adopted = adopt_hidden_tensors(
        model, accelerator_backend, exclude=exclude, record=record
    )
    map_json = None
    try:
        map_json = (
            serialize_hidden_tensor_entries(record) if record else None
        )
    except (TypeError, ValueError) as exc:
        # Never let map serialization break the load or the publish path;
        # this worker publishes without a map and the next target walks.
        logger.warning("hidden tensor map serialization failed (%s)", exc)
    return adopted, map_json


def iter_module_tensors(
    module: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
) -> list[tuple[str, torch.Tensor, str]]:
    """Iterate over all accelerator tensors in a module tree.

    Uses named_parameters() and named_buffers() to discover tensors.
    When used with capture_tensor_attrs() wrapping process_weights_after_loading,
    bare tensor attributes (e.g. W_UV, W_UK_T) are auto-promoted to
    non-persistent buffers and thus included in named_buffers().

    Returns:
        List of (qualified_name, tensor, tensor_type) tuples for each
        accelerator tensor.
    """
    backend = _resolve_accelerator_backend(accelerator_backend)
    results: list[tuple[str, torch.Tensor, str]] = []

    for name, param in module.named_parameters():
        if backend.is_accel_tensor(param):
            results.append((name, param, "parameter"))

    for name, buf in module.named_buffers():
        if backend.is_accel_tensor(buf):
            results.append((name, buf, "buffer"))

    return results


def host_resident_parameters(
    module: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
) -> list[str]:
    """Return names of non-empty parameters outside accelerator memory.

    RDMA discovers and transfers accelerator tensors only, so a target keeps
    its initial values for these (e.g. DeepSeek V4.1 Engram tables in pinned
    host memory).
    """
    backend = _resolve_accelerator_backend(accelerator_backend)
    return [
        name
        for name, param in module.named_parameters()
        if param.numel() > 0 and not backend.is_accel_tensor(param)
    ]


def storage_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a flat contiguous uint8 view of a tensor's underlying storage.

    For RDMA we transfer raw storage bytes. Both source and target run
    the same post-processing on the same model architecture, so they
    produce identical storage layouts (same sizes, strides, offsets).
    Transferring the full storage block ensures all views into it
    (including partial views like MLA's W_UV and W_UK_T which share
    storage from a dequantized intermediate) get correct data.

    Multiple tensors sharing the same storage are deduplicated by
    data_ptr() in the caller, so only one transfer per storage block.
    """
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage()
    )


def collect_module_tensors(
    model: nn.Module,
    accelerator_backend: AcceleratorBackend | None = None,
    *,
    preserve_local: Iterable[torch.Tensor] = (),
) -> dict[str, torch.Tensor]:
    """Collect all accelerator tensors from a module tree into a flat dict.

    Uses iter_module_tensors (named_parameters + named_buffers) to find
    tensors, then returns them as a name -> tensor mapping suitable for
    NIXL registration. Bare tensor attributes created during
    process_weights_after_loading are captured as non-persistent buffers
    by the capture_tensor_attrs context manager.

    Contiguous tensors are registered directly. Non-contiguous tensors
    (DeepGemm TMA-aligned FP8 scales, MLA dequantized projections)
    are registered as a flat byte view of their full underlying storage,
    named as ``name.__storage``. This transfers the raw bytes correctly
    because both source and target have identical storage layouts.
    Multiple views into the same storage (e.g. W_UV and W_UK_T sharing
    a dequantized intermediate) are deduplicated by data_ptr so the
    storage is transferred only once.

    Zero-element tensors retain their original names and bypass pointer-based
    deduplication because distinct empty tensors can share a null data_ptr.

    Engine-owned contiguous ``preserve_local`` tensors and buffer aliases fully
    inside their byte ranges are omitted before deduplication. A parameter or
    wider transfer overlapping local state is a classification conflict and
    raises rather than silently dropping required data or overwriting state.
    """
    backend = _resolve_accelerator_backend(accelerator_backend)
    local_ranges: dict[torch.device, set[tuple[int, int]]] = {}
    for local in preserve_local:
        if local.numel() == 0 or not backend.is_accel_tensor(local):
            continue
        if not local.is_contiguous():
            raise ValueError("Local runtime tensors must be contiguous")
        start = local.data_ptr()
        local_ranges.setdefault(local.device, set()).add(
            (start, start + local.numel() * local.element_size())
        )

    def overlaps_local(tensor: torch.Tensor) -> bool:
        start = tensor.data_ptr()
        end = start + tensor.numel() * tensor.element_size()
        return any(
            start < right and left < end
            for left, right in local_ranges.get(tensor.device, ())
        )

    tensors: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    storage_view_count = 0
    skipped_duplicate = 0
    for name, tensor, tensor_type in iter_module_tensors(model, backend):
        t = tensor.data if hasattr(tensor, "data") else tensor

        if t.numel() == 0:
            tensors[name] = t
            continue

        ranges = local_ranges.get(t.device, ())
        if ranges:
            start = t.data_ptr()
            span = 1 + sum(
                (size - 1) * stride for size, stride in zip(t.shape, t.stride())
            )
            end = start + span * t.element_size()
            if any(start < right and left < end for left, right in ranges):
                if tensor_type == "buffer" and any(
                    left <= start and end <= right for left, right in ranges
                ):
                    logger.debug("Preserving local runtime tensor '%s'", name)
                    continue
                raise ValueError(
                    f"Transfer tensor '{name}' overlaps local runtime state"
                )

        if t.is_contiguous():
            ptr = t.data_ptr()
            if ptr in seen_ptrs:
                logger.debug(f"Skipping duplicate tensor '{name}' (same data_ptr)")
                skipped_duplicate += 1
                continue
            seen_ptrs.add(ptr)
            tensors[name] = t
        else:
            sv = storage_view(t)
            if overlaps_local(sv):
                raise ValueError(
                    f"Transfer tensor '{name}.__storage' overlaps local runtime state"
                )
            ptr = sv.data_ptr()
            if ptr in seen_ptrs:
                skipped_duplicate += 1
                continue
            seen_ptrs.add(ptr)
            tensors[f"{name}.__storage"] = sv
            storage_view_count += 1
            # A storage view covers the whole underlying storage, not the
            # tensor, so it can be orders of magnitude larger than the weight
            # that produced it, and can span more than one allocation -- which
            # ibv_reg_mr rejects. When registration fails the log gives only an
            # address and a length, so record both here to make the region
            # identifiable after the fact.
            logger.debug(
                f"Storage view '{name}.__storage': addr=0x{ptr:x} "
                f"bytes={sv.numel()} (tensor itself: "
                f"{t.numel() * t.element_size()} bytes)"
            )

    if storage_view_count:
        logger.info(
            f"Registered {storage_view_count} non-contiguous tensors "
            f"via storage-level byte transfer"
        )
    if skipped_duplicate:
        logger.info(f"Skipped {skipped_duplicate} duplicate tensors (tied weights)")
    return tensors


def log_tensor_summary(
    tensors: dict[str, torch.Tensor], global_rank: int, label: str
) -> None:
    """Log a summary of tensor count, total size, and optionally per-tensor checksums.

    At DEBUG level, logs a checksum for every tensor. Expensive (GPU reduction
    per tensor) — enable via MODEL_EXPRESS_LOG_LEVEL=DEBUG.
    """
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    logger.info(
        f"[Worker {global_rank}] {label}: {len(tensors)} tensors ({total_size / 1e9:.2f} GB)"
    )

    if logger.isEnabledFor(logging.DEBUG):
        for name, t in tensors.items():
            checksum = safe_checksum(t)
            logger.debug(
                f"[Worker {global_rank}] [CHECKSUM] {label} | {name} | "
                f"shape={list(t.shape)} dtype={t.dtype} | {checksum}"
            )
