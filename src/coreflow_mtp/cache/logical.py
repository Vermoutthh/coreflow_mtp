"""Canonical GatedDeltaNet checkpoint tensors, independent of draft width.

The vLLM GDN allocator stores convolution state as
``[pages, history_size + num_speculative_tokens, channels]``.  At an aligned
prefix checkpoint, the first ``history_size`` rows are the committed history;
the remaining rows are speculative execution workspace.  This follows the
native prefill kernel's ``state_len = convolution_width - 1`` and the align
postprocessor's accepted-state copy into the beginning of a checkpoint page.

These functions do not normalize a live speculative state.  The caller must
select an already aligned/canonical checkpoint, and validate model identity,
checkpoint position, metadata and checksums before restoring it.  They support
the strided tensor views used by the native paged allocator and do not copy its
padding bytes or speculative tail.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch


_FORMAT_VERSION = 1


def _validate_history_size(history_size: int) -> None:
    if type(history_size) is not int or history_size < 1:
        raise ValueError("GDN history_size must be a positive integer")


def _validate_states(conv_pages: torch.Tensor, recurrent_pages: torch.Tensor,
                     history_size: int) -> None:
    _validate_history_size(history_size)
    for name, value, ndim in (("conv", conv_pages, 3),
                               ("recurrent", recurrent_pages, 4)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"GDN {name} state must be a tensor")
        if value.layout != torch.strided or value.ndim != ndim:
            raise ValueError(f"GDN {name} state must be a rank-{ndim} strided tensor")
        if not value.is_floating_point():
            raise ValueError(f"GDN {name} state must use a floating-point dtype")
        if value.device.type == "meta":
            raise ValueError(f"GDN {name} state must have real tensor storage")
        if any(size < 1 for size in value.shape[1:]):
            raise ValueError(f"GDN {name} feature dimensions must be positive")
    if conv_pages.shape[0] != recurrent_pages.shape[0]:
        raise ValueError("GDN convolution and recurrent page counts differ")
    if conv_pages.shape[1] < history_size:
        raise ValueError("GDN convolution page is shorter than its history window")


def pack_gdn_state(conv_pages: torch.Tensor, recurrent_pages: torch.Tensor,
                   history_size: int) -> dict:
    """Copy only the persistent state of selected, canonical checkpoint pages.

    Returned tensors retain their source dtype/device, but own independent,
    contiguous storage.  Integrity hashing, host transfer, and capacity
    accounting belong to the worker's artifact transaction, not this helper.
    """
    _validate_states(conv_pages, recurrent_pages, history_size)
    return {
        "format_version": _FORMAT_VERSION,
        "history_size": history_size,
        "conv": conv_pages[:, :history_size, :].detach().clone(
            memory_format=torch.contiguous_format),
        "recurrent": recurrent_pages.detach().clone(
            memory_format=torch.contiguous_format),
    }


def unpack_gdn_state(payload: Mapping, dest_conv_pages: torch.Tensor,
                     dest_recurrent_pages: torch.Tensor,
                     history_size: int) -> None:
    """Install a canonical checkpoint and zero destination speculative rows.

    All metadata, dimensions and dtypes are checked before either destination
    is modified.  Both sources and the zeroed convolution result are staged
    before writes, so source/destination aliasing is safe.  As with normal
    tensor copies, hardware failures during destination writes require the
    caller's transaction rollback; this function does not publish ownership.
    """
    _validate_states(dest_conv_pages, dest_recurrent_pages, history_size)
    if not isinstance(payload, Mapping):
        raise TypeError("GDN checkpoint must be a mapping")
    if (type(payload.get("format_version")) is not int
            or payload.get("format_version") != _FORMAT_VERSION):
        raise ValueError("unsupported GDN checkpoint format")
    if (type(payload.get("history_size")) is not int
            or payload.get("history_size") != history_size):
        raise ValueError("GDN checkpoint history size does not match destination")
    conv = payload.get("conv")
    recurrent = payload.get("recurrent")
    _validate_states(conv, recurrent, history_size)
    expected_conv_shape = (dest_conv_pages.shape[0], history_size,
                           dest_conv_pages.shape[2])
    if tuple(conv.shape) != expected_conv_shape:
        raise ValueError("GDN checkpoint convolution shape does not match destination")
    if recurrent.shape != dest_recurrent_pages.shape:
        raise ValueError("GDN checkpoint recurrent shape does not match destination")
    if conv.dtype != dest_conv_pages.dtype:
        raise ValueError("GDN checkpoint convolution dtype does not match destination")
    if recurrent.dtype != dest_recurrent_pages.dtype:
        raise ValueError("GDN checkpoint recurrent dtype does not match destination")

    # Stage both states before touching their destination storage.  In native
    # layouts the views may share a raw allocator storage while occupying
    # disjoint ranges, so storage identity alone must not reject such views.
    staged_conv = torch.zeros_like(dest_conv_pages,
                                   memory_format=torch.contiguous_format)
    staged_conv[:, :history_size, :].copy_(conv, non_blocking=False)
    staged_recurrent = recurrent.detach().to(
        device=dest_recurrent_pages.device, copy=True,
        memory_format=torch.contiguous_format)
    with torch.no_grad():
        dest_conv_pages.copy_(staged_conv, non_blocking=False)
        dest_recurrent_pages.copy_(staged_recurrent, non_blocking=False)
