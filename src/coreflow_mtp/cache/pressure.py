"""Request-driven completed-cache pressure handling around native admission.

No GPU capacity is guessed here.  vLLM's own coordinator accounts for hybrid
groups, prefix hits, and speculative lookahead, and its allocator still makes
every admission decision.  This wrapper must run on the serialized EngineCore
scheduling boundary, never concurrently with another allocation operation.
"""
from __future__ import annotations

from numbers import Integral
import time

from .eviction import gpu_eviction_order


_MISSING = object()


def _prefix_hit_block_ids(args, kwargs):
    # Bound KVCacheManager.allocate_slots arguments are request, new tokens,
    # newly computed tokens, newly computed blocks, ... .
    blocks = kwargs.get("new_computed_blocks", args[3] if len(args) > 3 else None)
    if blocks is None:
        return set()
    return {block.block_id for group in blocks.blocks for block in group
            if not getattr(block, "is_null", False)}


def _increment(scheduler, name):
    scheduler.cf_counters[name] = scheduler.cf_counters.get(name, 0) + 1


def allocate_with_cache_pressure(scheduler, native_allocate, *args, **kwargs):
    """Retry failed native admission after each minimal completed-owner eviction.

    Still-protected leases become eligible only after native allocation fails
    for actual memory pressure.  A coordinator demand greater than the entire
    pool (e.g. Mamba's same-step cache-hit sentinel), or an unobserved/invalid
    demand, causes no eviction.  Each victim is attempted once, and the native
    allocator is retried immediately because shared reference-counted blocks
    can release less capacity than the completed entry's apparent footprint.

    Prefix-hit owners are excluded while their not-yet-touched native block
    objects are pending admission.  Active request KV is never passed to the
    completed-entry selector or freed by this wrapper.  If CPU retention is
    full, release only the selected versioned completed owner.  Other failures
    propagate without discarding that owner or revoking its lease.
    """
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    pool = manager.block_pool
    method_name = "get_num_blocks_to_allocate"
    native_count = getattr(coordinator, method_name)
    original_override = vars(coordinator).get(method_name, _MISSING)
    observed_need = None
    attempted = set()
    attempted_keys = set()
    prefix_hit_ids = _prefix_hit_block_ids(args, kwargs)

    def observe_native_count(*count_args, **count_kwargs):
        nonlocal observed_need
        result = native_count(*count_args, **count_kwargs)
        observed_need = result
        return result

    setattr(coordinator, method_name, observe_native_count)
    try:
        while True:
            observed_need = None
            result = native_allocate(*args, **kwargs)
            if result is not None:
                return result
            if (isinstance(observed_need, bool)
                    or not isinstance(observed_need, Integral)):
                return None
            free = pool.get_num_free_blocks()
            if not free < observed_need <= pool.num_gpu_blocks:
                return None

            excluded = set(attempted)
            for entry in scheduler.cf_entries.values():
                key = scheduler._cf_key(entry["query_id"], entry["invocation_id"])
                if key in attempted_keys:
                    excluded.add(entry["entry_id"])
            if prefix_hit_ids:
                for entry in scheduler.cf_entries.values():
                    if entry.get("location") == "gpu" and any(
                        block.block_id in prefix_hit_ids
                        for block in scheduler._cf_unique_blocks(entry)
                    ):
                        excluded.add(entry["entry_id"])
            ordered = gpu_eviction_order(scheduler.cf_entries.values(),
                now=time.monotonic(), include_protected=True,
                exclude_entry_ids=excluded)
            if not ordered:
                return None
            victim = ordered[0]
            identifier = victim["entry_id"]
            attempted.add(identifier)
            key = scheduler._cf_key(victim["query_id"], victim["invocation_id"])
            attempted_keys.add(key)
            deadline = victim.get("keepalive_until")
            protected = bool(victim.get("keep_cache_in_gpu", False)) and not (
                victim.get("expired_keepalive", False)
                or deadline is not None and deadline <= time.monotonic())
            try:
                scheduler._cf_offload(victim)
            except MemoryError:
                released = scheduler._cf_release(key, expected_entry_id=identifier)
                if not released.get("released", False):
                    continue
                _increment(scheduler, "pressure_releases")
            else:
                _increment(scheduler, "pressure_offloads")
            victim["keep_cache_in_gpu"] = False
            victim.pop("keepalive_until", None)
            victim.pop("expired_keepalive", None)
            if protected:
                _increment(scheduler, "lease_revocations")
    finally:
        if original_override is _MISSING:
            delattr(coordinator, method_name)
        else:
            setattr(coordinator, method_name, original_override)
