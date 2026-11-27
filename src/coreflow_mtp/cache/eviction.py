"""Pure completed-cache victim selection, without allocator or GPU side effects.

The caller owns admission and copy transactions.  In particular, an entry's
block count is *not* the amount of free GPU capacity its removal creates:
completed owners and active requests can share native reference-counted pages.
Recheck the native allocator after each successful offload instead of summing
per-entry sizes or clearing every protected lease.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from numbers import Real
from typing import Any


Entry = Mapping[str, Any]


def _timestamp(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite nonnegative timestamp")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative timestamp")
    return value


def _entry_id(entry: Entry) -> str:
    value = entry.get("entry_id")
    if not isinstance(value, str) or not value:
        raise ValueError("completed cache entry requires a nonempty entry_id")
    return value


def _query_id(entry: Entry) -> str:
    if "query_id" not in entry or entry["query_id"] is None:
        raise ValueError("completed cache entry requires query_id")
    # CacheScheduler._cf_key uses the same textual query identity.
    return str(entry["query_id"])


def gpu_eviction_order(
    entries: Iterable[Entry],
    *,
    now: float,
    include_protected: bool = False,
    exclude_entry_ids: Iterable[str] = (),
) -> list[Entry]:
    """Order completed GPU owners by eligibility, query FCFS, then entry LRU.

    Expired and unprotected entries form the first eligibility class.  Still-
    protected leases are appended only when ``include_protected`` is explicit;
    the caller may revoke one at a safe scheduling boundary if real active-
    request admission remains blocked.  Active requests must not be passed as
    completed owners; any entry not at location ``gpu`` is ignored.

    ``now`` and ``keepalive_until`` use the monotonic clock.  ``query_arrival``,
    ``last_used``, and ``created`` use the same wall-clock time base.  Legacy
    GPU entries without the first two fields fall back to ``created``.  New
    entries should retain the workflow's original ``query_arrival`` through
    later saves, restore, and migration, and update ``last_used`` on real use.

    Entries are neither mutated nor copied.  Re-evaluate after each transaction
    because a CPU-budget eviction can remove another directory entry as well.
    ``exclude_entry_ids`` can protect a restoration target, source transaction,
    or a pending request's native prefix-hit pages from invalidation.
    """
    now = _timestamp(now, "now")
    if not isinstance(include_protected, bool):
        raise ValueError("include_protected must be a boolean")
    excluded = set(exclude_entry_ids)
    candidates = []
    query_arrivals: dict[str, float] = {}
    for entry in entries:
        if entry.get("location") != "gpu":
            continue
        identifier = _entry_id(entry)
        if identifier in excluded:
            continue
        query = _query_id(entry)
        created = _timestamp(entry.get("created"), "created")
        arrival = _timestamp(entry.get("query_arrival", created), "query_arrival")
        used = _timestamp(entry.get("last_used", created), "last_used")
        deadline = entry.get("keepalive_until")
        expired = bool(entry.get("expired_keepalive", False))
        if deadline is not None:
            expired = expired or _timestamp(deadline, "keepalive_until") <= now
        protected = bool(entry.get("keep_cache_in_gpu", False)) and not expired
        query_arrivals[query] = min(query_arrivals.get(query, arrival), arrival)
        if protected and not include_protected:
            continue
        candidates.append((int(protected), query, used, created, identifier, entry))

    candidates.sort(key=lambda row: (
        row[0], query_arrivals[row[1]], row[1], row[2], row[3], row[4],
    ))
    return [row[-1] for row in candidates]


def cpu_fifo_order(
    entries: Iterable[Entry], *, exclude_entry_ids: Iterable[str] = (),
) -> list[Entry]:
    """Return completed CPU owners by actual CPU retention time (FIFO).

    The caller sets ``cpu_retained_at`` only after snapshot/load succeeds, and
    resets it upon a later successful re-entry into CPU.  Creation time, last
    use, and query arrival are deliberately irrelevant to this tier.  Missing
    retention metadata is an error rather than a silent creation-time policy.
    CPU byte accounting and atomic release remain the worker/caller's job.
    """
    excluded = set(exclude_entry_ids)
    candidates = []
    for entry in entries:
        if entry.get("location") != "cpu":
            continue
        identifier = _entry_id(entry)
        if identifier in excluded:
            continue
        retained_at = _timestamp(entry.get("cpu_retained_at"), "cpu_retained_at")
        candidates.append((retained_at, identifier, entry))
    candidates.sort(key=lambda row: (row[0], row[1]))
    return [row[-1] for row in candidates]
