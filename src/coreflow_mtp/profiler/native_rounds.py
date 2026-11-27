"""CPU-only accounting for a captured, synchronous TP=1 native execution.

The input is the original drained ``round_profile`` artifact.  EngineCore
schedule-to-update spans are the costs; worker events are cross-checks, never
a substitute cost.  Every complete round in the supplied window is retained.
No request rate, throughput label, or experimental module is needed here.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping

from coreflow_mtp.allocator.throughput_estimator import (
    MTPExecutionDistribution, MTPResourceLimits, MTPRoundState,
)


POOL = "native_shared_physical_pool"


def _mapping(value, field):
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def _field(row, field):
    try:
        return row[field]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"missing native metadata: {field}") from exc


def _integer(value, field, minimum=0):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _number(value, field, *, positive=False):
    try:
        valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                 and math.isfinite(value) and (not positive or value > 0))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{field} must be a {'positive ' if positive else ''}finite number")
    return value


def _boolean(value, field):
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be an explicit boolean")
    return value


def _sequence(value, field):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be an array")
    return value


def _request_id(value):
    if not isinstance(value, str) or not value:
        raise ValueError("native request_id must be a nonempty string")
    return value


def _requests(row):
    requests = _sequence(_field(row, "requests"), "requests")
    result = {}
    for request in requests:
        request = _mapping(request, "request")
        rid = _request_id(_field(request, "request_id"))
        if rid in result:
            raise ValueError("duplicate native request identity")
        result[rid] = request
    if not result:
        raise ValueError("native scheduled round has no requests")
    return result


def _preempted(row):
    ids = _sequence(_field(row, "preempted_requests"), "preempted_requests")
    for rid in ids:
        _request_id(rid)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate preempted request identity")
    return set(ids)


def join_rounds(scheduler_rows, worker_rows):
    """Join the entire trace by round and request identity.

    The returned columns match the original native calibration protocol.
    Additional validation rejects malformed counters before window selection.
    Cross-round conservation and physical resource evidence are checked by
    :func:`build_native_distribution`.
    """
    scheduler_rows = _sequence(scheduler_rows, "scheduler_rows")
    worker_rows = _sequence(worker_rows, "worker rounds")
    if len(scheduler_rows) != len(worker_rows):
        raise ValueError("scheduler/worker round counts differ")
    rows = []
    previous_end = -math.inf
    for index, (scheduler, worker) in enumerate(zip(scheduler_rows, worker_rows)):
        s = _mapping(scheduler, "scheduler round")
        w = _mapping(worker, "worker round")
        if (_integer(_field(s, "round_index"), "scheduler round_index") != index
                or _integer(_field(w, "round_index"), "worker round_index") != index):
            raise ValueError("noncontiguous native trace")
        su, wu = _requests(s), _requests(w)
        if su.keys() != wu.keys():
            raise ValueError("native request identity mismatch")
        query = _integer(_field(s, "Q_target"), "Q_target", 1)
        if query != _integer(_field(w, "N_scheduled"), "N_scheduled", 1):
            raise ValueError("native target query budget mismatch")
        preempted = _preempted(s)
        if "preempted_requests" in w and preempted != _preempted(w):
            raise ValueError("scheduler/worker preemption identity mismatch")
        for rid, u in su.items():
            v = wu[rid]
            for key in ("C", "prompt_tokens", "query_len"):
                _integer(_field(u, key), key, 1)
            for key in ("computed_before", "output_before", "K_actual", "effective_prefill_tokens", "committed_tokens"):
                _integer(_field(u, key), key)
            for key in ("is_prefill", "is_recompute"):
                _boolean(_field(u, key), key)
            for skey, wkey in (("query_len", "query_len"), ("K_actual", "K_actual"),
                               ("C", "context_committed"), ("computed_before", "kv_computed_before")):
                _integer(_field(v, wkey), wkey, 1 if skey in ("query_len", "C") else 0)
                if u[skey] != v[wkey]:
                    raise ValueError("scheduler/worker shape metadata mismatch")
            if "prompt_tokens_worker" in v:
                if _integer(v["prompt_tokens_worker"], "prompt_tokens_worker", 1) != u["prompt_tokens"]:
                    raise ValueError("scheduler/worker prompt identity mismatch")
            if "is_prefill" in v:
                if _boolean(v["is_prefill"], "worker is_prefill") != u["is_prefill"]:
                    raise ValueError("scheduler/worker prefill metadata mismatch")
            if u["C"] != u["prompt_tokens"] + u["output_before"]:
                raise ValueError("native committed context/output counters disagree")
            if u["computed_before"] > u["C"]:
                raise ValueError("computed history exceeds committed context")
            if u["is_prefill"] != (u["computed_before"] < u["prompt_tokens"]):
                raise ValueError("native prefill flag disagrees with history")
            if u["is_recompute"] != (u["computed_before"] < u["C"] - 1 and u["output_before"] > 0):
                raise ValueError("native recompute flag disagrees with history")
            expected_prefill = (max(0, min(u["computed_before"] + u["query_len"], u["prompt_tokens"])
                                    - u["computed_before"]) if not u["output_before"] else 0)
            if u["effective_prefill_tokens"] != expected_prefill:
                raise ValueError("native effective prefill counter disagrees with history")
            emitted = _sequence(_field(v, "sampled_token_ids"), "sampled_token_ids")
            for token in emitted:
                _integer(token, "sampled token id")
            if not 0 <= u["committed_tokens"] <= len(emitted) <= u["K_actual"] + 1:
                raise ValueError("invalid native committed/sampled token count")
            if u["computed_before"] + u["query_len"] < u["prompt_tokens"] and u["committed_tokens"]:
                raise ValueError("native output committed before prompt completion")
            if not u["output_before"] and u["committed_tokens"] > 1:
                raise ValueError("more than one initial prefill output token")
            if "query_context_first" in v:
                if _integer(v["query_context_first"], "query_context_first", 1) != u["computed_before"] + 1:
                    raise ValueError("worker first query context mismatch")
            if "query_context_last" in v:
                if _integer(v["query_context_last"], "query_context_last", 1) != u["computed_before"] + u["query_len"]:
                    raise ValueError("worker last query context mismatch")
        if sum(u["query_len"] for u in su.values()) != query:
            raise ValueError("native target query budget mismatch")
        if "B_actual" in w and _integer(w["B_actual"], "B_actual", 1) != len(wu):
            raise ValueError("worker request count mismatch")
        if "S_query_history" in w:
            history = sum(u["query_len"] * (2 * u["computed_before"] + u["query_len"] + 1) // 2
                          for u in su.values())
            if _integer(w["S_query_history"], "S_query_history") != history:
                raise ValueError("worker query history counter mismatch")
        begin = _number(_field(s, "engine_start"), "engine_start")
        finish = _number(_field(s, "engine_end"), "engine_end")
        if begin < previous_end or finish <= begin:
            raise ValueError("invalid or nonsequential EngineCore cycle time")
        previous_end = finish
        span = (finish - begin) * 1000
        if not math.isfinite(span):
            raise ValueError("invalid EngineCore cycle time")
        worker_span = _number(_field(w, "round_stream_span_ms"), "round_stream_span_ms", positive=True)
        for field in ("draft_ms", "target_scoring_ms", "rejection_sample_ms", "other_ms"):
            _number(_field(w, field), field)
        if any(w[field] < 0 for field in ("draft_ms", "target_scoring_ms", "rejection_sample_ms")):
            raise ValueError("negative native worker phase time")
        dec = [u for u in su.values() if not u["is_prefill"]]
        pref = [u for u in su.values() if u["is_prefill"]]
        stage = "mixed" if dec and pref else ("pure_decode" if dec else "prefill_only")
        rows.append(dict(round_index=index, engine_start=begin, engine_end=finish,
            mode=stage, B_decode=len(dec), B_prefill=len(pref), Q_target=query,
            decode_contexts=[u["C"] for u in dec], decode_K_actual=[u["K_actual"] for u in dec],
            P_scheduled=sum(u["query_len"] for u in pref),
            P_effective=sum(u["effective_prefill_tokens"] for u in pref),
            prefill_histories_before=[u["computed_before"] for u in pref],
            U_decode=sum(u["committed_tokens"] for u in dec),
            initial_output_tokens=sum(u["committed_tokens"] for u in pref if not u["output_before"]),
            recompute=any(u["is_recompute"] for u in su.values()), preemptions=len(preempted),
            physical_pages=_integer(_field(s, "used_physical_pages_after_allocation"), "physical pages"),
            engine_cycle_ms=span, worker_cycle_ms=worker_span, draft_ms=w["draft_ms"],
            verification_ms=w["target_scoring_ms"], auxiliary_ms=w["rejection_sample_ms"] + w["other_ms"]))
    return rows


def _progress_ledger(scheduler_rows):
    prompts, prefixes, outputs = {}, {}, {}
    initial = Counter()
    unique_by_round, repeated_by_round = [], []
    for row in scheduler_rows:
        unique = repeated = 0
        for u in row["requests"]:
            rid, prompt = u["request_id"], u["prompt_tokens"]
            if prompts.setdefault(rid, prompt) != prompt:
                raise ValueError("changed native request prompt identity")
            if u["output_before"] != outputs.get(rid, 0):
                raise ValueError("nonconserved native request output progress")
            outputs[rid] = u["output_before"] + u["committed_tokens"]
            initial[rid] += int(u["output_before"] == 0 and u["committed_tokens"] > 0)
            before = prefixes.get(rid, 0)
            a = min(prompt, u["computed_before"])
            b = min(prompt, u["computed_before"] + u["query_len"])
            if a > before:
                raise ValueError("unexplained native prompt progress gap or cached input")
            repeated += max(0, min(before, b) - a)
            unique += max(0, b - max(before, a))
            prefixes[rid] = max(before, b)
        unique_by_round.append(unique)
        repeated_by_round.append(repeated)
    if not prompts or prefixes != prompts or any(initial[rid] != 1 for rid in prompts):
        raise ValueError("incomplete native prompt/initial-output ledger; drained full trace required")
    return prompts, outputs, initial, unique_by_round, repeated_by_round


def build_native_distribution(capture: dict, *, k: int, measurement_start: float,
                              measurement_end: float, max_num_batched_tokens: int,
                              max_num_seqs: int, name: str, provenance: str
                              ) -> tuple[MTPExecutionDistribution, MTPResourceLimits, dict]:
    """Validate a complete capture and preserve its measured round mixture.

    Preemption or replay anywhere in the full capture leaves an explicit
    unsupported distribution (``preemption_free=False``), including replay
    before the first output that older recompute flags did not identify.
    Memory uses the full-trial reserved-memory increase beyond the measured
    baseline and its measured device-free headroom, plus ONE physical pool.
    """
    capture = _mapping(capture, "capture")
    if _integer(_field(capture, "schema"), "native capture schema", 1) != 1:
        raise ValueError("unsupported native capture schema")
    _integer(k, "K")
    start = _number(measurement_start, "measurement_start")
    end = _number(measurement_end, "measurement_end")
    if end <= start:
        raise ValueError("invalid native measurement boundary")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("native distribution name is required")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("native capture provenance is required")
    workers = _sequence(_field(capture, "worker_captures"), "worker_captures")
    memories = _sequence(_field(capture, "memory_at_begin"), "memory_at_begin")
    if len(workers) != 1 or len(memories) != 1:
        raise ValueError("TP=1 requires exactly one worker capture and one memory baseline")
    worker = _mapping(workers[0], "worker capture")
    memory = _mapping(memories[0], "memory baseline")
    if "observer_configuration" in worker:
        config = _mapping(worker["observer_configuration"], "observer_configuration")
        for field in ("record_events", "record_metadata"):
            if not _boolean(_field(config, field), field):
                raise ValueError("native capture requires event timing and request metadata")
    total_pages = _integer(_field(capture, "total_physical_pages"), "total_physical_pages", 1)
    reserved = _integer(_field(memory, "reserved_bytes"), "baseline reserved_bytes")
    peak_reserved = _integer(_field(worker, "peak_reserved_bytes"), "peak_reserved_bytes")
    headroom = _integer(_field(memory, "device_free_bytes"), "device_free_bytes")
    workspace = max(0, peak_reserved - reserved)
    limits = MTPResourceLimits(max_num_batched_tokens, max_num_seqs, {POOL: total_pages}, headroom)
    limits.validate()
    scheduler = _sequence(_field(capture, "scheduler_rows"), "scheduler_rows")
    joined = join_rounds(scheduler, _field(worker, "rounds"))
    prompts, outputs, initial, unique, repeated = _progress_ledger(scheduler)
    preempted_ids = {rid for row in scheduler for rid in row["preempted_requests"]}
    if not preempted_ids <= prompts.keys():
        raise ValueError("preempted native request identity absent from full trace")
    for i, (native, row) in enumerate(zip(scheduler, joined)):
        if (row["Q_target"] > max_num_batched_tokens
                or row["B_decode"] + row["B_prefill"] > max_num_seqs
                or row["physical_pages"] > total_pages):
            raise ValueError("native resource evidence violates engine or physical-pool limits")
        for u in native["requests"]:
            if u["K_actual"] > k:
                raise ValueError("native speculative width exceeds configured K")
            if not u["is_prefill"] and not u["is_recompute"] and u["query_len"] != u["K_actual"] + 1:
                raise ValueError("native decode query does not match actual speculative width")
        # The local old counter includes a replayed prompt before first output.
        # Unique progress supplies the effective prefill ledger in that case.
        if unique[i] > row["P_effective"]:
            raise ValueError("unique prompt progress exceeds captured effective prefill")
    indices = [i for i, r in enumerate(joined) if start <= r["engine_start"] and r["engine_end"] <= end]
    if not indices:
        raise ValueError("no complete engine cycles inside measurement window")
    full_preemptions = sum(r["preemptions"] for r in joined)
    flagged_recomputes = sum(r["recompute"] for r in joined)
    replay_rounds = sum(n > 0 for n in repeated)
    recomputes = sum(r["recompute"] or repeated[i] > 0 for i, r in enumerate(joined))
    states = []
    for i in indices:
        row, native = joined[i], scheduler[i]
        dec = [u for u in native["requests"] if not u["is_prefill"]]
        pref = [u for u in native["requests"] if u["is_prefill"]]
        states.append(MTPRoundState(stage="prefill" if pref else "decode", weight=1.,
            seconds=row["engine_cycle_ms"] / 1000.,
            decode_contexts=tuple(u["C"] for u in dec),
            decode_query_lens=tuple(u["query_len"] for u in dec),
            prefill_query_lens=tuple(u["query_len"] for u in pref),
            decode_tokens=row["U_decode"], effective_prefill_tokens=unique[i],
            initial_output_tokens=row["initial_output_tokens"], required_pages={POOL: row["physical_pages"]},
            preemptions=row["preemptions"], recompute=bool(row["recompute"] or repeated[i])))
    mode = MTPExecutionDistribution(name=name, k=k, states=tuple(states), workspace_bytes=workspace,
        profiling_supported=True, native_shape_supported=True,
        preemption_free=not (full_preemptions or recomputes), provenance=provenance)

    def ledger(selected):
        rows = [joined[i] for i in selected]
        return dict(rounds=len(rows), effective_prefill_tokens=sum(unique[i] for i in selected),
            captured_effective_prefill_tokens=sum(r["P_effective"] for r in rows),
            scheduled_prefill_tokens=sum(r["P_scheduled"] for r in rows),
            committed_decode_tokens=sum(r["U_decode"] for r in rows),
            initial_output_tokens=sum(r["initial_output_tokens"] for r in rows),
            other_prefill_output_tokens=sum(u["committed_tokens"] for i in selected
                for u in scheduler[i]["requests"] if u["is_prefill"] and u["output_before"]),
            committed_output_tokens=sum(u["committed_tokens"] for i in selected for u in scheduler[i]["requests"]),
            preemptions=sum(r["preemptions"] for r in rows),
            flagged_recompute_rounds=sum(r["recompute"] for r in rows),
            recompute_rounds=sum(joined[i]["recompute"] or repeated[i] > 0 for i in selected),
            prompt_replay_rounds=sum(repeated[i] > 0 for i in selected),
            repeated_prompt_tokens=sum(repeated[i] for i in selected),
            stage_rounds=dict(Counter(r["mode"] for r in rows)))

    audit = dict(full_rounds=len(joined), inside_rounds=len(indices), inside_round_indices=indices,
        measurement_start=start, measurement_end=end, timing="engine_cycle_ms",
        full_trial_preemptions=full_preemptions, full_trial_recompute_rounds=recomputes,
        full_trial_flagged_recompute_rounds=flagged_recomputes,
        full_trial_prompt_replay_rounds=replay_rounds,
        full_trial_repeated_prompt_tokens=sum(repeated), request_count=len(prompts),
        full_trial_preempted_request_count=len(preempted_ids),
        unique_prompt_tokens=sum(prompts.values()), committed_output_tokens=sum(outputs.values()),
        initial_output_tokens=sum(initial.values()), full=ledger(range(len(joined))), inside=ledger(indices),
        resource_evidence=dict(pool=POOL, total_physical_pages=total_pages,
            peak_used_pages=max(r["physical_pages"] for r in joined),
            begin_reserved_bytes=reserved, peak_reserved_bytes=peak_reserved,
            peak_additional_reserved_bytes=workspace, begin_non_KV_headroom_bytes=headroom,
            memory_scope="conservative_full_trial_including_warmup_and_drain_not_per_stage"),
        checks=dict(contiguous_rounds=True, scheduler_worker_identity=True, request_output_conserved=True,
            one_initial_output_per_request=True, all_unique_prompts_completed=True),
        preemption_free=mode.preemption_free)
    return mode, limits, audit
