"""Candidate guard around the unchanged original context-partition solver.

Retaining fixed-K candidates guarantees a lower bound, NOT integer optimality.
It changes neither the original DP nor the budget/capacity prediction.
"""
from copy import deepcopy
import math

from .instance_orchestrator import InstanceOrchestrator


def _retain_candidate_assignments(candidates, total_num_gpus, gpu_step):
    """Choose whole evaluated plans, never mix their K/capacity evidence.

    The original solver floors non-instance-aligned budgets. Such entries are
    not deployable plans and must not be exposed by either adapter.
    """
    assignments = {}
    for gpu in range(total_num_gpus + 1):
        available = []
        if gpu % gpu_step == 0:
            for label, result in candidates.items():
                assignment = (result.get("assignments") or {}).get(gpu)
                if (assignment is not None and assignment.get("instances")
                        and assignment.get("throughput") is not None
                        and math.isfinite(assignment["throughput"])
                        and assignment["throughput"] > 0):
                    available.append((label, assignment))
        if available:
            label, best = max(available, key=lambda item: item[1]["throughput"])
            assignments[gpu] = dict(deepcopy(best), selected_candidate=label)
            if "cache_compatibility" in candidates[label]:
                assignments[gpu]["cache_compatibility"] = deepcopy(
                    candidates[label]["cache_compatibility"])
        else:
            assignments[gpu] = dict(status="no_feasible_partition_or_GPU_budget",
                throughput=None, instances=[], selected_candidate=None)
    return assignments


def _planning_cache_policy(cache_compatibility, supported_k):
    """Validate the compatibility boundary before constructing DP evidence."""
    if cache_compatibility is None:
        return None
    if not isinstance(cache_compatibility, dict):
        raise ValueError("cache_compatibility must be a mapping")
    managed = cache_compatibility.get("cache_management", False)
    cross_k = cache_compatibility.get("cache_cross_k", False)
    block_size = cache_compatibility.get("cache_block_size")
    if type(managed) is not bool or type(cross_k) is not bool:
        raise ValueError("cache_management and cache_cross_k must be booleans")
    if cross_k and not managed:
        raise ValueError("cache_cross_k requires cache_management")
    if block_size is not None and (type(block_size) is not int or block_size < 1):
        raise ValueError("cache_block_size must be a positive integer or null")
    family = cache_compatibility.get("cache_family_id")
    if cross_k:
        declared = cache_compatibility.get("supported_k")
        if (not isinstance(family, str) or not family.strip()
                or block_size is None or not isinstance(declared, list) or not declared
                or any(type(k) is not int or k <= 0 for k in declared)
                or len(set(declared)) != len(declared)):
            raise ValueError("cross-K cache family requires an ID, explicit block size and positive supported_k")
        if set(supported_k) - {0} - set(declared):
            raise ValueError("Observed positive K is not declared in the cache compatibility family")
        declared = sorted(declared)
    else:
        family = None
        declared = sorted(supported_k)
    return dict(cache_management=managed, cache_cross_k=cross_k,
        cache_block_size=block_size, cache_family_id=family, supported_k=declared,
        planning_mode=("positive_k_family" if cross_k else
                       "same_k_only" if managed else "unmanaged"),
        runtime_layout_validation_required=True)


def _candidate_cache_policy(policy, fixed_k=None):
    if policy is None:
        return None
    candidate = deepcopy(policy)
    if policy["cache_management"] and fixed_k == 0:
        candidate.update(cache_cross_k=False, cache_family_id=None,
                         supported_k=[0], planning_mode="same_k_only")
    elif fixed_k is not None and not policy["cache_cross_k"]:
        candidate["supported_k"] = [fixed_k]
    return candidate


def select_normalized_mtp_partitions(total_num_gpus, capacities_by_k, *,
                                    context_step=2000, max_context_length=200_000,
                                    gpu_step=1, max_instance_group=3,
                                    min_instance_group=1, cache_compatibility=None):
    """Formal sparse-table adapter to the unchanged original DP/greedy.

    ``capacities_by_k[K][(lower_idx, upper_idx)]`` contains supported,
    invocation-normalized single-instance capacities only. Unlike the research
    adapter below, sparse measured tables need not assert a complete grid of
    unsupported observations. Missing intervals remain missing transitions;
    they are neither extrapolated nor replaced by zero-capacity evidence.
    Cache compatibility limits each solver pass before the original DP runs.
    """
    if (type(total_num_gpus) is not int or total_num_gpus < 0
            or type(gpu_step) is not int or gpu_step < 1
            or type(context_step) is not int or context_step < 1
            or type(max_context_length) is not int or max_context_length < 1
            or max_context_length % context_step
            or type(min_instance_group) is not int or type(max_instance_group) is not int
            or not 1 <= min_instance_group <= max_instance_group):
        raise ValueError("valid context grid and integer GPU/group budgets required")
    max_idx = max_context_length // context_step
    if any(type(k) is not int or k < 0 for k in capacities_by_k):
        raise ValueError("supported K values must be nonnegative integers")
    tables = {}
    for k, capacities in sorted(capacities_by_k.items()):
        tables[k] = dict(capacities)
        for (lo, hi), capacity in tables[k].items():
            if (type(lo) is not int or type(hi) is not int
                    or not 0 <= lo < hi <= max_idx
                    or not math.isfinite(capacity) or capacity <= 0):
                raise ValueError("supported intervals need positive finite normalized capacities")
        tables[k] = dict(sorted(tables[k].items()))

    policy = _planning_cache_policy(cache_compatibility, tables)
    # Stable K order also resolves equal-capacity configurations reproducibly.
    # Managed caches permit adaptive evidence only inside the declared positive
    # K family. K=0 and same-K-only modes are whole fixed-K solver passes.
    best = {}
    for k, capacities in tables.items():
        if policy is not None and policy["cache_management"] and k == 0:
            continue
        for interval, capacity in capacities.items():
            if interval not in best or capacity > best[interval][1]:
                best[interval] = (k, capacity)
    passes = {}
    if (policy is None or not policy["cache_management"]
            or policy["cache_cross_k"] and best):
        passes["adaptive_original"] = (best, _candidate_cache_policy(policy))
    passes.update({f"fixed_K{k}": ({interval: (k, capacity)
                  for interval, capacity in capacities.items()},
                  _candidate_cache_policy(policy, k))
                   for k, capacities in tables.items()})
    solver = InstanceOrchestrator(context_step=context_step,
        max_context_length=max_context_length, dp_gpu_step=gpu_step)
    candidates = {}
    for label, (evidence, candidate_policy) in passes.items():
        curve = solver.solve(total_num_gpus,
            {interval: item[1] for interval, item in evidence.items()},
            max_instance_group, min_instance_group)
        assignments = {}
        for gpu, assignment in curve.items():
            groups = [dict(num_gpus=count, context_lower=lower, context_upper=upper,
                K=evidence[lower // context_step, upper // context_step][0],
                normalized_single_instance_throughput=capacity)
                for count, lower, upper, capacity in assignment.instances]
            supported = bool(groups) and gpu % gpu_step == 0
            assignments[gpu] = dict(
                status="candidate" if supported else "no_feasible_partition_or_GPU_budget",
                throughput=assignment.throughput if supported else None,
                instances=groups if supported else [])
        candidates[label] = dict(assignments=assignments)
        if candidate_policy is not None:
            candidates[label]["cache_compatibility"] = candidate_policy
    return dict(assignments=_retain_candidate_assignments(candidates, total_num_gpus, gpu_step),
                candidates=candidates, integer_optimality_claimed=False)


def select_mtp_partitions(total_num_gpus, interval_capacities, context_edges,
                          *, k_values=(0,3,6), max_instance_group=3,
                          min_instance_group=1, orchestrator=None):
    orchestrator=orchestrator or InstanceOrchestrator()
    entries=list(interval_capacities)
    k_values,context_edges=tuple(k_values),tuple(context_edges)
    common=dict(max_instance_group=max_instance_group,min_instance_group=min_instance_group,
                k_values=k_values)
    candidates={"adaptive_original":orchestrator.solve_mtp(
        total_num_gpus,entries,context_edges,**common)}
    if candidates["adaptive_original"]["status"]=="missing_capacity_profiles":
        return dict(status="missing_capacity_profiles",assignments=None,candidates=candidates,
            suitable_for_allocator=False,integer_optimality_claimed=False)
    for k in k_values:
        candidates[f"fixed_K{k}"]=orchestrator.solve_mtp(
            total_num_gpus,entries,context_edges,fixed_k=k,**common)
    assignments = _retain_candidate_assignments(
        candidates, total_num_gpus, orchestrator._dp_gpu_step)
    return dict(status="candidate" if any(a["instances"] for a in assignments.values())
                else "no_feasible_partition_or_GPU_budget",
        assignments=assignments,candidates=candidates,suitable_for_allocator=False,
        units="normalized_agent_invocations_per_second_NOT_workflow_throughput",
        algorithm="unchanged_original_DP_and_greedy_retain_all_fixed_K_candidates",
        integer_optimality_claimed=False)
