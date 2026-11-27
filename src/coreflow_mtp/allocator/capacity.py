"""Measured MTP capacity table -> original context DP and workflow greedy plan.

No capacity values are fabricated. Each row must already be normalized to
agent invocation/s using the workload demand proportions. Raw output token/s
must not be passed as capacity. The table is for fixed GPU/model/configuration;
replica capacities are assumed independent, as in the original CoreFlow DP.
"""

from dataclasses import dataclass
import json
import math

from coreflow_mtp.allocator.instance_orchestrator import InstanceAssignment
from coreflow_mtp.allocator.mtp_partition import select_normalized_mtp_partitions
from coreflow_mtp.allocator.workflow_allocator import WorkflowAllocator


@dataclass(frozen=True)
class CapacityRecord:
    agent_id: str
    context_lower: int
    context_upper: int
    speculative_tokens: int
    normalized_invocations_per_second: float


class CapacityTable:
    def __init__(self, metadata, records, context_step=2000, max_context_length=200_000):
        required = {"model", "engine_version", "hardware", "dtype", "gpus_per_instance",
                    "workload_id", "provenance", "execution_config"}
        if not required <= set(metadata):
            raise ValueError(f"Missing capacity metadata: {sorted(required - set(metadata))}")
        if any(not str(metadata[key]).strip() for key in required):
            raise ValueError("Capacity metadata cannot be empty")
        if type(metadata["gpus_per_instance"]) is not int or metadata["gpus_per_instance"] < 1:
            raise ValueError("gpus_per_instance must be a positive integer")
        execution = metadata["execution_config"]
        if not isinstance(execution, dict):
            raise ValueError("execution_config must describe the measured engine configuration")
        if any(not isinstance(execution.get(key), bool)
               for key in ("chunked_prefill", "prefix_caching")):
            raise ValueError("execution_config requires boolean chunked_prefill and prefix_caching")
        if not isinstance(execution.get("backend_signature"), str) or not execution["backend_signature"].strip():
            raise ValueError("execution_config requires a nonempty backend_signature")
        managed = execution.get("cache_management", False)
        cross_k = execution.get("cache_cross_k", False)
        block_size = execution.get("cache_block_size")
        if type(managed) is not bool or type(cross_k) is not bool:
            raise ValueError("cache_management and cache_cross_k must be booleans")
        if cross_k and not managed:
            raise ValueError("cache_cross_k requires cache_management")
        if block_size is not None and (type(block_size) is not int or block_size < 1):
            raise ValueError("cache_block_size must be a positive integer or null")
        self.cache_policy_declared = any(key in execution for key in
            ("cache_management", "cache_cross_k", "cache_block_size"))
        self.cache_management = managed
        self.cache_cross_k = cross_k
        self.cache_block_size = block_size
        self.cache_families = {}
        if managed and cross_k:
            families = metadata.get("cache_compatibility_families")
            if block_size is None or not isinstance(families, dict):
                raise ValueError("Managed cross-K planning requires explicit cache_block_size and cache_compatibility_families")
            for agent, family in families.items():
                if (not isinstance(agent, str) or not agent.strip()
                        or not isinstance(family, dict)
                        or not isinstance(family.get("cache_family_id"), str)
                        or not family["cache_family_id"].strip()):
                    raise ValueError("Each cache compatibility family requires an agent and nonempty cache_family_id")
                supported = family.get("supported_k")
                if (not isinstance(supported, list) or not supported
                        or any(type(k) is not int or k <= 0 for k in supported)
                        or len(set(supported)) != len(supported)):
                    raise ValueError("Cache compatibility family supported_k must be distinct positive integers")
                if (type(family.get("cache_block_size")) is not int
                        or family["cache_block_size"] != block_size):
                    raise ValueError("Cache compatibility family cache_block_size must match execution_config")
                self.cache_families[agent] = dict(cache_family_id=family["cache_family_id"],
                    supported_k=sorted(supported), cache_block_size=block_size)
        if (type(context_step) is not int or type(max_context_length) is not int
                or context_step < 1 or max_context_length < 1
                or max_context_length % context_step):
            raise ValueError("Invalid context grid")
        self.metadata = dict(metadata)
        self.context_step = int(context_step)
        self.max_context_length = int(max_context_length)
        self.records = []
        keys = set()
        for value in records:
            record = value if isinstance(value, CapacityRecord) else CapacityRecord(**value)
            if not isinstance(record.agent_id, str) or not record.agent_id.strip():
                raise ValueError("Capacity agent_id must be nonempty")
            if any(not isinstance(item, int) or isinstance(item, bool)
                   for item in (record.context_lower, record.context_upper, record.speculative_tokens)):
                raise ValueError("Capacity context bounds and K must be integers")
            if not (0 <= record.context_lower < record.context_upper <= max_context_length):
                raise ValueError("Invalid profiled context range")
            if record.context_lower % context_step or record.context_upper % context_step:
                raise ValueError("Capacity range is not aligned to the context grid")
            if (record.speculative_tokens < 0 or
                    not math.isfinite(record.normalized_invocations_per_second) or
                    record.normalized_invocations_per_second <= 0):
                raise ValueError("K and capacity must be valid positive finite observations")
            if managed and cross_k and record.speculative_tokens > 0:
                family = self.cache_families.get(record.agent_id)
                if family is None:
                    raise ValueError(f"Missing cache compatibility family for agent {record.agent_id}")
                if record.speculative_tokens not in family["supported_k"]:
                    raise ValueError(f"Observed positive K={record.speculative_tokens} for agent {record.agent_id} is not declared in its cache compatibility family")
            key = (record.agent_id, record.context_lower, record.context_upper, record.speculative_tokens)
            if key in keys:
                raise ValueError("Duplicate capacity row")
            keys.add(key)
            self.records.append(record)

    def cache_policy_for_agent(self, agent_id):
        """Preserve legacy output unless the table declares cache policy fields."""
        if not self.cache_policy_declared:
            return None
        observed = sorted({row.speculative_tokens for row in self.records
                           if row.agent_id == agent_id})
        cross_k = self.cache_cross_k and any(k > 0 for k in observed)
        family = self.cache_families.get(agent_id)
        if cross_k and family is None:
            raise ValueError(f"Missing cache compatibility family for agent {agent_id}")
        # An AR-only agent has no positive layout family even when another
        # agent makes the measured table a managed cross-K workload.
        supported = family["supported_k"] if cross_k else observed
        return dict(cache_management=self.cache_management, cache_cross_k=cross_k,
            cache_block_size=self.cache_block_size,
            cache_family_id=family["cache_family_id"] if cross_k else None,
            supported_k=list(supported))

    @classmethod
    def from_dict(cls, data):
        return cls(data["metadata"], data["records"], data.get("context_step", 2000),
                   data.get("max_context_length", 200_000))

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def best_for_agent(self, agent_id, allowed_k=None):
        best = {}
        for record in self.records:
            if record.agent_id != agent_id or (allowed_k is not None and record.speculative_tokens not in allowed_k):
                continue
            key = (record.context_lower // self.context_step, record.context_upper // self.context_step)
            old = best.get(key)
            if old is None or (record.normalized_invocations_per_second, -record.speculative_tokens) > (old.normalized_invocations_per_second, -old.speculative_tokens):
                best[key] = record
        return best


class ProfiledAgentAllocator:
    def __init__(self, table: CapacityTable, allowed_k=None):
        self.table = table
        self.allowed_k = None if allowed_k is None else tuple(allowed_k)
        if self.allowed_k is not None and (not self.allowed_k or any(
                type(k) is not int or k < 0 for k in self.allowed_k)):
            raise ValueError("allowed K values must be nonnegative integers")
        self.selected_records = {}
        self.candidate_results = {}
        self.selected_candidates = {}
        self.selected_cache_compatibility = {}

    def allocate(self, total_num_gpus, agent_name, max_instance_group=3,
                 min_instance_group=1, **legacy_unused):
        by_k, records = {}, {}
        for row in self.table.records:
            if row.agent_id != agent_name or (self.allowed_k is not None
                    and row.speculative_tokens not in self.allowed_k):
                continue
            key = (row.context_lower // self.table.context_step,
                   row.context_upper // self.table.context_step)
            by_k.setdefault(row.speculative_tokens, {})[key] = row.normalized_invocations_per_second
            records[key + (row.speculative_tokens,)] = row
        guarded = select_normalized_mtp_partitions(total_num_gpus, by_k,
            context_step=self.table.context_step, max_context_length=self.table.max_context_length,
            gpu_step=int(self.table.metadata["gpus_per_instance"]),
            max_instance_group=max_instance_group, min_instance_group=min_instance_group,
            cache_compatibility=self.table.cache_policy_for_agent(agent_name))
        self.candidate_results[agent_name] = guarded["candidates"]
        self.selected_records[agent_name] = {}
        self.selected_candidates[agent_name] = {}
        self.selected_cache_compatibility[agent_name] = {}
        curve = {}
        for budget, plan in guarded["assignments"].items():
            selected = {}
            instances = []
            for group in plan["instances"]:
                key = (group["context_lower"] // self.table.context_step,
                       group["context_upper"] // self.table.context_step)
                selected[key] = records[key + (group["K"],)]
                instances.append((group["num_gpus"], group["context_lower"],
                    group["context_upper"], group["normalized_single_instance_throughput"]))
            self.selected_records[agent_name][budget] = selected
            self.selected_candidates[agent_name][budget] = plan["selected_candidate"]
            self.selected_cache_compatibility[agent_name][budget] = plan.get("cache_compatibility")
            curve[budget] = InstanceAssignment(plan["throughput"] or 0.0, instances)
        return curve

    def selected_k(self, agent_id, context_lower, context_upper, budget=None):
        key = context_lower // self.table.context_step, context_upper // self.table.context_step
        curves = self.selected_records.get(agent_id, {})
        if budget is not None:
            records = curves.get(budget, {})
        elif curves:
            matches = [records[key] for records in curves.values() if key in records]
            if len({row.speculative_tokens for row in matches}) > 1:
                raise ValueError("Selected K depends on the GPU budget; specify budget")
            records = {key: matches[0]} if matches else {}
        else:
            records = self.table.best_for_agent(agent_id, self.allowed_k)
        if key not in records:
            raise ValueError("No profiled K for this context range")
        return records[key].speculative_tokens


def allocate_from_capacity_table(table: CapacityTable, total_num_gpus: int,
                                 agent_invocations: dict[str, float],
                                 max_instance_group=3, min_instance_group=1,
                                 allowed_k=None, *, allow_conditional_profile=False):
    """Return an allocation JSON suitable for the controller/instance launcher.

This preserves original CoreFlow DP/greedy heuristics, not an exact global
integer optimizer. Profiles outside the observed grid are never extrapolated.
    """
    if (table.metadata.get("capacity_validity") == "conditional_execution_envelope"
            and allow_conditional_profile is not True):
        raise ValueError("conditional native profiles require explicit allow_conditional_profile; not a validated stable capacity")
    if not agent_invocations or any(not math.isfinite(float(v)) or v <= 0 for v in agent_invocations.values()):
        raise ValueError("Positive finite invocation counts are required")
    if not 1 <= min_instance_group <= max_instance_group:
        raise ValueError("Invalid context partition count constraints")
    profiled = ProfiledAgentAllocator(table, allowed_k)

    class Invocations:
        def avg_num_invocations(self, agents):
            return {agent: agent_invocations[agent] for agent in agents}

    allocator = WorkflowAllocator(profiled, Invocations())
    gpus_per_instance = int(table.metadata["gpus_per_instance"])
    result = allocator.allocate(
        agents=sorted(agent_invocations), total_num_gpus=total_num_gpus,
        num_layers=0, instance_cached_tokens=0, dp_gpu_step=gpus_per_instance,
        max_instance_group=max_instance_group, min_instance_group=min_instance_group)
    if result.min_throughput <= 0:
        raise ValueError("Profile grid cannot cover the requested context domain for every agent")
    allocation = {}
    for agent, budget in result.gpu_allocation.items():
        assignment = result.dp_results[agent][budget]
        allocation[agent] = {"num_gpus": budget,
            "normalized_workflow_throughput": result.agent_throughput[agent],
            "selected_candidate": profiled.selected_candidates[agent][budget],
            "instances": [{"context_lower": lower, "context_upper": upper,
                "num_instances": gpus // gpus_per_instance,
                "gpus_per_instance": gpus_per_instance,
                "speculative_tokens": profiled.selected_k(agent, lower, upper, budget),
                "single_instance_normalized_capacity": throughput}
                for gpus, lower, upper, throughput in assignment.instances]}
        policy = profiled.selected_cache_compatibility[agent][budget]
        if policy is not None:
            allocation[agent]["cache_compatibility"] = policy
            if policy["cache_management"]:
                for instance in allocation[agent]["instances"]:
                    instance.update(cache_cross_k=policy["cache_cross_k"],
                        cache_block_size=policy["cache_block_size"])
                    if policy["cache_family_id"] is not None:
                        instance["cache_family_id"] = policy["cache_family_id"]
    return {"schema_version": 1, "capacity_source": table.metadata.get("capacity_source", "measured_table"),
            "conditional_profile_opt_in": allow_conditional_profile is True,
            "profile_metadata": table.metadata,
            "config": {"gpus_per_instance": gpus_per_instance, "model": table.metadata["model"]},
            "predicted_workflow_throughput": result.min_throughput,
            "agent_invocations": agent_invocations, "allocation": allocation}
