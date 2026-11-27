"""Workflow-level allocator: greedily assigns instances across agents."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

from coreflow_mtp.allocator.instance_orchestrator import InstanceAssignment
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from coreflow_mtp.allocator.agent_allocator import AgentAllocator
    from coreflow_mtp.allocator.request_analyzer import RequestAnalyzer


@dataclass
class WorkflowAllocation:
    """Complete allocation result for a multi-agent workflow."""

    # Per-agent GPU allocation
    gpu_allocation: Dict[str, int] = field(default_factory=dict)

    # Per-agent normalized throughput (requests/sec adjusted for invocations)
    agent_throughput: Dict[str, float] = field(default_factory=dict)

    # Per-agent allocation results (GPU -> InstanceAssignment)
    dp_results: Dict[str, Dict[int, InstanceAssignment]] = field(default_factory=dict)

    # Min throughput across agents (the bottleneck)
    min_throughput: float = 0.0

    # Agent invocations per workflow trace
    agent_invocations: Dict[str, float] = field(default_factory=dict)

    # Number of iterations taken to converge
    iterations: int = 0


class WorkflowAllocator:
    """Top-level allocator for multi-agent workflow GPU distribution.

    Starts with the minimum supported instance count per agent. It then scans agents from
    lowest normalized throughput and gives one additional instance to the first
    supported next-budget plan, until the budget or supported increments end.
    """

    def __init__(
        self,
        agent_allocator: AgentAllocator,
        request_analyzer: RequestAnalyzer,
        max_iterations: int = 100,
    ) -> None:
        self._agent_allocator = agent_allocator
        self._analyzer = request_analyzer
        self._max_iterations = max_iterations

    def allocate(
        self,
        agents: List[str],
        total_num_gpus: int,
        num_layers: int,
        instance_cached_tokens: int,
        dp_gpu_step: int = 1,
        max_instance_group: int = 3,
        min_instance_group: int = 1,
        interference: bool = False,
        reuse: bool = False,
        initial_gpus_per_agent: Optional[List[int]] = None,
        verbose: bool = False,
    ) -> WorkflowAllocation:
        """Run the greedy per-instance workflow allocation algorithm.

        Args:
            agents: Ordered list of agent names.
            total_num_gpus: Total GPU budget.
            num_layers: Transformer layers per model.
            instance_cached_tokens: KV cache capacity per instance.
            dp_gpu_step: GPU granularity for allocation (gpus_per_instance).
                All GPU adjustments are made in multiples of this value.
            max_instance_group: Max instance groups per agent.
            min_instance_group: Min instance groups per agent.
            interference: Account for interference.
            reuse: Enable KV cache reuse.
            initial_gpus_per_agent: Legacy argument; ignored by the current
                greedy strategy.
            verbose: Print per-iteration progress.

        Returns:
            WorkflowAllocation with final GPU distribution and throughputs.
        """
        G = dp_gpu_step  # shorthand for readability
        if not agents:
            return WorkflowAllocation()
        if type(G) is not int or G <= 0:
            raise ValueError("dp_gpu_step must be a positive integer")
        if type(total_num_gpus) is not int or total_num_gpus < 0:
            raise ValueError("total_num_gpus must be a nonnegative integer")
        if total_num_gpus % G != 0:
            raise ValueError(
                "total_num_gpus must be divisible by dp_gpu_step/gpus_per_instance"
            )
        if (type(min_instance_group) is not int or type(max_instance_group) is not int
                or not 1 <= min_instance_group <= max_instance_group):
            raise ValueError("valid integer context partition counts required")
        initial_budget = G * min_instance_group
        if total_num_gpus < len(agents) * initial_budget:
            raise ValueError(
                "total_num_gpus is too small for the minimum instance groups per agent"
            )

        # Compute agent invocation counts
        agent_invocations = self._analyzer.avg_num_invocations(agents)
        if any(not math.isfinite(float(agent_invocations.get(agent, 0)))
               or float(agent_invocations.get(agent, 0)) <= 0 for agent in agents):
            raise ValueError("Every allocated agent needs positive finite invocation demand")

        # Build the per-agent throughput/allocation curve once.
        dp_results: Dict[str, Dict[int, InstanceAssignment]] = {}
        for agent in agents:
            dp_results[agent] = self._agent_allocator.allocate(
                num_layers=num_layers,
                total_num_gpus=total_num_gpus,
                instance_cached_tokens=instance_cached_tokens,
                agent_name=agent,
                max_instance_group=max_instance_group,
                min_instance_group=min_instance_group,
                interference=interference,
                reuse=reuse,
            )

        # The default starts with one full-range instance as in the paper.
        # An explicit multi-group minimum instead requires at least one
        # instance per requested group; never start from a zero-capacity plan.
        for agent in agents:
            if not self._supported_assignment(dp_results[agent].get(initial_budget), initial_budget):
                raise ValueError(f"No supported initial {initial_budget}-GPU plan for agent {agent}")

        # Start with the permitted minimum, then scan bottlenecks in order.
        # Missing next-budget plans are not extrapolated and can leave GPUs idle.
        gpus = [initial_budget] * len(agents)
        allocated_gpus = len(agents) * initial_budget
        iterations = 0

        while allocated_gpus < total_num_gpus:
            throughputs = self._normalized_throughputs(
                agents=agents,
                gpus=gpus,
                dp_results=dp_results,
                agent_invocations=agent_invocations,
            )
            if verbose:
                print(
                    f"Iter {iterations}: gpus={gpus}, "
                    f"throughputs={[f'{t:.2f}' for t in throughputs]}"
                )

            if allocated_gpus + G > total_num_gpus:
                break
            bottleneck_idx = next((idx for idx in sorted(
                range(len(agents)), key=lambda idx: (throughputs[idx], agents[idx]))
                if self._supported_assignment(dp_results[agents[idx]].get(gpus[idx] + G),
                                              gpus[idx] + G)), None)
            if bottleneck_idx is None:
                break
            gpus[bottleneck_idx] += G
            allocated_gpus += G
            iterations += 1

        # Build final result
        final_throughputs = dict(zip(
            agents,
            self._normalized_throughputs(
                agents=agents,
                gpus=gpus,
                dp_results=dp_results,
                agent_invocations=agent_invocations,
            ),
        ))

        return WorkflowAllocation(
            gpu_allocation=dict(zip(agents, gpus)),
            agent_throughput=final_throughputs,
            dp_results=dp_results,
            min_throughput=min(final_throughputs.values()),
            agent_invocations=agent_invocations,
            iterations=iterations,
        )

    @staticmethod
    def _supported_assignment(assignment: Optional[InstanceAssignment], budget: int) -> bool:
        return (assignment is not None and bool(assignment.instances)
                and math.isfinite(assignment.throughput) and assignment.throughput > 0
                and sum(group[0] for group in assignment.instances) == budget)

    @staticmethod
    def _normalized_throughputs(
        agents: List[str],
        gpus: List[int],
        dp_results: Dict[str, Dict[int, InstanceAssignment]],
        agent_invocations: Dict[str, float],
    ) -> List[float]:
        throughputs: List[float] = []
        for i, agent in enumerate(agents):
            invocations = float(agent_invocations.get(agent, 0.0))
            if invocations <= 0:
                throughputs.append(0.0)
                continue
            throughputs.append(dp_results[agent][gpus[i]].throughput /
                               invocations)
        return throughputs
