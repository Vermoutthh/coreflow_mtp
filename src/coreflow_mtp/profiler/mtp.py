"""Recorded native MTP calibration -> workload-conditioned planning inputs.

This adapter reuses the existing RequestAnalyzer, one-second estimator, and
CapacityTable. It never imports an experiment, fits against a measured request
rate, or upgrades a conditional execution envelope to a stability guarantee.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from coreflow_mtp.allocator.capacity import CapacityTable
from coreflow_mtp.allocator.request_analyzer import RequestAnalyzer
from coreflow_mtp.allocator.throughput_estimator import MTPRangeProfile, ThroughputEstimator
from coreflow_mtp.profiler.native_rounds import build_native_distribution


EXECUTION_FIELDS = {
    "chunked_prefill": ("enable_chunked_prefill", None),
    "prefix_caching": ("enable_prefix_caching", None),
    "enforce_eager": ("enforce_eager", None),
    "async_scheduling": ("async_scheduling", None),
    "language_model_only": ("language_model_only", True),
    "max_model_len": ("max_model_len", None),
    "max_num_seqs": ("max_num_seqs", None),
    "max_num_batched_tokens": ("max_num_batched_tokens", None),
    "gpu_memory_utilization": ("gpu_memory_utilization", None),
    "kv_cache_memory_bytes": ("kv_cache_memory_bytes", None),
    "cache_management": ("enable_cache_management", False),
    "cache_block_size": ("cache_block_size", None),
    "cpu_cache_bytes": ("cpu_cache_bytes", 2147483648),
    "retained_gpu_fraction": ("retained_gpu_fraction", .4),
    "seed": ("seed", 17),
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def _reject_constant(value):
    raise ValueError(f"invalid JSON number: {value}")


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _int(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


class Sources:
    """Read declared inputs only, retaining the exact bytes used in prediction."""
    def __init__(self, base):
        self.base = Path(base).resolve()
        self.hashes = {}

    def read(self, name):
        path = Path(_text(name, "artifact path"))
        if not path.is_absolute():
            path = self.base / path
        path = path.resolve()
        data = path.read_bytes()
        digest = _sha(data)
        if str(path) in self.hashes and self.hashes[str(path)] != digest:
            raise ValueError(f"source changed during export: {path}")
        self.hashes[str(path)] = digest
        return path, data

    def json(self, name):
        _, data = self.read(name)
        return json.loads(data, parse_constant=_reject_constant)

    def verify(self):
        for path, digest in self.hashes.items():
            if _sha(Path(path).read_bytes()) != digest:
                raise ValueError(f"source changed during export: {path}")


def _validate_demand(nodes):
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("a nonempty recorded workflow node list is required")
    for workflow, values in nodes.items():
        _text(workflow, "workflow ID")
        if not isinstance(values, list):
            raise ValueError("workflow nodes must be arrays")
        seen = set()
        for node in values:
            if not isinstance(node, dict):
                raise ValueError("recorded request must be an object")
            key = (_text(node.get("agent_name"), "agent_name"), _text(node.get("node_id"), "node_id"))
            if key in seen:
                raise ValueError("duplicate recorded invocation/repeat")
            seen.add(key)
            for field in ("input_tokens", "cached_tokens", "output_tokens"):
                ids = (node.get("input_token_ids", node.get("prompt_token_ids")) if field == "input_tokens"
                       else node.get("output_token_ids") if field == "output_tokens" else None)
                if ids is not None:
                    if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
                        raise ValueError("invalid actual token IDs")
                    continue
                value = (node.get("num_output_tokens", node.get(field)) if field == "output_tokens"
                         else node.get(field, 0 if field == "cached_tokens" else None))
                values_to_check = value if isinstance(value, list) else [value]
                if not values_to_check or any(type(v) is not int or v < 0 for v in values_to_check):
                    raise ValueError(f"recorded {field} is missing or invalid; do not impute outputs")
            if "initial_output_tokens" in node:
                _int(node["initial_output_tokens"], "initial_output_tokens")
                if node["initial_output_tokens"] > 1:
                    raise ValueError("at most one initial prefill output token")


def _execution(status, k, metadata):
    config = status.get("configuration")
    if not isinstance(config, dict) or status.get("ready") is not True:
        raise ValueError("a ready native engine status with its actual configuration is required")
    if (config.get("speculative_k") != k or type(config.get("speculative_k")) is not int
            or config.get("model") != metadata["model"] or config.get("dtype") != metadata["dtype"]
            or config.get("tensor_parallel_size") != metadata["gpus_per_instance"]):
        raise ValueError("calibration engine model/dtype/TP/K differs from the declared profile")
    backend = status.get("backend", {})
    if backend.get("vllm_version") != metadata["engine_version"]:
        raise ValueError("calibration engine version differs from the declared profile")
    signature = _text(status.get("backend_signature"), "actual backend_signature")
    execution = {key: config.get(source, default) for key, (source, default) in EXECUTION_FIELDS.items()}
    for field in ("chunked_prefill", "prefix_caching", "enforce_eager", "async_scheduling", "language_model_only", "cache_management"):
        if type(execution[field]) is not bool:
            raise ValueError(f"actual {field} must be an explicit boolean")
    if execution["async_scheduling"] or not execution["language_model_only"]:
        raise ValueError("this native capture interface requires synchronous text-only execution")
    for field in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        _int(execution[field], field, 1)
    cross = config.get("cache_cross_k", False)
    if type(cross) is not bool or (cross and (not execution["cache_management"] or k <= 0)):
        raise ValueError("invalid actual cross-K cache configuration")
    family = None
    if cross:
        caps = status.get("capabilities", {})
        family = _text(caps.get("cache_family_id"), "actual cache_family_id")
        if caps.get("cache_cross_k") is not True:
            raise ValueError("native status does not advertise cross-K support")
        workers = backend.get("cache_layout_validation", {}).get("workers", [])
        if len(workers) != 1 or not workers[0].get("logical_layout"):
            raise ValueError("canonical profile needs actual validated worker logical layout")
        _int(execution["cache_block_size"], "common cache block size", 1)
        if {s.get("block_size") for s in workers[0].get("logical_specs", [])} != {execution["cache_block_size"]}:
            raise ValueError("actual canonical worker block sizes differ from the declared common boundary")
    return execution, cross, family, signature


def build_capacity_export(plan: dict, base: Path) -> dict:
    """Build auditable conditional planning estimates from calibration files.

    The shared demand is a recorded node_list, not each K's realized output
    mean. Repeated load-generator requests are not silently promoted to a
    complete workflow population. ``demand_kind`` declares that distinction.
    """
    if plan.get("schema_version") != 1:
        raise ValueError("unsupported native MTP export plan schema")
    metadata = dict(plan["metadata"])
    for key in ("model", "engine_version", "hardware", "dtype", "workload_id", "model_id", "generation_policy_id"):
        _text(metadata.get(key), key)
    if metadata["engine_version"] != "0.18.1" or metadata.get("gpus_per_instance") != 1:
        raise ValueError("native artifact export currently supports vLLM 0.18.1, TP=1 only")
    _int(plan.get("context_step"), "context_step", 1)
    _int(plan.get("max_context_length"), "max_context_length", 1)
    reuse = plan.get("reuse")
    if type(reuse) is not bool:
        raise ValueError("explicit reuse policy is required")
    if reuse:
        raise ValueError("this drained native capture ledger is cold-only; warm-prefix calibration is not yet supported")
    if plan.get("demand_kind") not in {"recorded_workflow", "recorded_calibration_replay"}:
        raise ValueError("declare whether demand is a recorded workflow or calibration replay")
    sources = Sources(base)
    demand_path, data = sources.read(plan["demand_trace"])
    nodes = json.loads(data)
    _validate_demand(nodes)
    analyzer = RequestAnalyzer(str(demand_path))
    analyzer._node_list = nodes  # Exactly the bytes already hashed, no second racing read.
    estimator = ThroughputEstimator(None, analyzer)
    calibrations = plan.get("calibrations")
    if not isinstance(calibrations, list) or not calibrations:
        raise ValueError("at least one recorded calibration is required")
    modes, mode_audits, executions, signatures, families = {}, {}, [], {}, {}
    generation_settings = None
    names = set()
    for spec in calibrations:
        agent = _text(spec.get("agent_id"), "calibration agent_id")
        name = _text(spec.get("name"), "calibration name")
        if name in names:
            raise ValueError("duplicate native calibration name")
        names.add(name)
        k = _int(spec.get("speculative_tokens"), "calibration K")
        lo = _int(spec.get("context_lower"), "context_lower")
        hi = _int(spec.get("context_upper"), "context_upper", 1)
        if not 0 <= lo < hi <= plan["max_context_length"] or lo % plan["context_step"] or hi % plan["context_step"]:
            raise ValueError("calibration interval is outside the declared context grid")
        workload = sources.json(spec["workload"])
        if (workload.get("role") != "calibration" or workload.get("agent") != agent
                or workload.get("K") != k or workload.get("initial_input_bin") != [lo, hi]):
            raise ValueError("only a matching calibration-role workload is eligible; never read validation outcomes")
        trial = sources.json(spec["trial"])
        if trial.get("error") or trial.get("fatal_service_error") or trial.get("mode") != "closed":
            raise ValueError("calibration trial failed or is not a closed-loop calibration")
        settings = trial.get("settings", {})
        actual_generation = dict(max_tokens=_int(settings.get("max_tokens"), "actual max_tokens", 1),
                                 seed=_int(settings.get("seed"), "actual generation seed"))
        if generation_settings is None:
            generation_settings = actual_generation
        elif generation_settings != actual_generation:
            raise ValueError("calibration generation settings differ; export separate tables")
        status = sources.json(spec["engine_status"])
        execution, cross, family, signature = _execution(status, k, metadata)
        if actual_generation["seed"] != execution["seed"]:
            raise ValueError("calibration generation seed differs from the native engine configuration")
        executions.append((k, execution, cross))
        signatures.setdefault(str(k), set()).add(signature)
        if cross:
            previous = families.setdefault(agent, dict(cache_family_id=family,
                cache_block_size=execution["cache_block_size"], supported_k=[]))
            if previous["cache_family_id"] != family or previous["cache_block_size"] != execution["cache_block_size"]:
                raise ValueError("one agent cannot mix different persistent-state families")
            if k not in previous["supported_k"]:
                previous["supported_k"].append(k)
        capture = sources.json(spec["capture"])
        for row in capture.get("scheduler_rows", []):
            for request in row.get("requests", []):
                if not lo <= request["prompt_tokens"] < hi:
                    raise ValueError("actual native prompt lies outside the declared calibration interval")
        provenance = json.dumps({"native_calibration": name, "artifacts": {
            key: str(spec[key]) for key in ("capture", "trial", "workload", "engine_status")}}, sort_keys=True)
        mode, limits, audit = build_native_distribution(capture, k=k,
            measurement_start=trial["measurement_start"], measurement_end=trial["measurement_end"],
            max_num_batched_tokens=execution["max_num_batched_tokens"],
            max_num_seqs=execution["max_num_seqs"], name=name, provenance=provenance)
        outputs = {}
        for row in capture["scheduler_rows"]:
            for request in row["requests"]:
                outputs[request["request_id"]] = request["output_before"] + request["committed_tokens"]
        if max(outputs.values()) > actual_generation["max_tokens"]:
            raise ValueError("native committed output exceeds actual generation budget")
        scope = (agent, lo, hi, k)
        modes.setdefault(scope, []).append(MTPRangeProfile(agent, lo, hi, reuse,
            metadata["model_id"], metadata["generation_policy_id"], mode, limits))
        mode_audits[name] = dict(audit=audit, moments=mode.moments, limits=asdict(limits),
                                backend_signature=signature)
    execution = executions[0][1]
    if any(value != execution for _, value, _ in executions):
        raise ValueError("native calibration execution configurations differ; export separate tables")
    for requests in nodes.values():
        for request in requests:
            prefill, output, cached = RequestAnalyzer._token_counts(request)
            if output > generation_settings["max_tokens"]:
                raise ValueError("recorded demand output exceeds the calibration generation budget")
            if prefill + cached + output > execution["max_model_len"]:
                raise ValueError("recorded demand exceeds the calibration model context limit")
    cross_enabled = any(cross for _, _, cross in executions)
    if cross_enabled and any(k > 0 and not cross for k, _, cross in executions):
        raise ValueError("cannot combine canonical and legacy positive-K calibration in one table")
    for family in families.values():
        family["supported_k"].sort()
    execution = dict(execution, cache_cross_k=cross_enabled,
        backend_signature=_sha(_canonical({k: sorted(v) for k, v in signatures.items()})),
        backend_signatures_by_k={k: sorted(v) for k, v in signatures.items()})
    records, diagnostics = [], []
    for (agent, lo, hi, k), profiles in sorted(modes.items()):
        # Preempted/replayed native distributions cannot describe a no-recompute
        # capacity. Keep their audit, but never turn their result into a row.
        supported = [p for p in profiles if p.mode.preemption_free]
        result = estimator.estimate_mtp_capacity_in_range(lo, hi, agent, k, supported,
            model_id=metadata["model_id"], generation_policy_id=metadata["generation_policy_id"], reuse=reuse)
        rejected = [p.mode.name for p in profiles if not p.mode.preemption_free]
        result["rejected_preempted_or_replayed_modes"] = rejected
        if result["status"] == "candidate" and result["capacity_requests_per_second"] > 0:
            count = result["workload_statistics"]["requests_per_invocation"]
            normalized = result["capacity_requests_per_second"] / count
            if not math.isfinite(normalized) or normalized <= 0:
                raise ValueError("invalid invocation-normalized capacity")
            records.append(dict(agent_id=agent, context_lower=lo, context_upper=hi,
                speculative_tokens=k, normalized_invocations_per_second=normalized))
            result["normalized_invocations_per_second"] = normalized
        diagnostics.append(result)
    metadata.update(execution_config=execution, cache_compatibility_families=families,
        capacity_source="conditional_native_profile_estimate", capacity_validity="conditional_execution_envelope",
        independent_validation_status="not_run_by_exporter", suitable_for_allocator=False,
        demand_kind=plan["demand_kind"], reuse=reuse, measured_generation_settings=generation_settings,
        provenance={"source_sha256": dict(sources.hashes), "export_plan_sha256": _sha(_canonical(plan)),
                    "cost_basis": "native_EngineCore_cycles_not_measured_request_rate"})
    table = dict(schema_version=1, metadata=metadata, records=records,
        context_step=plan["context_step"], max_context_length=plan["max_context_length"])
    CapacityTable.from_dict(table)  # Reuse formal schema/family/grid validation.
    source_code = [Path(__file__), Path(__file__).with_name("native_rounds.py"),
                   Path(__file__).parents[1] / "allocator/throughput_estimator.py",
                   Path(__file__).parents[1] / "allocator/request_analyzer.py"]
    sources.verify()
    return dict(capacity_table=table, agent_invocations=analyzer.avg_num_invocations(),
        diagnostics=diagnostics, native_calibration_audits=mode_audits,
        source_code_sha256={str(p): _sha(p.read_bytes()) for p in source_code},
        note="conditional planning estimates require explicit opt-in; no stable capacity or new GPU accuracy claim")


def export_capacity_plan(plan_path: Path, output: Path) -> dict:
    """Write a new frozen directory; never overwrite previous measurements."""
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"export output already exists: {output}")
    data = plan_path.read_bytes()
    plan = json.loads(data)
    result = build_capacity_export(plan, plan_path.parent)
    if plan_path.read_bytes() != data:
        raise ValueError("export plan changed during prediction")
    result["export_plan_file_sha256"] = _sha(data)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("capacity_table.json", result["capacity_table"]),
                        ("agent_invocations.json", result["agent_invocations"]),
                        ("diagnostics.json", {k: v for k, v in result.items() if k not in {"capacity_table", "agent_invocations"}})):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result
