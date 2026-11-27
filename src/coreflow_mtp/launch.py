"""Allocation-driven process launcher, without legacy import-path injection.

The allocation declares a fixed K per instance group. GPU IDs refer to physical
devices, not an inherited logical device remapping. No engine starts on dry-run.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def request_json(url, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def clean_engine_env(devices):
    env = os.environ.copy()
    # New vLLM must not inherit the old repository or a V0 selection override.
    for key in ("PYTHONPATH", "PYTHONHOME", "VLLM_USE_V1", "VLLM_USE_V2_MODEL_RUNNER"):
        env.pop(key, None)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def parse_devices(value):
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values or any(not item.isdecimal() for item in values) or len(set(values)) != len(values):
        raise ValueError("devices must be distinct physical numeric GPU IDs, e.g. 0,2")
    return values


def plan_instances(data, devices, *, model=None, base_port=18100, max_model_len=8192):
    allocation = data.get("allocation")
    if not isinstance(allocation, dict) or not allocation:
        raise ValueError("allocation must be a nonempty agent -> instances mapping")
    defaults = data.get("config", {})
    pool = list(devices)
    plans = []
    for agent_id, agent in allocation.items():
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValueError("agent IDs must be nonempty strings")
        for group_index, group in enumerate(agent.get("instances", [])):
            tp = int(group.get("gpus_per_instance", defaults.get("gpus_per_instance", 1)))
            count = int(group.get("num_instances", 1))
            k = group.get("speculative_tokens", group.get("speculative_k", defaults.get("speculative_tokens")))
            if k is None:
                raise ValueError("explicit speculative_tokens is required; old allocations are not assumed MTP-ready")
            if isinstance(k, bool) or int(k) != k or int(k) < 0:
                raise ValueError("speculative_tokens must be a nonnegative integer")
            lower, upper = int(group["context_lower"]), int(group["context_upper"])
            limit = int(group.get("max_model_len", max_model_len))
            group_model = group.get("model", model or defaults.get("model"))
            if not group_model:
                raise ValueError("supply model in allocation or --model")
            if tp < 1 or count < 1 or not 0 <= lower < upper <= limit:
                raise ValueError("invalid GPU count, replica count or context range/model limit")
            if "gpus" in group and int(group["gpus"]) != tp * count:
                raise ValueError("group gpus does not equal num_instances * gpus_per_instance")
            for replica in range(count):
                if len(pool) < tp:
                    raise ValueError("not enough devices for the entire allocation; no engine was started")
                port = base_port + len(plans)
                if not 1 <= port <= 65535:
                    raise ValueError("port out of range")
                plan = {
                    "instance_id": f"agent{len(plans)}-g{group_index}-r{replica}",
                    "agent_id": agent_id, "gpu_devices": pool[:tp], "port": port,
                    "context_lower": lower, "context_upper": upper,
                    "tensor_parallel_size": tp, "speculative_tokens": int(k),
                    "model": str(group_model), "max_model_len": limit,
                }
                if "cache_compatibility" in agent:
                    plan["cache_compatibility"] = agent["cache_compatibility"]
                for key in ("cache_cross_k", "cache_block_size", "cache_family_id"):
                    if key in group:
                        plan[key] = group[key]
                plans.append(plan)
                pool = pool[tp:]
    if not plans:
        raise ValueError("allocation contains no instance groups")
    return plans


def _cache_launch_settings(plan, args):
    """Resolve explicit instance settings without granting new launch authority."""
    cross_k = plan.get("cache_cross_k", getattr(args, "cache_cross_k", False))
    block_size = plan.get("cache_block_size", getattr(args, "cache_block_size", None))
    if type(cross_k) is not bool:
        raise ValueError("instance cache_cross_k must be a boolean")
    if block_size is not None and (type(block_size) is not int or block_size < 1):
        raise ValueError("instance cache_block_size must be a positive integer or null")
    if ("cache_block_size" in plan
            and block_size != getattr(args, "cache_block_size", None)):
        raise ValueError("instance cache_block_size differs from the global common block size")
    if cross_k:
        if not getattr(args, "cache_cross_k", False):
            raise ValueError("instance cross-K cache requires explicit --cache-cross-k opt-in")
        if not getattr(args, "enable_cache_management", False) or not args.enable_prefix_caching:
            raise ValueError("cross-K cache requires cache management and native prefix caching")
        if plan["speculative_tokens"] <= 0 or block_size is None:
            raise ValueError("cross-K cache requires positive K and an explicit common block size")
    return cross_k, block_size


def build_command(plan, args):
    cross_k, block_size = _cache_launch_settings(plan, args)
    cmd = [args.python, "-I", "-B", str(ROOT / "scripts/serve_instance.py"),
           "--host", "127.0.0.1", "--port", str(plan["port"]),
           "--model", plan["model"], "--instance-id", plan["instance_id"],
           "--agent-id", plan["agent_id"],
           "--context-lower", str(plan["context_lower"]),
           "--context-upper", str(plan["context_upper"]),
           "--speculative-k", str(plan["speculative_tokens"]),
           "--tensor-parallel-size", str(plan["tensor_parallel_size"]),
           "--dtype", getattr(args, "dtype", "bfloat16"),
           "--seed", str(getattr(args, "seed", 17)),
           "--max-model-len", str(plan["max_model_len"]),
           "--max-num-seqs", str(args.max_num_seqs),
           "--max-num-batched-tokens", str(args.max_num_batched_tokens),
           "--gpu-memory-utilization", str(args.gpu_memory_utilization)]
    if args.kv_cache_memory_bytes is not None:
        cmd += ["--kv-cache-memory-bytes", str(args.kv_cache_memory_bytes)]
    if block_size is not None:
        cmd += ["--cache-block-size", str(block_size)]
    if cross_k:
        cmd += ["--cache-cross-k"]
    if args.enforce_eager:
        cmd += ["--enforce-eager"]
    else:
        cmd += ["--no-enforce-eager"]
    if args.enable_prefix_caching:
        cmd += ["--enable-prefix-caching"]
    if getattr(args, "enable_cache_management", False):
        cmd += ["--enable-cache-management", "--cpu-cache-bytes", str(args.cpu_cache_bytes),
                "--cache-storage-root", args.cache_storage_root,
                "--retained-gpu-fraction", str(args.retained_gpu_fraction)]
        if getattr(args, "cache_policy_profile", None):
            cmd += ["--cache-policy-profile", args.cache_policy_profile]
        if getattr(args, "cache_affinity_routing", False):
            cmd += ["--cache-affinity-routing"]
        if getattr(args, "execution_trace_dir", None):
            cmd += ["--execution-trace", str(Path(args.execution_trace_dir).resolve() / (plan["instance_id"] + ".jsonl"))]
    if not args.enable_chunked_prefill:
        cmd += ["--no-enable-chunked-prefill"]
    return cmd


def validate_profile_configuration(data, args):
    """Reject known deployment/profile mismatches; do not invent calibration."""
    metadata = data.get("profile_metadata")
    if metadata is None:
        return  # explicit manual plans are permitted, but have no prediction
    if metadata.get("engine_version") != "0.18.1":
        raise ValueError("capacity table engine version differs from the supported vLLM 0.18.1")
    expected_model = str(metadata["model"])
    if args.model is not None and args.model != expected_model:
        raise ValueError("--model differs from the profiled model")
    if metadata.get("dtype", "bfloat16") != getattr(args, "dtype", "bfloat16"):
        raise ValueError("deployment dtype differs from the profiled dtype")
    execution = metadata.get("execution_config", {})
    actual = {
        "chunked_prefill": args.enable_chunked_prefill,
        "prefix_caching": args.enable_prefix_caching,
        "enforce_eager": args.enforce_eager,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_model_len": getattr(args, "max_model_len", None),
        "kv_cache_memory_bytes": args.kv_cache_memory_bytes,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "seed": getattr(args, "seed", 17),
        "async_scheduling": False,
        "language_model_only": True,
        "cache_management": getattr(args, "enable_cache_management", False),
        "cpu_cache_bytes": getattr(args, "cpu_cache_bytes", 2147483648),
        "retained_gpu_fraction": getattr(args, "retained_gpu_fraction", .4),
        "cache_block_size": getattr(args, "cache_block_size", None),
        "cache_cross_k": getattr(args, "cache_cross_k", False),
    }
    for key, value in actual.items():
        # Historical profiles predate the format-2 allocator ABI. Their absent
        # fields mean the unchanged default, never an arbitrary new layout.
        if key in {"cache_block_size", "cache_cross_k"}:
            recorded = execution.get(key, None if key == "cache_block_size" else False)
            if recorded != value:
                raise ValueError(f"deployment {key}={value} differs from profiled {recorded}")
        elif key in execution and execution[key] != value:
            raise ValueError(f"deployment {key}={value} differs from profiled {execution[key]}")


def validate_cache_plan(data, args, plans=None):
    """Validate selected cache families on CPU before any serving process starts.

    The local fingerprint checks model file metadata, TP and the common block;
    the worker still validates its concrete runtime layout before migration.
    Legacy plans without a declared planning policy retain their CLI defaults.
    """
    validate_profile_configuration(data, args)
    if plans is None:
        devices = parse_devices(args.devices or os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        plans = plan_instances(data, devices, model=args.model,
            base_port=args.base_port, max_model_len=args.max_model_len)
    metadata = data.get("profile_metadata") or {}
    execution = metadata.get("execution_config", {})
    families = metadata.get("cache_compatibility_families")
    by_agent = {}
    for plan in plans:
        if metadata:
            if plan["model"] != str(metadata["model"]):
                raise ValueError("instance model differs from the profiled model")
            if ("gpus_per_instance" in metadata
                    and plan["tensor_parallel_size"] != metadata["gpus_per_instance"]):
                raise ValueError("instance TP differs from profiled gpus_per_instance")
        cross_k, block_size = _cache_launch_settings(plan, args)
        by_agent.setdefault(plan["agent_id"], []).append((plan, cross_k, block_size))
    for agent_id, entries in by_agent.items():
        policy = data["allocation"][agent_id].get("cache_compatibility")
        if policy is None:
            if families is not None:
                raise ValueError(f"agent {agent_id} is missing its declared cache compatibility policy")
            if any(plan.get("cache_family_id") is not None for plan, _, _ in entries):
                raise ValueError("instance cache_family_id requires an agent cache compatibility policy")
            if metadata and any(cross != execution.get("cache_cross_k", False)
                                for _, cross, _ in entries):
                raise ValueError("instance cache_cross_k differs from profiled execution without an agent policy")
        else:
            if not isinstance(policy, dict):
                raise ValueError("agent cache_compatibility must be a mapping")
            managed = policy.get("cache_management")
            cross = policy.get("cache_cross_k")
            block = policy.get("cache_block_size")
            supported = policy.get("supported_k")
            if type(managed) is not bool or type(cross) is not bool:
                raise ValueError("cache policy management and cross-K settings must be booleans")
            if managed != getattr(args, "enable_cache_management", False):
                raise ValueError("agent cache policy differs from deployment cache management")
            if managed and not args.enable_prefix_caching:
                raise ValueError("managed cache policy requires native prefix caching")
            if cross and not managed:
                raise ValueError("cross-K cache policy requires cache management")
            if block is not None and (type(block) is not int or block < 1):
                raise ValueError("cache policy block size must be a positive integer or null")
            if block != getattr(args, "cache_block_size", None):
                raise ValueError("agent cache policy differs from the global common block size")
            if (not isinstance(supported, list) or not supported
                    or any(type(k) is not int or k < 0 for k in supported)
                    or len(set(supported)) != len(supported)):
                raise ValueError("cache policy requires distinct nonnegative supported_k")
            selected = {plan["speculative_tokens"] for plan, _, _ in entries}
            if not selected <= set(supported):
                raise ValueError("selected K is outside the agent cache policy supported_k")
            expected_mode = "positive_k_family" if cross else "same_k_only" if managed else "unmanaged"
            if policy.get("planning_mode") != expected_mode:
                raise ValueError("agent cache planning_mode disagrees with its cache policy")
            family = policy.get("cache_family_id")
            if cross:
                if (not getattr(args, "cache_cross_k", False) or block is None
                        or any(k <= 0 for k in supported)
                        or not isinstance(family, str) or not family.strip()):
                    raise ValueError("positive-K family requires opt-in, common block and family ID")
                if metadata:
                    declared = families.get(agent_id) if isinstance(families, dict) else None
                    declared_k = declared.get("supported_k") if isinstance(declared, dict) else None
                    if (not execution.get("cache_management") or not execution.get("cache_cross_k")
                            or not isinstance(declared, dict)
                            or declared.get("cache_family_id") != family
                            or declared.get("cache_block_size") != block
                            or not isinstance(declared_k, list) or not declared_k
                            or any(type(k) is not int or k <= 0 for k in declared_k)
                            or len(set(declared_k)) != len(declared_k)
                            or not set(supported) <= set(declared_k)):
                        raise ValueError("agent cache family differs from the profile declared family")
            elif family is not None:
                raise ValueError("same-K/unmanaged cache policy cannot declare a positive-K family")
            if managed and not cross and (len(supported) != 1 or len(selected) != 1):
                raise ValueError("same-K cache policy must select one K for the whole agent")
            if metadata and execution.get("cache_cross_k") and managed and not cross and selected != {0}:
                raise ValueError("positive-K profile requires its declared cache family; only whole-agent K=0 may opt out")
            for plan, actual_cross, actual_block in entries:
                if managed and any(key not in plan for key in ("cache_cross_k", "cache_block_size")):
                    raise ValueError("managed instance requires explicit cache_cross_k and cache_block_size")
                if actual_cross != cross or actual_block != block:
                    raise ValueError("instance cache settings differ from the agent cache policy")
                if plan.get("cache_family_id") != family:
                    raise ValueError("instance cache family differs from the agent cache policy")
        for plan, cross_k, block_size in entries:
            if not cross_k:
                continue
            # Importing this dataclass neither imports vLLM nor allocates CUDA.
            from coreflow_mtp.runtime.config import InstanceConfig
            config = InstanceConfig(model=plan["model"], instance_id=plan["instance_id"],
                agent_id=agent_id, port=plan["port"], context_lower=plan["context_lower"],
                context_upper=plan["context_upper"], speculative_k=plan["speculative_tokens"],
                tensor_parallel_size=plan["tensor_parallel_size"], max_model_len=plan["max_model_len"],
                dtype=getattr(args, "dtype", "bfloat16"), seed=getattr(args, "seed", 17),
                max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
                gpu_memory_utilization=args.gpu_memory_utilization,
                kv_cache_memory_bytes=args.kv_cache_memory_bytes,
                enable_chunked_prefill=args.enable_chunked_prefill,
                enable_prefix_caching=args.enable_prefix_caching, enforce_eager=args.enforce_eager,
                enable_cache_management=getattr(args, "enable_cache_management", False),
                cache_cross_k=cross_k, cache_block_size=block_size,
                cpu_cache_bytes=args.cpu_cache_bytes, retained_gpu_fraction=args.retained_gpu_fraction)
            if metadata.get("dtype", config.dtype) != config.dtype:
                raise ValueError("instance dtype differs from the profiled cache family")
            if policy is not None and config.cache_family_id != policy["cache_family_id"]:
                raise ValueError("local model/weights, TP or block size changed the declared cache family")
    return plans


def _start_ticks(pid):
    try:
        # /proc/<pid>/stat comm can contain spaces and parentheses.
        tail = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return tail[19]
    except (OSError, IndexError):
        return None


def _same_process(item):
    return item.get("start_ticks") is not None and _start_ticks(int(item["pid"])) == item["start_ticks"]


def write_state(path, items):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(items, indent=2, ensure_ascii=False))
    temporary.replace(path)


def _start(args):
    if args.enable_cache_management and not args.enable_prefix_caching:
        raise ValueError("--enable-cache-management requires --enable-prefix-caching")
    devices = parse_devices(args.devices or os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    data = json.loads(Path(args.allocation).read_text())
    validate_profile_configuration(data, args)
    plans = plan_instances(data, devices,
                           model=args.model, base_port=args.base_port,
                           max_model_len=args.max_model_len)
    validate_cache_plan(data, args, plans)
    for plan in plans:
        plan["command"] = build_command(plan, args)
    if args.dry_run:
        print(json.dumps(plans, indent=2, ensure_ascii=False))
        return
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "instances.json"
    if state_path.exists():
        raise ValueError(f"state already exists: {state_path}; stop/use a new output directory")
    # Fail before allocating GPU memory if the controller is absent.
    if args.controller_url:
        request_json(args.controller_url.rstrip("/") + "/health")
    items = []
    try:
        for plan in plans:
            with (out / f"{plan['instance_id']}.log").open("w") as log:
                proc = subprocess.Popen(plan["command"], cwd=str(ROOT),
                                        env=clean_engine_env(plan["gpu_devices"]),
                                        stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            item = dict(plan, pid=proc.pid, start_ticks=_start_ticks(proc.pid),
                        endpoint=f"http://127.0.0.1:{plan['port']}")
            items.append(item)
            write_state(state_path, items)
            print(f"Starting {plan['instance_id']}: GPU {plan['gpu_devices']}, K={plan['speculative_tokens']}", flush=True)
            deadline = time.monotonic() + args.health_timeout
            health = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{plan['instance_id']} exited {proc.returncode}; see {out}")
                try:
                    health = request_json(item["endpoint"] + "/health", timeout=2)
                    if health.get("ready") is True or health.get("status") == "ok":
                        break
                except (OSError, ValueError, urllib.error.URLError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"engine startup timed out; see {out}")
            if args.controller_url:
                cfg = health.get("configuration", {})
                registration = {
                    "instance_id": plan["instance_id"], "agent_id": plan["agent_id"],
                    "host": "127.0.0.1", "port": plan["port"],
                    "context_range": [plan["context_lower"], plan["context_upper"]],
                    "num_gpus": plan["tensor_parallel_size"],
                    "speculative_tokens": plan["speculative_tokens"],
                    "capabilities": health.get("capabilities", {}),
                    "model": plan["model"], "max_model_len": plan["max_model_len"],
                    "backend_signature": health.get("backend_signature", cfg.get("backend_signature")),
                }
                request_json(args.controller_url.rstrip("/") + "/register", registration)
            item["ready"] = True
            write_state(state_path, items)
        print(f"Ready: {len(items)} instances; state {state_path}", flush=True)
    except BaseException:
        # Only terminate the exact process groups created by this invocation.
        for item in items:
            if _same_process(item):
                with suppress(ProcessLookupError):
                    os.killpg(item["pid"], signal.SIGTERM)
        raise


def _stop(args):
    path = Path(args.state_file).resolve()
    items = json.loads(path.read_text())
    for item in items:
        if _same_process(item):
            with suppress(ProcessLookupError):
                os.killpg(int(item["pid"]), signal.SIGTERM)
            print(f"Stopped owned instance {item['instance_id']}")
        else:
            print(f"Skipped exited/reused PID {item['pid']}")
    # Keep state/logs for audit; future runs use a fresh directory.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("--allocation", required=True)
    start.add_argument("--model")
    start.add_argument("--devices", help="physical numeric GPU IDs; otherwise CUDA_VISIBLE_DEVICES")
    start.add_argument("--python", default=sys.executable)
    start.add_argument("--controller-url", default="http://127.0.0.1:18500")
    start.add_argument("--base-port", type=int, default=18100)
    start.add_argument("--max-model-len", type=int, default=8192)
    start.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16")
    start.add_argument("--seed", type=int, default=17)
    start.add_argument("--max-num-seqs", type=int, default=16)
    start.add_argument("--max-num-batched-tokens", type=int, default=8192)
    start.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    start.add_argument("--kv-cache-memory-bytes", type=int)
    start.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=True)
    start.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=False)
    start.add_argument("--enable-cache-management", action="store_true")
    start.add_argument("--cache-block-size", type=int)
    start.add_argument("--cache-cross-k", action="store_true")
    start.add_argument("--cpu-cache-bytes", type=int, default=2147483648)
    start.add_argument("--retained-gpu-fraction", type=float, default=.4)
    start.add_argument("--cache-storage-root", default=str(ROOT / "run/cache_store"))
    start.add_argument("--cache-policy-profile")
    start.add_argument("--cache-affinity-routing", action="store_true")
    start.add_argument("--execution-trace-dir")
    start.add_argument("--enable-chunked-prefill", action=argparse.BooleanOptionalAction, default=True)
    start.add_argument("--health-timeout", type=float, default=600)
    start.add_argument("--out-dir", required=True)
    start.add_argument("--dry-run", action="store_true")
    start.set_defaults(func=_start)
    stop = sub.add_parser("stop")
    stop.add_argument("--state-file", required=True)
    stop.set_defaults(func=_stop)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
