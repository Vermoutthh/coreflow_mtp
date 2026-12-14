"""Versioned logical prefix transport for compatible positive-K Qwen MTP.

Native vLLM still owns block allocation, hashing and computed-token progress.
This module only translates completed checkpoint payloads into the destination
worker's actual views. No source speculative workspace is advertised as KV.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def tensor_digest(tensor):
    import torch
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def select_prefix_groups(groups, specs, reusable_tokens):
    """Keep all leased KV pages and one checkpoint per GDN layer at the native hit."""
    by_gid = {spec["gid"]: spec for spec in specs}
    if (not specs or len(by_gid) != len(specs) or len(groups) != len(specs)
            or {g["gid"] for g in groups} != set(by_gid)):
        raise ValueError("prefix export requires each logical group exactly once")
    if type(reusable_tokens) is not int or reusable_tokens <= 0:
        raise ValueError("invalid native prefix length")
    selected = []
    for group in groups:
        spec = by_gid[group["gid"]]
        if spec["kind"] == "attention":
            # MTP may replay the final KV block to recover hidden states.
            # Dropping that guard page here would shorten the next lookup.
            selected.append(group)
            continue
        if spec["kind"] != "gdn":
            raise ValueError("unknown logical cache group")
        blocks = [b for b in group["blocks"]
                  if (b["position"] + 1) * spec["block_size"] == reusable_tokens]
        if len(blocks) != 1:
            raise ValueError("missing or duplicate GDN checkpoint at native hit boundary")
        selected.append(dict(group, blocks=blocks))
    return selected


def remap_logical_groups(groups, source_specs, destination_specs):
    """Map actual source pages by stable layer identity, not source group ID."""
    def index(specs):
        result, ids = {}, set()
        for spec in specs:
            key, gid = spec["key"], spec["gid"]
            if key in result or gid in ids or type(gid) is not int:
                raise ValueError("duplicate logical group identity")
            if key != json.dumps(sorted(spec["layers"]), separators=(",", ":")):
                raise ValueError("logical layer identity is inconsistent")
            result[key] = spec
            ids.add(gid)
        return result
    source, destination = index(source_specs), index(destination_specs)
    if set(source) != set(destination):
        raise ValueError("logical prefix layer sets do not match destination")
    by_gid = {group["gid"]: group for group in groups}
    if len(by_gid) != len(groups) or set(by_gid) != {s["gid"] for s in source.values()}:
        raise ValueError("migration must contain every source group exactly once")
    result = []
    for key, dst in destination.items():
        src = source[key]
        if {k: v for k, v in src.items() if k != "gid"} != {k: v for k, v in dst.items() if k != "gid"}:
            raise ValueError("logical prefix checkpoint layout does not match destination")
        group = by_gid[src["gid"]]
        result.append({"gid": dst["gid"], "blocks": [dict(b) for b in group["blocks"]]})
    return sorted(result, key=lambda group: group["gid"])


class LogicalPrefixTransport:
    def __init__(self, worker, tensors):
        import torch
        from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
        self.worker = worker
        self.tensors = tensors
        self.settings = worker.vllm_config.additional_config["coreflow_cache"]
        self.host = worker._coreflow_host_entries
        self.k = worker.vllm_config.speculative_config.num_speculative_tokens
        if self.k <= 0:
            raise ValueError("logical MTP prefix transport requires positive K")
        config = worker.model_runner.kv_cache_config
        contexts = worker.model_runner.compilation_config.static_forward_context
        self.views = {}
        self.specs = []
        for gid, group in enumerate(config.kv_cache_groups):
            spec = group.kv_cache_spec
            if spec.block_size != self.settings["block_size"]:
                raise ValueError("native cache block size differs from the configured common prefix boundary")
            names = sorted(group.layer_names)
            key = json.dumps(names, separators=(",", ":"))
            descriptor = {"gid": gid, "key": key, "layers": names,
                          "block_size": spec.block_size}
            if isinstance(spec, MambaSpec):
                if spec.mamba_type != "gdn_attention" or spec.mamba_cache_mode != "align":
                    raise ValueError("logical prefix transport only supports aligned GDN checkpoints")
                descriptor.update(kind="gdn", states=[])
                for name in names:
                    state = contexts[name].kv_cache[0]
                    if len(state) != 2 or state[0].ndim != 3 or state[1].ndim != 4:
                        raise ValueError("unrecognized GDN state views")
                    history = state[0].shape[1] - self.k
                    layer = contexts[name]
                    if history <= 0 or layer.conv1d.weight.shape[-1] - 1 != history:
                        raise ValueError("GDN canonical convolution window is inconsistent")
                    self.views[name] = state
                    descriptor["states"].append({"name": name, "history": history,
                        "conv_shape": [history, state[0].shape[2]],
                        "recurrent_shape": list(state[1].shape[1:]),
                        "conv_dtype": str(state[0].dtype),
                        "recurrent_dtype": str(state[1].dtype)})
            elif isinstance(spec, AttentionSpec):
                descriptor.update(kind="attention", page_size=spec.page_size_bytes,
                    storages=[{"name": name, "layout": storage.layout}
                              for name, storage in sorted(tensors[gid].items())])
            else:
                raise ValueError("unrecognized logical prefix cache group")
            self.specs.append(descriptor)
        canonical = [{k: v for k, v in item.items() if k != "gid"}
                     for item in sorted(self.specs, key=lambda item: item["key"])]
        self.layout = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()

    def _expected(self, groups, validate_ids=False):
        by_gid = {group["gid"]: group for group in groups}
        if len(by_gid) != len(groups) or set(by_gid) != set(range(len(self.specs))):
            raise ValueError("logical prefix requires every destination group exactly once")
        expected = {}
        for descriptor in self.specs:
            group = by_gid[descriptor["gid"]]
            positions = [block["position"] for block in group["blocks"]]
            if (not positions or any(type(p) is not int or p < 0 for p in positions)
                    or positions != sorted(set(positions))):
                raise ValueError("invalid logical checkpoint positions")
            ids = [block["block_id"] for block in group["blocks"]]
            if any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids)):
                raise ValueError("invalid or duplicate logical physical block IDs")
            if validate_ids:
                capacities = ([view.num_pages for view in self.tensors[descriptor["gid"]].values()]
                    if descriptor["kind"] == "attention" else
                    [tensor.shape[0] for state in descriptor["states"]
                     for tensor in self.views[state["name"]]])
                if not capacities or max(ids) >= min(capacities):
                    raise ValueError("physical block ID outside destination storage")
            count = len(positions)
            if descriptor["kind"] == "attention":
                for storage in descriptor["storages"]:
                    expected[(descriptor["key"], storage["name"], "attention")] = (
                        positions, (count, descriptor["page_size"]), "torch.uint8")
            else:
                for state in descriptor["states"]:
                    expected[(descriptor["key"], state["name"], "conv")] = (
                        positions, (count, *state["conv_shape"]), state["conv_dtype"])
                    expected[(descriptor["key"], state["name"], "recurrent")] = (
                        positions, (count, *state["recurrent_shape"]), state["recurrent_dtype"])
        return by_gid, expected

    def _validate(self, value, groups, validate_ids=False):
        if value.get("format_version") != 2 or value.get("logical_layout") != self.layout:
            raise ValueError("incompatible logical prefix ABI/layer layout")
        by_gid, expected = self._expected(groups, validate_ids=validate_ids)
        records = value["records"]
        found = {}
        total = 0
        for record in records:
            key = (record["group"], record["name"], record["kind"])
            if key not in expected or key in found:
                raise ValueError("logical prefix contains missing, duplicate or unknown layers")
            positions, shape, dtype = expected[key]
            data = record["data"]
            import torch
            if (not isinstance(data, torch.Tensor) or data.layout != torch.strided
                    or record["positions"] != positions or tuple(data.shape) != shape
                    or str(data.dtype) != dtype or data.device.type != "cpu"):
                raise ValueError("logical prefix tensor/position metadata does not match destination")
            if tensor_digest(data) != record["digest"]:
                raise ValueError("logical prefix checksum mismatch")
            total += data.numel() * data.element_size()
            found[key] = record
        if set(found) != set(expected) or total != value["bytes"]:
            raise ValueError("logical prefix layer coverage/byte accounting mismatch")
        return by_gid, found

    def _export_prefix(self, value, groups, boundary):
        """Project a validated CPU copy without modifying its owner's snapshot."""
        selected = select_prefix_groups(groups, self.specs, boundary)
        if selected == groups:
            return value
        _, expected = self._expected(selected)
        records = []
        for record in value["records"]:
            key = (record["group"], record["name"], record["kind"])
            positions = expected[key][0]
            if positions != record["positions"]:
                row = record["positions"].index(positions[0])
                # torch.save serializes the entire backing storage of a view.
                data = record["data"][row:row + 1].clone()
                record = dict(record, positions=positions, data=data, digest=tensor_digest(data))
            records.append(record)
        nbytes = sum(r["data"].numel() * r["data"].element_size() for r in records)
        projected = dict(value, records=records, bytes=nbytes)
        self._validate(projected, selected)
        return projected

    def run(self, action, entry_id, groups, artifact_dir=None, export_boundary=None):
        import torch
        from vllm.distributed import get_tensor_model_parallel_rank
        rank = get_tensor_model_parallel_rank()

        def path():
            root = Path(self.settings["storage_root"]).resolve()
            directory = Path(artifact_dir).resolve()
            if not directory.is_relative_to(root):
                raise ValueError("logical artifact must be under shared cache storage root")
            return directory / f"rank_{rank}.pt"

        if action == "layout":
            return {"logical_layout": self.layout, "logical_specs": self.specs}
        if action == "snapshot":
            by_gid, expected = self._expected(groups, validate_ids=True)
            dtype_sizes = {"torch.uint8": 1, "torch.bfloat16": 2, "torch.float16": 2,
                           "torch.float32": 4, "torch.float64": 8}
            from math import prod
            nbytes = sum(prod(shape) * dtype_sizes[dtype] for _, shape, dtype in expected.values())
            used = sum(v["bytes"] for key, v in self.host.items() if key != entry_id)
            if used + nbytes > self.settings["cpu_cache_bytes"]:
                raise MemoryError("bounded CPU cache is full")
            torch.cuda.synchronize()
            records = []
            for descriptor in self.specs:
                blocks = by_gid[descriptor["gid"]]["blocks"]
                positions = [block["position"] for block in blocks]
                def record(name, kind, sources):
                    first = sources[0]
                    data = torch.empty((len(sources), *first.shape), dtype=first.dtype,
                                       device="cpu", pin_memory=True)
                    for row, source in enumerate(sources):
                        data[row].copy_(source, non_blocking=False)
                    records.append({"group": descriptor["key"], "name": name, "kind": kind,
                        "positions": positions, "data": data, "digest": tensor_digest(data)})
                if descriptor["kind"] == "attention":
                    for storage in descriptor["storages"]:
                        view = self.tensors[descriptor["gid"]][storage["name"]]
                        record(storage["name"], "attention", [view.read(b["block_id"]) for b in blocks])
                else:
                    for state in descriptor["states"]:
                        conv, recurrent = self.views[state["name"]]
                        record(state["name"], "conv", [conv[b["block_id"], :state["history"]] for b in blocks])
                        record(state["name"], "recurrent", [recurrent[b["block_id"]] for b in blocks])
            value = {"format_version": 2, "logical_layout": self.layout,
                     "records": records, "bytes": nbytes}
            self._validate(value, groups)
            self.host[entry_id] = value
        elif action == "load_artifact":
            artifact = path()
            if artifact.stat().st_size > self.settings["cpu_cache_bytes"] + 16 * 1024 * 1024:
                raise ValueError("logical artifact exceeds CPU cache limit")
            value = torch.load(artifact, map_location="cpu", weights_only=True)
            self._validate(value, groups)
            used = sum(v["bytes"] for key, v in self.host.items() if key != entry_id)
            if used + value["bytes"] > self.settings["cpu_cache_bytes"]:
                raise MemoryError("bounded CPU cache is full")
            self.host[entry_id] = value
        elif action not in {"restore", "save_artifact", "inspect"}:
            raise ValueError("unknown logical cache operation")
        value = self.host.get(entry_id)
        if value is None:
            raise KeyError(f"no logical CPU prefix {entry_id}")
        by_gid, records = self._validate(value, groups, validate_ids=action == "restore")
        if action == "restore":
            # All metadata/digests are checked before any destination write.
            # Stage destination-K conv tails as zeros, never as source guesses.
            from coreflow_mtp.cache.logical import unpack_gdn_state
            staged = {}
            for descriptor in self.specs:
                if descriptor["kind"] == "gdn":
                    blocks = by_gid[descriptor["gid"]]["blocks"]
                    for state in descriptor["states"]:
                        conv, recurrent = self.views[state["name"]]
                        source_conv = records[(descriptor["key"], state["name"], "conv")]["data"]
                        source_recurrent = records[(descriptor["key"], state["name"], "recurrent")]["data"]
                        c = torch.empty((len(blocks), *conv.shape[1:]), dtype=conv.dtype)
                        r = torch.empty((len(blocks), *recurrent.shape[1:]), dtype=recurrent.dtype)
                        unpack_gdn_state({"format_version": 1, "history_size": state["history"],
                            "conv": source_conv, "recurrent": source_recurrent}, c, r, state["history"])
                        staged[state["name"]] = (c, r)
            torch.cuda.synchronize()
            for descriptor in self.specs:
                blocks = by_gid[descriptor["gid"]]["blocks"]
                if descriptor["kind"] == "attention":
                    for storage in descriptor["storages"]:
                        data = records[(descriptor["key"], storage["name"], "attention")]["data"]
                        view = self.tensors[descriptor["gid"]][storage["name"]]
                        for row, block in enumerate(blocks):
                            view.write(block["block_id"], data[row])
                else:
                    for state in descriptor["states"]:
                        conv, recurrent = self.views[state["name"]]
                        c, r = staged[state["name"]]
                        for row, block in enumerate(blocks):
                            conv[block["block_id"]].copy_(c[row])
                            recurrent[block["block_id"]].copy_(r[row])
            torch.cuda.synchronize()
            for descriptor in self.specs:
                blocks = by_gid[descriptor["gid"]]["blocks"]
                for key, record in records.items():
                    group, name, kind = key
                    if group != descriptor["key"]:
                        continue
                    if kind == "attention":
                        view = self.tensors[descriptor["gid"]][name]
                        check = torch.stack([view.read(b["block_id"]).cpu() for b in blocks])
                    else:
                        conv, recurrent = self.views[name]
                        check = torch.stack([(conv[b["block_id"], :record["data"].shape[1]]
                                              if kind == "conv" else recurrent[b["block_id"]]).cpu()
                                             for b in blocks])
                    if tensor_digest(check) != record["digest"]:
                        raise RuntimeError("logical destination GPU readback verification failed")
            # The destination's unused convolution slots must not contain old candidates.
            for descriptor in self.specs:
                if descriptor["kind"] == "gdn":
                    for state in descriptor["states"]:
                        conv = self.views[state["name"]][0]
                        for block in by_gid[descriptor["gid"]]["blocks"]:
                            if torch.count_nonzero(conv[block["block_id"], state["history"]:]).item():
                                raise RuntimeError("destination speculative convolution workspace was not reset")
        elif action == "save_artifact":
            if export_boundary is not None:
                value = self._export_prefix(value, groups, export_boundary)
            artifact = path()
            artifact.parent.mkdir(parents=True, exist_ok=True)
            torch.save(value, artifact)
        return {"rank": rank, "layout": self.layout, "bytes": value["bytes"],
                "format_version": 2, "verified_gpu_bytes": action == "restore",
                "records": [{"storage": record["name"], "kind": record["kind"],
                    "pages": len(record["positions"]), "sha256": record["digest"]}
                    for record in value["records"]]}
