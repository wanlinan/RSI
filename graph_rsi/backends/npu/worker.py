"""One torchrun rank for the pinned HyperParallel DSV4.1 TextTrainer recipe."""
from __future__ import annotations

import hashlib
import os
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from graph_rsi.backends.npu.ascend import _COMPILE
from graph_rsi.experiment.records import json_sha, load, read_source, save, sha
from graph_rsi.tools.graph import hp_patch
from graph_rsi.tools.graph.codepass import _fingerprint, _interface, apply_source, transform
from graph_rsi.tools.graph.evidence import ProfilePass
from graph_rsi.tools.graph.review import unpack

_FIELDS = ("input_ids", "position_ids", "labels", "shift_labels", "loss_mask", "token_count")


def _input_signature(batches):
    """Fingerprint ordered post-packing text fields outside the timed section."""
    digest = hashlib.sha256()
    tokens = 0
    for batch in batches:
        tokens += int(batch["token_count"].item())
        for name, tensor in batch.items():
            cpu = tensor.detach().cpu().contiguous()
            digest.update(f"{name}:{cpu.dtype}:{tuple(cpu.shape)}:".encode())
            digest.update(cpu.numpy().tobytes())
    return tokens, digest.hexdigest()


def _parameter_sample(model):
    """Sample updated local shards without triggering a full-parameter gather."""
    params = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
            if not local.is_meta and local.numel() and local.is_contiguous():
                params.append((name, local))
    if not params:
        raise RuntimeError("没有可抽样的本地可训练参数")
    sample, names = [], []
    for i in sorted({0, len(params) // 2, len(params) - 1}):
        name, local = params[i]
        start = max(0, local.numel() // 2 - 2)
        sample.extend(local.detach().view(-1)[start:start + 4].cpu().float().tolist())
        names.append(name)
    return names, sample


class Probe:
    def __init__(self, rank, world_size, spec, profiling=False):
        self.spec = spec
        self.profiling = profiling
        self.data = dict(rank=rank, world_size=world_size, steps=[], compile_ms=0.0, audit={})
        self.batches = []
        self.captures = self.replays = 0
        self.capture_ms = 0.0

    def insert_pass(self, pipeline, acl_pass, profile_pass):
        cfg = pipeline.config
        if "spec" in self.data:
            raise RuntimeError("每个训练进程只允许编译一份联合图")
        if (cfg.pp_enabled or cfg.inductor_mode != "off" or not cfg.fsdp_enabled
                or cfg.dp_mode != "fsdp" or cfg.aclgraph_max_capture_regions != 0):
            raise RuntimeError("实际编译模式与当前 FSDP 联合图训练方案不符")
        effective = {key: getattr(cfg, key) for key in (*_COMPILE, "fsdp_bucketing")}
        effective["rules"] = self.spec["rules"]
        if effective != self.spec or any(type(v) is not type(self.spec[k]) for k, v in effective.items()):
            raise RuntimeError("实际编译选项与本次计划不符")
        # Run after sharding, bucketing and overlap, but never rewrite a captured graph.
        terminal = [i for i, item in enumerate(pipeline.passes) if isinstance(item, acl_pass)]
        if terminal != ([len(pipeline.passes) - 1] if cfg.aclgraph_mode == "static" else []):
            raise RuntimeError("ACLGraphPass 缺失或不在末尾")
        index = terminal[0] if terminal else len(pipeline.passes)
        pipeline.passes.insert(index, profile_pass(effective["rules"], self.data["audit"]))
        self.data.update(spec=effective, mode=cfg.aclgraph_mode)

    def measure(self, train_step, trainer, npu, dist, *args, **kwargs):
        base = trainer.base
        if base.graph_compiler is None:
            raise RuntimeError("实验需要启用联合图编译器")
        if dist.get_rank() != self.data["rank"] or dist.get_world_size() != self.data["world_size"]:
            raise RuntimeError("实际分布式进程组与 torchrun 不符")
        if self.profiling:
            # Extra barriers, D2H samples and memory queries distort the next
            # profiler interval. Only record completion and capture activity.
            self.replays = self.captures = 0
            result = train_step(trainer, *args, **kwargs)
            self.data["steps"].append(dict(step=int(base.state.global_step),
                                           captures=self.captures, replays=self.replays))
            return result
        self.batches.clear()
        self.captures = self.replays = 0
        self.capture_ms = 0.0
        # Keep host-side fingerprints of the preceding step out of all ranks' timers.
        dist.barrier()
        npu.synchronize()
        npu.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        result = train_step(trainer, *args, **kwargs)
        npu.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        peak = int(npu.max_memory_allocated())
        reserved = int(npu.max_memory_reserved())
        if "spec" not in self.data:
            raise RuntimeError("未执行预期的联合图构建流程")
        if len(self.batches) != base.num_micro_batches or not self.batches:
            raise RuntimeError("微批次记录不完整")
        tokens, input_hash = _input_signature(self.batches)
        self.batches.clear()
        names, sample = _parameter_sample(base.model)
        if self.data.setdefault("sample_names", names) != names:
            raise RuntimeError("训练过程中抽样参数改变")
        self.data["steps"].append(dict(
            step=int(base.state.global_step), ms=elapsed, loss=float(result["loss"]),
            grad_norm=float(result["grad_norm"]), peak_bytes=peak, reserved_bytes=reserved,
            captures=self.captures, replays=self.replays, capture_ms=self.capture_ms,
            tokens=tokens, input_hash=input_hash, sample=sample,
        ))
        return result

    def save(self, directory):
        if not self.data["steps"]:
            raise RuntimeError("没有完整的训练步")
        save(Path(directory) / f"rank-{self.data['rank']}.json", self.data, indent=None)


@contextmanager
def observe(probe, trainer, compiler, pipeline, acl_pass, wrapper, profile_pass, npu, dist):
    """Scope all hooks to this worker, including on exceptions from a native pass."""
    original_compile, original_build = compiler.compile, pipeline.build
    original_batch, original_step = trainer.on_micro_step_begin, trainer.train_step
    original_capture, original_replay = wrapper._capture, wrapper._replay_outputs

    def compile_graph(instance, *args, **kwargs):
        cfg = instance.pass_config

        def build(pipe):
            built = original_build(pipe)
            if built.config is cfg:
                probe.insert_pass(built, acl_pass, profile_pass)
            return built

        # Only PassConfig exposes bucketing. Set it before the native validation.
        cfg.fsdp_bucketing = probe.spec["fsdp_bucketing"]
        with patch.object(pipeline, "build", build):
            start = time.perf_counter_ns()
            result = original_compile(instance, *args, **kwargs)
            probe.data["compile_ms"] += (time.perf_counter_ns() - start) / 1e6
            return result

    def batch(instance, micro_batch):
        if not probe.profiling:
            observed = {key: micro_batch[key] for key in _FIELDS}
            packed = micro_batch.get("packed_seq_params")
            if packed is not None:
                observed["cu_seq_lens"] = packed.cu_seq_lens
            probe.batches.append(observed)
        return original_batch(instance, micro_batch)

    def step(instance, *args, **kwargs):
        if len(probe.data["steps"]) == 1 and hasattr(profile_pass, "warmup_check"):
            with profile_pass.warmup_check(probe.data["audit"]):
                return probe.measure(original_step, instance, npu, dist, *args, **kwargs)
        return probe.measure(original_step, instance, npu, dist, *args, **kwargs)

    def capture(*args, **kwargs):
        start = time.perf_counter_ns()
        result = original_capture(*args, **kwargs)
        probe.capture_ms += (time.perf_counter_ns() - start) / 1e6
        probe.captures += 1
        return result

    def replay(*args, **kwargs):
        # At this revision call_boxed invokes this only after graph.replay succeeds.
        result = original_replay(*args, **kwargs)
        probe.replays += 1
        return result

    with (patch.object(compiler, "compile", compile_graph),
          patch.object(trainer, "train_step", step),
          patch.object(trainer, "on_micro_step_begin", batch),
          patch.object(wrapper, "_capture", capture),
          patch.object(wrapper, "_replay_outputs", replay)):
        yield


def _contract(gm):
    """Verify graph I/O and ordered collective signatures across independently traced graphs."""
    from graph_rsi.tools.graph.codepass import _metadata, _operation
    from graph_rsi.tools.profiler.fx import snapshot

    endpoints, protocol = [], []
    for node, (barrier, _, _, comm_type) in snapshot(gm).items():
        if node.op in ("placeholder", "output"):
            endpoints.append((_metadata(node), _operation(node, _metadata)))
        if barrier in ("collective", "other_comm") or comm_type:
            protocol.append((_operation(node, _metadata), _metadata(node), comm_type))
    return json_sha([_interface(gm), endpoints, protocol])


def _baseline(gm, audit):
    audit["hp_contract"] = _contract(gm)


def main(profile_pass=partial(ProfilePass, apply_pass=_baseline)):
    directory = Path(os.environ["RSI_TRIAL_DIR"]).resolve(strict=True)
    request = load(directory / "request.json")
    probe = Probe(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), request["spec"],
                  profiling=request.get("profile", False))
    if probe.data["world_size"] != request["contract"]["world_size"]:
        raise RuntimeError("torchrun 卡数与实验计划不符")

    import torch.distributed as dist
    import torch_npu
    from hyper_parallel.compile.compiler import GraphCompiler
    from hyper_parallel.compile.passes.aclgraph_pass import ACLGraphPass
    from hyper_parallel.compile.passes.aclgraph_runtime import ACLGraphWrapper
    from hyper_parallel.compile.passes.pipeline import PassPipeline
    from hyper_parallel.trainer.config.parser import parse_training_args
    from hyper_parallel.trainer.text_trainer import TextTrainer

    with observe(probe, TextTrainer, GraphCompiler, PassPipeline, ACLGraphPass,
                 ACLGraphWrapper, profile_pass, torch_npu.npu, dist):
        # The native CLI also launches a code-export sidecar. Benchmark only
        # the trainer, without publishing generated artifacts in the checkout.
        TextTrainer(parse_training_args()).train()
    probe.save(directory)


def _audit(gm, layers, digest, windows, *, patch=None):
    report = transform(gm, layers)
    rows = report.pop("graph")
    if windows is not None:
        report["screen_windows"] = windows(rows)
    if patch:
        # Source edits share a single import and a single observable trace.
        # Never attribute fictitious intermediate graph fingerprints to them.
        report["hp"] = patch
        report["before"] = patch["original"]
        report["layers"] = report["edits"]
        fx_hits = iter(report["hits"])
        joint = patch.get("joint_layers", ())
        report["layer_hits"] = [(count or 0) + (next(fx_hits) if not count or i in joint else 0)
                                for i, count in enumerate(patch["edits"])]
        if next(fx_hits, None) is not None:
            raise ValueError("FX layer audit mismatch")
        report["hits"] = [sum(report["layer_hits"])]
        report["edits"] = [dict(sha256=digest, before=report["before"], after=report["after"])]
    elif len(layers) > 1:
        # One immutable proposal with independently auditable layer effects.
        report["layers"], report["layer_hits"] = report["edits"], report["hits"]
        report["hits"] = [sum(report["layer_hits"])]
        report["edits"] = [dict(sha256=digest, before=report["before"], after=report["after"])]
    print(f"Verified implementation edits {report['hits']} using {digest}", flush=True)
    return report, rows


def _compare(gm, layers, comparison, before):
    # Full metadata and idempotence checks belong to preflight, outside both ABBA legs.
    interface = _interface(gm)
    for layer in layers:
        apply_source(gm, layer)
        gm.graph.lint()
        gm.recompile()
    after = _fingerprint(gm)
    if (before != after) != bool(layers) or _interface(gm) != interface:
        raise ValueError("Unexpected graph effect")
    return dict(comparison, before=before, after=after)


def run_pass(*, compare=False, windows=None):
    """Load the reviewed chain once per rank. Only comparison A may use an unmodified graph."""
    if os.environ.get("GRAPH_RSI_TRUST_PYTHON") != "1":
        raise ValueError("Only run reviewed Python on an allocated node")
    digest = os.environ["GRAPH_RSI_SHA256"]
    raw = read_source(Path(os.environ["GRAPH_RSI_PASS"]), digest)
    if compare:
        mode = os.environ["GRAPH_RSI_VARIANT"]
        if mode not in {"A", "B"}:
            raise ValueError("Expected matched control A or candidate B")
        parent = os.environ["GRAPH_RSI_PARENT_SHA256"]
        control = read_source(Path(os.environ["GRAPH_RSI_PARENT"]), parent) if parent else None
        comparison = dict(variant=mode, sha256=digest, parent_sha256=parent,
                          min_gain=float(os.environ["GRAPH_RSI_MIN_GAIN"]))
        if mode == "A":
            raw = control
    layers = unpack(raw) if raw is not None else []
    edits = [hp_patch.parse(layer) for layer in layers]
    joint = [i for i, layer in enumerate(layers) if hp_patch.joint(layer)]
    fx = [layer for i, layer in enumerate(layers) if not edits[i] or i in joint]
    original = None
    if any(edits):
        if windows is not None:
            raise ValueError("HyperParallel edits require a full network control")
        root = Path(os.environ["GRAPH_RSI_PASS"]).parent.parent
        row = load(root / "baseline" / f"rank-{int(os.environ['RANK'])}.json")
        original = row["audit"]

    def apply_pass(gm, audit):
        patch = None
        if original is not None:
            gm.graph.lint()
            actual = _contract(gm)
            if original.get("hp_contract") != actual:
                from graph_rsi.backends.npu.contract_diagnostic import MESSAGE, explain
                detail = explain(gm, root, original.get("hp_contract"), actual) if os.environ["RANK"] == "0" else None
                raise ValueError(f"{MESSAGE} [{detail}]" if detail else MESSAGE)
            patch = dict(modules=active.receipt(), original=original["before"], traced=audit["before"],
                         edits=[len(span) or None for span in edits])
            if joint:
                patch["joint_layers"] = joint
        if compare:
            audit["comparison"] = _compare(gm, fx, comparison, audit["before"])
            if patch:
                audit["comparison"].update(before=original["before"], hp=patch)
            return None
        audit["python"], rows = _audit(gm, fx, digest, windows, patch=patch)
        return rows

    profile = partial(ProfilePass, apply_pass=apply_pass)
    if original is None:
        main(profile)
    else:
        prior = {}
        modules = hp_patch.prepare(Path(os.environ["HP_ROOT"]), layers, prior=prior)
        with hp_patch.overlay(modules) as active:
            profile.warmup_check = partial(active.record_execution, prior=prior)
            main(profile)


if __name__ == "__main__":
    mode = os.environ.pop("RSI_WORKER_MODE", "baseline")
    if mode == "baseline":
        main()
    elif mode in ("pass", "compare"):
        run_pass(compare=mode == "compare")
    else:
        raise ValueError("Unknown training worker mode")
