"""Measure a HyperParallel DSV4.1 training-demo recipe on eight Ascend NPUs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def fingerprint(batches):
    """Copy small packed inputs to the host only after the timed update."""
    digest = hashlib.sha256()
    for batch in batches:
        for key, tensor in batch.items():
            value = tensor.detach().cpu().contiguous()
            digest.update(f"{key}/{value.dtype}/{tuple(value.shape)}/".encode())
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def sample(model):
    """Read a few updated local values without gathering distributed parameters."""
    shards = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            local = param.to_local() if hasattr(param, "to_local") else param
            if not local.is_meta and local.is_contiguous() and local.numel():
                shards.append((name, local))
    if not shards:
        raise RuntimeError("No trainable local shards to sample")
    shards.sort(key=lambda pair: pair[0])
    values = []
    for i in sorted({0, len(shards) // 2, len(shards) - 1}):
        flat = shards[i][1].detach().view(-1)
        start = max(0, flat.numel() // 2 - 2)
        values.extend(flat[start:start + 4].cpu().float().tolist())
    return values


def worker(config, out, profile=False):
    import torch.distributed as dist
    from torch_npu import npu
    import hyper_parallel
    from hyper_parallel.trainer.config.parser import parse_training_args
    from hyper_parallel.trainer.text_trainer import TextTrainer

    if Path(hyper_parallel.__file__).resolve().parent != Path.cwd() / "hyper_parallel":
        raise RuntimeError("HyperParallel must be imported from the checkout under test")
    cfg = parse_training_args([str(config)])
    if (not cfg.model.to_dict()["_target_"].startswith("hyper_parallel.models.deepseek_v41.")
            or not cfg.compile.enabled or not cfg.compile.use_joint_graph
            or cfg.training.max_steps != 30 or cfg.accelerator.pp_size != 1
            or cfg.profiler.enable or getattr(cfg, "dry_run", None)):
        raise ValueError("Require 30 steps of DSV4.1 joint graph with PP=1, no profiler or dry-run")
    if profile:
        # Use HyperParallel's native torch_npu.profiler callback in a separate
        # launch. Keep the timing probe, D2H samples and barriers out of its trace.
        cfg.training.max_steps = 10
        cfg.profiler.enable = True
        cfg.profiler.start_step, cfg.profiler.stop_step = 9, 10
        cfg.profiler.rank_ids = list(range(8))
        cfg.profiler.output_path = str(out)
        cfg.profiler.level = 1
        cfg.profiler.warmup_steps = 0
        cfg.profiler.memory = cfg.profiler.with_stack = False
        cfg.profiler.analysis.enable = True
        cfg.profiler.analysis.async_mode = False
    rows = []

    class MeasuredTrainer(TextTrainer):
        def on_micro_step_begin(self, micro_batch):
            keys = ("input_ids", "position_ids", "labels", "shift_labels", "loss_mask", "token_count")
            inputs = {key: micro_batch[key] for key in keys}
            inputs["cu_seq_lens"] = micro_batch["packed_seq_params"].cu_seq_lens
            self.batches.append(inputs)
            super().on_micro_step_begin(micro_batch)

        def train_step(self, data_iterator):
            self.batches = []
            dist.barrier()
            npu.synchronize()
            npu.reset_peak_memory_stats()
            start = time.perf_counter_ns()
            result = super().train_step(data_iterator)
            npu.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            peak = npu.max_memory_allocated()
            reserved = npu.max_memory_reserved()
            if not self.base.graph_compiler.is_compiled or len(self.batches) != self.base.num_micro_batches:
                raise RuntimeError("Missing compiled joint graph or incomplete micro-batches")
            if not rows:
                code = self.base.graph_compiler.joint_graph.graph_module.code.encode()
                self.fx = hashlib.sha256(code).hexdigest()
                if dist.get_rank() == 0:
                    (out / "rank-0.fx.py").write_bytes(code)
            rows.append(dict(step=self.base.state.global_step, ms=elapsed, peak_bytes=peak,
                             reserved_bytes=reserved, fx=self.fx,
                             loss=float(result["loss"]), grad_norm=float(result["grad_norm"]),
                             input=fingerprint(self.batches), sample=sample(self.base.model)))
            return result

    trainer = TextTrainer(cfg) if profile else MeasuredTrainer(cfg)
    if dist.get_world_size() != 8 or trainer.base.graph_compiler is None:
        raise RuntimeError("Expected eight GraphCompiler ranks")
    rank = dist.get_rank()
    trainer.train()
    if profile:
        compiler = trainer.base.graph_compiler
        if trainer.base.state.global_step != 10 or not compiler.is_compiled:
            raise RuntimeError("Incomplete profiled DSV4.1 joint graph run")
        if rank == 0:
            (out / "rank-0.fx.py").write_text(compiler.joint_graph.graph_module.code, encoding="utf-8")
        return
    if not rows or len(rows) != cfg.training.max_steps:
        raise RuntimeError(f"Expected {cfg.training.max_steps} complete steps, got {len(rows)}")
    (out / f"rank-{rank}.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", action="store_true", help="Collect a separate baseline trace at steps 9–10")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.config, args.out, args.profile)
    ids = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if len(ids) != 8 or not all(i.isdecimal() for i in ids) or len(set(map(int, ids))) != 8:
        parser.error("Set ASCEND_RT_VISIBLE_DEVICES to eight allocated NPU IDs")
    args.out.mkdir(parents=True, exist_ok=True)
    if "LOCAL_RANK" in os.environ or any(args.out.glob("rank-*.json")) or (args.out / "profile").exists():
        parser.error("Launch once outside torchrun with a fresh output directory")
    os.environ.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", HCCL_DETERMINISTIC="true",
                      HCCL_OP_EXPANSION_MODE="HOST", PYTHONDONTWRITEBYTECODE="1")
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [os.getcwd(), os.getenv("PYTHONPATH")]))
    os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", "--standalone",
                              "--nproc_per_node=8", "--max_restarts=0", str(Path(__file__).resolve()),
                              "--worker", *(["--profile"] if args.profile else []),
                              str(args.config.resolve(strict=True)), str(args.out.resolve())])


if __name__ == "__main__":
    main()
