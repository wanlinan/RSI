"""Run ONE requested eight-rank experiment in an allocated Linux job."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from graph_rsi.backends.npu.ascend import _CHECK, ROOT, _digest, _run
from graph_rsi.backends.npu.verify import CONTRACT, WINDOWS, request_contract
from graph_rsi.experiment.judge import DSV41_PARALLELISM, baseline, evaluate, memory_check
from graph_rsi.experiment.records import load, read_source, save, sha

REVISION = "692b6f442c46ae008adf9c2b1cfe0553561e2e02"
ORDER = sum(WINDOWS, ())
MODULE = "graph_rsi.backends.npu."


def environment(hp):
    if not sys.platform.startswith("linux") or "LOCAL_RANK" in os.environ:
        raise ValueError("Start once in the allocated Linux job, outside torchrun")
    env = os.environ.copy()
    ids = env.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if len(ids) != 8 or not all(i.isascii() and i.isdecimal() for i in ids) or len(set(map(int, ids))) != 8:
        raise ValueError("Set ASCEND_RT_VISIBLE_DEVICES to 8 distinct allocated devices")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(hp), *args], text=True, timeout=30).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--", "hyper_parallel/*.py"):
        raise ValueError(f"Need HyperParallel {REVISION} with unchanged Python sources")
    env.update(HP_ROOT=str(hp), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HCCL_DETERMINISTIC="true", HCCL_OP_EXPANSION_MODE="HOST",
               PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), str(hp), env.get("PYTHONPATH")))))
    return env


def recipe(cfg):
    expected = {
        "model": {"load_base_model": False,
                  "_target_": "hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.load_model"},
        "training": {"max_steps": 30, "global_batch_size": 8, "micro_batch_size": 1, "seed": 42},
        **DSV41_PARALLELISM,
        "compile": {"enabled": True, "use_joint_graph": True, "fsdp_allgather_prefetch": False,
                    "fsdp_overlap_grad_reduce": False},
        "profiler": {"enable": False}, "checkpoint": {"save_ckpt": False},
        "optimizer": {"_target_": "hyper_parallel.components.optim.builders.Muon"},
        "activation_checkpoint": {"mode": "full"},
    }
    for section, options in expected.items():
        for key, value in options.items():
            if cfg[section].get(key) != value:
                raise ValueError(f"Unexpected DSV4.1 demo setting {section}.{key}")
    model = cfg["model"]["config"]
    if (model["num_hidden_layers"], model["n_routed_experts"], model["v41_compress_ratios"]) != (
            4, 16, [0, 0, 2, 2]):
        raise ValueError("Expected four layers, 16 routed experts and two compressed layers")
    data = cfg["dataset"]
    if data["data_config"]["max_seq_len"] != 2304:
        raise ValueError("Expected sequence length 2304")
    for asset in (cfg["model"]["config_path"], cfg["model"]["engram_assets_path"], data["data_path"],
                  data["model_assets"]["tokenizer"]["pretrained_model_name_or_path"]):
        if not Path(asset).is_absolute() or not Path(asset).exists():
            raise ValueError("Set absolute, existing paths for model config, assets, data and tokenizer")


def records(directory, config):
    if ((directory / "exit.code").read_text().strip() != "0"
            or (directory / "config.sha256").read_text().split()[0] != config):
        raise ValueError("Need a successful matching run")
    contract = request_contract(directory, profile=False)
    return [load(directory / f"rank-{i}.json") for i in range(contract["world_size"])]


def check_pass(rows, digest):
    from graph_rsi.backends.npu.verify import runtime_hit
    for row in rows:
        audit = row["audit"]["python"]
        if (len(audit["edits"]) != 1 or audit["edits"][0]["sha256"] != digest
                or len(audit["hits"]) != 1 or audit["hits"][0] <= 0):
            raise ValueError("Pass not audited on every rank")
        if audit["before"] == audit["after"] and not (
                runtime_hit(audit.get("hp")) and audit["hp"]["original"] == audit["before"]):
            raise ValueError("Pass not audited on every rank")


def compare(rows, control, *, continuous=False, contract=CONTRACT):
    result = evaluate(rows, baseline(), contract, control)
    if control:
        ref = evaluate(control, baseline(), contract)
        result["memory"] = memory_check(result, [ref], contract)
        if continuous:
            # Match ABBA. Subtracting the ratio from one can round an exact 0.3% gain above the gate.
            result["gain"] = (ref["step_ms"] - result["step_ms"]) / ref["step_ms"]
        else:
            result["gain"] = 1 - result["step_ms"] / ref["step_ms"]
    return result


def plan(root, stage, config, digest, *, diagnostic=False):
    if diagnostic and (stage != "profile-pass" or "GRAPH_RSI_MIN_GAIN" not in os.environ):
        raise ValueError("Diagnostic mode requires a separate continuous Pass capture")
    if stage == "baseline":
        return root / stage, None
    control = records(root / "baseline", config)
    evaluate(control, baseline(), CONTRACT)
    preflight = root / "preflight" / (digest or "")
    if stage == "preflight":
        return preflight, control
    if stage in ORDER or stage == "profile-pass":
        rows = records(preflight, config)
        check_pass(rows, digest)
        # A separate diagnostic run can explain a completed, numerically valid
        # memory veto. It cannot supply a control, a gain or a verification.
        if diagnostic:
            evaluate(rows, baseline(), CONTRACT, control)
        else:
            compare(rows, control)
    if stage in ORDER:
        parent = os.environ.get("GRAPH_RSI_PARENT_SHA256", "")
        gain = float(os.environ["GRAPH_RSI_MIN_GAIN"])
        if not 0 < gain < 1:
            raise ValueError("Invalid minimum gain")
        if parent:
            if parent == digest:
                raise ValueError("Parent and candidate must differ")
            read_source(Path(os.environ["GRAPH_RSI_PARENT"]), parent)
            parent_rows = records(root / "preflight" / parent, config)
            check_pass(parent_rows, parent)
            compare(parent_rows, control)
        for name in ORDER[:ORDER.index(stage)]:
            previous = records(root / name, config)
            for row in previous:
                audit = row["audit"]["comparison"]
                if audit["sha256"] != digest or audit["variant"] != name[0]:
                    raise ValueError("Frozen comparison changed")
                if audit["parent_sha256"] != parent or audit["min_gain"] != gain:
                    raise ValueError("Frozen parent or threshold changed")
            compare(previous, control)
    return root / stage, control


def _remaining(deadline, limit):
    if deadline is None:
        return limit
    left = deadline - time.time()
    if not math.isfinite(left) or left <= 0:
        raise TimeoutError("Device experiment deadline expired")
    return min(left, limit)


def launch(directory, hp, env, deadline, timeout, *, mode, module="worker"):
    """Use the same device checks and one fresh eight-rank group for every training stage."""
    env = dict(env, RSI_TRIAL_DIR=str(directory), RSI_WORKER_MODE=mode)
    _run([sys.executable, "-c", _CHECK], hp, env, directory / "device.log",
         _remaining(deadline, min(timeout, 150)))
    _run([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
          "--max_restarts=0", "--module", MODULE + module, str(directory / "config.yaml")],
         directory, env, directory / "train.log", _remaining(deadline, timeout))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("baseline", "profile", "preflight", "profile-pass", *ORDER))
    for key in ("hp", "config", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--pass-py", type=Path)
    parser.add_argument("--trust-python", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--profile-memory", action="store_true", help="Collect allocator records only during profiling")
    parser.add_argument("--profile-all-ranks", action="store_true",
                        help="Collect steps 9 and 10 on all eight ranks during a separate profile stage")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--deadline", type=float, help="Absolute campaign cutoff, Unix seconds")
    args = parser.parse_args(argv)
    profiling = args.stage in ("profile", "profile-pass")
    if args.profile_memory and not profiling:
        parser.error("--profile-memory requires a standalone profiling stage")
    if args.profile_all_ranks and not profiling:
        parser.error("--profile-all-ranks requires --stage profile or --stage profile-pass")
    stage, config = args.stage, args.config.resolve(strict=True)
    root, hp = args.out.resolve(), args.hp.resolve(strict=True)
    if root.is_relative_to(hp) or args.timeout <= 0:
        parser.error("Use a directory outside HP and a positive timeout")
    needs_pass = stage not in ("baseline", "profile")
    if needs_pass != bool(args.pass_py) or needs_pass != args.trust_python:
        parser.error("Only candidate and paired stages require --pass-py FILE --trust-python")
    env = environment(hp)
    import yaml
    raw = config.read_bytes()
    cfg = yaml.safe_load(raw)
    recipe(cfg)
    digest = sha(read_source(args.pass_py)) if needs_pass else None
    if args.diagnostic_only and (not args.profile_all_ranks or root.parent.name != "candidate-profiles"
                                 or root.name != digest):
        parser.error("Expected a dedicated all-rank candidate directory")
    config_sha = sha(raw)
    directory, control = plan(root, stage, config_sha, digest, diagnostic=args.diagnostic_only)
    directory.mkdir(parents=True, exist_ok=False)
    mode = "baseline"
    if needs_pass:
        env.update(GRAPH_RSI_TRUST_PYTHON="1", GRAPH_RSI_PASS=str(args.pass_py.resolve()), GRAPH_RSI_SHA256=digest)
        mode = "pass"
        if stage in ORDER:
            mode = "compare"
            env["GRAPH_RSI_VARIANT"] = stage[0]
    if profiling:
        if args.profile_memory:
            cfg["profiler"]["memory"] = True
        cfg["training"]["max_steps"] = 10
        ranks = list(range(CONTRACT["world_size"])) if args.profile_all_ranks else [0]
        cfg["profiler"].update(enable=True, start_step=9, stop_step=10, output_path="./sampling", rank_ids=ranks,
                               level=1, analysis=dict(enable=True, async_mode=False))
        raw = yaml.safe_dump(cfg, sort_keys=False).encode()
        config_sha = sha(raw)
    frozen = directory / "config.yaml"
    frozen.write_bytes(raw)
    (directory / "config.sha256").write_text(f"{config_sha}  config.yaml\n")
    save(directory / "request.json", dict(spec=baseline(), contract=CONTRACT, profile=profiling))
    launch(directory, hp, env, args.deadline, args.timeout, mode=mode)
    if _digest(frozen) != config_sha:
        raise ValueError("Configuration changed while running")
    (directory / "exit.code").write_text("0\n")
    if profiling:
        print(directory / "sampling")
        return
    rows = records(directory, config_sha)
    if stage == "preflight":
        check_pass(rows, digest)
    metrics = compare(rows, control)
    save(directory / "metrics.json", metrics)
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
