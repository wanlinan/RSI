"""Single-node eight-NPU adapter for HyperParallel's DSV4.1 joint FX recipe."""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys


REVISION = "1cf468691e80dee6249afee2f3851b59c071d8ac"
CONFIG = "hyper_parallel/compile/examples/dsv41_graph/train_deepseek_v41_graph_fsdp_tp_ep.yaml"
ROOT = Path(__file__).resolve().parents[3]
_COMPILE = ("fsdp_allgather_prefetch", "fsdp_overlap_grad_reduce", "max_in_flight_gb",
            "aclgraph_mode", "aclgraph_min_capture_nodes")


def _check_source(repo):
    def read(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True, timeout=30, stderr=subprocess.STDOUT
        ).strip()

    try:
        if read("rev-parse", "HEAD") != REVISION:
            raise ValueError(f"本适配器对应 HyperParallel 提交 {REVISION}")
        if read("status", "--porcelain", "--", "hyper_parallel", "scripts"):
            raise ValueError("HyperParallel 代码或训练配置有本地更改，请使用干净的源码目录")
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"无法检查 HyperParallel 源码目录 {repo}") from exc


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resource(name, *, directory=False, default=""):
    value = os.environ.get(name) or default
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} 需要有效的绝对路径")
    path = Path(value)
    valid = path.is_dir() if directory else path.is_file() and path.stat().st_size
    if not path.is_absolute() or not valid:
        raise ValueError(f"{name} 需要有效的绝对路径")
    return path.resolve()


def _run(argv, cwd, env, log, timeout):
    """Keep torchrun and all child ranks together, including on cancellation."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("单次任务超时必须为正数")
    with log.open("wb") as stream:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except BaseException as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise RuntimeError(f"作业超时，见 {log}") from exc
            raise
    if code:
        raise RuntimeError(f"作业退出码 {code}，见 {log}")


_CHECK = """
from pathlib import Path
import torch, torch_npu, hyper_parallel
from hyper_parallel.trainer.text_trainer import TextTrainer
from hyper_parallel.compile.compiler import GraphCompiler
from graph_rsi.backends.npu import worker
if not Path(hyper_parallel.__file__).resolve().is_relative_to(Path.cwd()):
    raise RuntimeError("HyperParallel loaded from a different checkout")
if torch.npu.device_count() != 8:
    raise RuntimeError("Expected eight allocated Ascend devices")
for rank in range(8):
    free, total = torch.npu.mem_get_info(rank)
    print(rank, torch.npu.get_device_name(rank), free, total, flush=True)
    if total <= 0 or free < 0.90 * total:
        raise RuntimeError(f"NPU {rank} has less than 90% free memory")
"""


class Ascend:
    """Bound one search to an immutable recipe, device assignment and input set."""

    def __init__(self, repo, out, contract):
        if not sys.platform.startswith("linux") or os.environ.get("LOCAL_RANK"):
            raise ValueError("请在已分配八卡的 Linux 作业内启动一次，不要外套 torchrun")
        self.repo, self.out = Path(repo).resolve(), Path(out).resolve()
        if self.out.is_relative_to(self.repo):
            raise ValueError("实验目录必须在 HyperParallel 源码树外")
        if (contract["world_size"], contract["tp_size"]) != (8, 2):
            raise ValueError("DSV4.1 样例仅适配八卡 TP2")
        self.steps, self.warmup = contract["steps"], contract["warmup"]
        if type(self.steps) is not int or type(self.warmup) is not int or not 0 <= self.warmup < self.steps:
            raise ValueError("预热步数必须非负且小于总步数")
        self.env = env = os.environ.copy()
        ids = env.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
        if len(ids) != 8 or not all(i.isascii() and i.isdecimal() for i in ids) or len(set(map(int, ids))) != 8:
            raise ValueError("ASCEND_RT_VISIBLE_DEVICES 必须包含已分配的 8 个不同设备")
        _check_source(self.repo)
        try:
            import yaml
            packages = {name: metadata.version(name) for name in ("torch", "torch-npu", "PyYAML")}
        except ImportError as exc:
            raise RuntimeError("真机环境需要安装 PyYAML、torch 和 torch-npu") from exc

        self.config = self.repo / CONFIG
        if not self.config.is_file():
            raise ValueError(f"缺少样例配置 {self.config}")
        model = _resource("MODEL_DIR", directory=True)
        self.tokenizer = _resource("TOKENIZER_DIR", directory=True)
        data = _resource("WIKITEXT_TRAIN_FILE")
        cfg = model / "config.json"
        if not cfg.is_file():
            raise ValueError("MODEL_DIR 缺少 config.json")
        model_cfg = json.loads(cfg.read_text(encoding="utf-8"))
        if not isinstance(model_cfg, dict):
            raise ValueError("无效的模型 config.json")
        assets = _resource("ENGRAM_ASSETS_FILE", default=model_cfg.get("v41_engram_assets_path"))
        original = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        self.overrides = {
            "model.pretrained_model_name_or_path": str(model),
            "dataset.model_assets.tokenizer.pretrained_model_name_or_path": str(self.tokenizer),
            "dataset.data_path": str(data),
            "model.config_overrides": {**original["model"]["config_overrides"],
                                       "v41_engram_assets_path": str(assets)},
        }
        self.files = {cfg, data, assets, self.config}
        self.stamps = self._stamps()
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", PYTHONUTF8="1", OMP_NUM_THREADS="1",
                   HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TASK_QUEUE_ENABLE="1",
                   HCCL_DETERMINISTIC="true", HCCL_OP_EXPANSION_MODE="HOST",
                   PYTHONPATH=os.pathsep.join(filter(None, [str(self.repo), str(ROOT), env.get("PYTHONPATH")])))
        env.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
        env.setdefault("HCCL_EXEC_TIMEOUT", "600")
        keys = ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_HOME_PATH", "PYTORCH_NPU_ALLOC_CONF",
                "HCCL_EXEC_TIMEOUT", "HCCL_DETERMINISTIC", "HCCL_OP_EXPANSION_MODE", "TASK_QUEUE_ENABLE",
                "TORCHINDUCTOR_NPU_BACKEND", "TORCH_NPU_LAZY_FUSION")
        self.identity = dict(backend="ascend", revision=REVISION, node=platform.node(),
                             python=platform.python_version(), packages=packages,
                             runtime={k: env.get(k) for k in keys}, tokenizer=str(self.tokenizer),
                             inputs={str(p): _digest(p) for p in self.stamps})

    def _stamps(self):
        try:
            paths = self.files | {p for p in self.tokenizer.iterdir() if p.is_file() and
                                  (p.suffix in {".json", ".txt", ".model", ".tiktoken", ".py"}
                                   or p.name.startswith("tokenizer"))}
            return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(paths)}
        except OSError as exc:
            raise RuntimeError("训练输入或配置文件不可用") from exc

    def check(self, timeout):
        self.out.mkdir(parents=True, exist_ok=True)
        _run([sys.executable, "-B", "-c", _CHECK], self.repo, self.env, self.out / "check.log", timeout)

    def execute(self, path, spec, timeout, profile=False):
        path = Path(path).resolve()
        _check_source(self.repo)
        if self._stamps() != self.stamps:
            raise ValueError("训练输入已改变，需要重新建立基线")
        # Only public CompileConfig fields are CLI options. Worker-only passes
        # are configured inside each rank before GraphCompiler.compile().
        options = {
            **self.overrides, "training.max_steps": self.warmup + 2 if profile else self.steps,
            "compile.enabled": True, "compile.use_joint_graph": True, "compile.dvm": False,
            **{f"compile.{key}": spec[key] for key in _COMPILE},
            "profiler.enable": profile,
        }
        if profile:
            options.update({
                "profiler.rank_ids": [0], "profiler.output_path": str(path),
                "profiler.start_step": self.warmup + 1, "profiler.stop_step": self.warmup + 2,
                "profiler.memory": False, "profiler.analysis.enable": True, "profiler.analysis.async_mode": False,
            })
        argv = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
                "--nproc_per_node=8", "--max_restarts=0", "--module", "graph_rsi.backends.npu.worker", str(self.config),
                *(f"--{k}={json.dumps(v, ensure_ascii=False, allow_nan=False)}" for k, v in options.items())]
        (path / "argv.json").write_text(json.dumps(argv, ensure_ascii=False, indent=2), encoding="utf-8")
        _run(argv, self.repo, dict(self.env, RSI_TRIAL_DIR=str(path)), path / "train.log", timeout)
