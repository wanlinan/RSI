"""Fixed operations in a private DSV4.1 job directory."""
from contextlib import ExitStack
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .loop import load, save
from .npu_evidence import evidence
from .npu_guard import check

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE / "job"
RECIPE = HERE.parent


def _identity():
    from examples.hyperinfrarsi.dsv41 import experiment
    from graph_rsi.ascend import _digest
    import yaml
    experiment.environment(Path(os.environ["HP_ROOT"]))
    cfg = RECIPE / "config.yaml"
    settings = yaml.safe_load(cfg.read_bytes())
    experiment.recipe(settings)
    ds = settings["dataset"]
    tok = Path(ds["model_assets"]["tokenizer"]["pretrained_model_name_or_path"])
    model = settings["model"]
    files = [cfg, RECIPE / "env.sh", Path(model["config_path"]) / "config.json",
             Path(model["engram_assets_path"]), Path(ds["data_path"]), tok / "tokenizer.json",
             tok / "tokenizer_config.json"]
    versions = {k: metadata.version(k) for k in ("torch", "torch-npu", "transformers", "torchdata")}
    return dict(hp=experiment.REVISION, devices=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                versions=versions, resources=[_digest(path) for path in files])


def _seal():
    return {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("graph_rsi", "examples") for p in (HERE / folder).rglob("*.py")}


def _execute(ticket):
    from .npu_job import run
    request = load(ticket / "request.json")
    try:
        with ExitStack() as stack:
            # All trusted recipes in this container share these advisory device locks.
            for number in sorted(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))):
                fd = os.open(f"/tmp/graph-rsi-die-{number}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                stack.callback(os.close, fd)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = load(HERE / "binding.json")
            if state["sources"] != _seal() or _identity() != state["identity"]:
                raise ValueError("changed experiment")
            result = run(ROOT, RECIPE, request)
            if state["sources"] != _seal() or _identity() != state["identity"]:
                result = dict(decision="blocked", metrics=dict(reason="environment_changed"))
    except BlockingIOError:
        result = dict(decision="blocked", metrics=dict(reason="devices_locked"))
    except Exception as exc:
        result = dict(decision="blocked", metrics=dict(reason="remote_error", error=type(exc).__name__))
    save(ticket / "result.json", result)


def rpc(data):
    action = data["action"]
    if action == "init":
        check()
        binding = dict(identity=_identity(), sources=_seal())
        if (HERE / "binding.json").exists() or binding["sources"] != data["sources"]:
            raise ValueError("The deployment changed")
        save(HERE / "binding.json", binding)
        return binding["identity"]
    if action == "inspect":
        root = ROOT
        if data.get("winner"):
            if data["stage"] != "profile-pass" or not re.fullmatch(r"[0-9a-f]{64}", data["winner"]):
                raise ValueError("Invalid profile digest")
            root = ROOT / "profiles" / data["winner"]
        return evidence(root, data["stage"], data["view"], data["offset"], data["query"])
    if action == "model":
        path = Path(os.environ["HP_ROOT"]) / "hyper_parallel/components/ops/impl/dsa_indexer_kl.py"
        return {"module": "dsa_indexer_kl", "lines": path.read_text(encoding="utf8").splitlines()[160:225]}
    if not re.fullmatch("[a-f0-9]{32}", data["token"]):
        raise ValueError("Invalid request id")
    ticket = HERE / "tickets" / data["token"]
    if action == "start":
        ticket.mkdir(parents=True, exist_ok=False)
        save(ticket / "request.json", data["request"])
        with (ticket / "worker.log").open("xb") as log:
            worker = subprocess.Popen([sys.executable, "-B", "-m", "graph_rsi.npu_remote", ticket.name],
                                      cwd=HERE, start_new_session=True, stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT)
        save(ticket / "owner.json", dict(pid=worker.pid))
        return {"started": True}
    if action == "poll":
        result = ticket / "result.json"
        if not ticket.is_dir():
            return {"missing": True}
        if result.exists():
            return dict(result=load(result))
        progress = ROOT / "progress.json"
        owner = ticket / "owner.json"
        if not owner.exists() and time.time() - ticket.stat().st_mtime > 90:
            return dict(result=dict(decision="blocked", metrics=dict(reason="unknown_owner")))
        if owner.exists() and not Path(f"/proc/{load(owner)['pid']}").exists() and not result.exists():
            return dict(result=dict(decision="blocked", metrics=dict(reason="worker_exited")))
        return dict(pending=True, progress=load(progress) if progress.exists() else {})
    raise ValueError("Unknown operation")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        _execute(HERE / "tickets" / sys.argv[1])
    else:
        print(json.dumps(rpc(json.load(sys.stdin)), allow_nan=False))
