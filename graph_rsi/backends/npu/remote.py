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

from graph_rsi.experiment.records import load, save
from graph_rsi.backends.npu.evidence import evidence
from graph_rsi.backends.npu.guard import check

HERE = Path(__file__).resolve().parents[3]
ROOT = HERE / "job"
RECIPE = HERE.parent


def _identity():
    from graph_rsi.backends.npu import experiment
    from graph_rsi.backends.npu.ascend import _digest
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
    return {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (HERE / "graph_rsi").rglob("*.py")}


def _screen_only(binding):
    flag = binding.get("screen_only", False)
    if type(flag) is not bool:
        raise ValueError("Invalid screening deployment flag")
    return flag


def _screen_request(binding, request):
    """Check before reserving a ticket and again inside the worker's device locks."""
    screening = _screen_only(binding)
    if not isinstance(request, dict) or screening != (request.get("stage") == "screen"):
        raise ValueError("Request stage does not match the deployment")
    if request.get("mode") == "affinity" and (
            not screening or request.get("members") != []
            or not isinstance(request.get("cpu_map"), list)
            or not isinstance(request.get("source"), str) or request["source"] != request.get("parent_source")
            or not isinstance(request.get("sha256"), str) or request["sha256"] != request.get("parent_sha256")):
        raise ValueError("Affinity diagnostics require the unchanged screening parent")
    return screening


def _execute(ticket):
    if (ticket / "result.json").exists():
        return
    request = load(ticket / "request.json")
    try:
        # Wait without owning NPU locks. A race after readiness still fails
        # closed in npu_job immediately before each individual launch.
        wait = request.get("wait_devices_s", 0)
        if type(wait) is not int or not 0 <= wait <= 86400:
            raise ValueError("Invalid idle timeout")
        if wait:
            until = min(time.time() + wait, request["deadline"])
            ROOT.mkdir(exist_ok=True)
            while time.time() < until:
                try:
                    check()
                    break
                except RuntimeError:
                    save(ticket / "queue.json", {"stage": "waiting_for_devices", "until": until})
                    time.sleep(min(25, max(0, until - time.time())))
            else:
                save(ticket / "result.json", dict(decision="blocked", metrics=dict(reason="devices_busy")))
                return
            (ticket / "queue.json").unlink(missing_ok=True)
        with ExitStack() as stack:
            # All trusted recipes in this container share these advisory device locks.
            for number in sorted(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))):
                fd = os.open(f"/tmp/graph-rsi-die-{number}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                stack.callback(os.close, fd)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = load(HERE / "binding.json")
            screening = _screen_request(state, request)
            if state["sources"] != _seal() or _identity() != state["identity"]:
                raise ValueError("changed experiment")

            def checkpoint(measured):
                # Only a measurement made in the unchanged, locked environment
                # may be recovered after an interrupted diagnostic capture.
                if state["sources"] != _seal() or _identity() != state["identity"]:
                    raise ValueError("changed experiment")
                save(ticket / "measurement.json", measured)

            if screening:
                from graph_rsi.backends.npu import screen_worker
                try:
                    check()
                except RuntimeError:
                    result = dict(decision="blocked", metrics=dict(reason="devices_busy"))
                else:
                    decisions = (("diagnostic", "inconclusive") if request.get("mode") == "affinity" else
                                 ("promising", "screened_out", "inconclusive"))
                    result = screen_worker.run(ROOT, RECIPE, request)
                    if result.get("decision") not in decisions or not isinstance(result.get("metrics"), dict):
                        raise ValueError("Invalid screening receipt")
            else:
                from graph_rsi.backends.npu.job import run
                result = run(ROOT, RECIPE, request, checkpoint=checkpoint)
            if (state["sources"] != _seal() or _identity() != state["identity"]
                    or state != load(HERE / "binding.json")):
                result = dict(decision="blocked", metrics=dict(reason="environment_changed"))
    except BlockingIOError:
        result = dict(decision="blocked", metrics=dict(reason="devices_locked"))
    except Exception as exc:
        result = dict(decision="blocked", metrics=dict(reason="remote_error", error=type(exc).__name__))
    save(ticket / "result.json", result)


def rpc(data):
    action = data["action"]
    if action == "init":
        screening = _screen_only(data)
        # Analysis may run while devices are occupied. Every launch still checks
        # npu-smi under the per-device locks, including every ABBA member.
        if not data.get("defer_idle"):
            check()
        binding = dict(identity=_identity(), sources=_seal())
        if screening:
            binding["screen_only"] = True
        if (HERE / "binding.json").exists() or binding["sources"] != data["sources"]:
            raise ValueError("The deployment changed")
        save(HERE / "binding.json", binding)
        return binding["identity"]
    if action not in ("start", "poll") and _screen_only(load(HERE / "binding.json")):
        raise ValueError("Screening deployments only support screen tickets")
    if action in ("inspect", "analyze", "replay", "window_index"):
        home = HERE
        diagnostic = data.get("candidate_profile", False)
        if type(diagnostic) is not bool or (diagnostic and (
                action != "analyze" or data["stage"] != "profile-pass" or "archive" in data)):
            raise ValueError("Expected current diagnostic profile")
        if "archive" in data:
            if not re.fullmatch("[a-f0-9]{32}", data["archive"]):
                raise ValueError("Invalid profile run")
            home = RECIPE / ("lead-" + data["archive"])
            if home.resolve() != home:
                raise ValueError("Different profiling environment")
            old = load(home / "binding.json")
            if _screen_only(old) or old["identity"] != load(HERE / "binding.json")["identity"]:
                raise ValueError("Different profiling environment")
        root = home / "job"
        if data["stage"] not in ("profile", "profile-pass"):
            raise ValueError("Expected profile evidence")
        winner = data.get("winner", "")
        if winner:
            if data["stage"] != "profile-pass" or not re.fullmatch(r"[0-9a-f]{64}", winner):
                raise ValueError("Invalid profile digest")
            from graph_rsi.experiment import source
            source.read(root / "passes" / (winner + ".py"), winner)
            root = root / ("candidate-profiles" if diagnostic else "profiles") / winner
        elif data["stage"] == "profile-pass" and ("archive" in data or action != "inspect"):
            raise ValueError("Missing profile digest")
        folder = root / data["stage"]
        if folder.resolve() != folder:
            raise ValueError("Invalid profile location")
        if action == "window_index":
            from graph_rsi.tools.graph.window_index import build
            return build(folder, include_capabilities=False) if data.get("autonomous") else build(folder)
        if action == "replay":
            from graph_rsi.tools.profiler.replay import replay
            from contextlib import redirect_stdout
            with redirect_stdout(sys.stderr):
                options = {"target": data["target_node"]} if data.get("target_node") else {}
                return replay(folder, data["source"].encode("utf8"), **options)
        if action == "analyze":
            from graph_rsi.tools.profiler.analysis import build
            return dict(report=build(folder), metrics=evidence(root, data["stage"], "profile"))
        return evidence(root, data["stage"], data["view"], data["offset"], data["query"])
    if action == "hp_source":
        from graph_rsi.tools import hp_reader
        state = load(HERE / "binding.json")
        if state["sources"] != _seal():
            raise ValueError("Changed deployment")
        hp = Path(os.environ["HP_ROOT"])
        revision = state["identity"]["hp"]
        if "requests" in data:
            if set(data) != {"action", "requests"}:
                raise ValueError("Unexpected source arguments")
            return dict(results=hp_reader.batch(hp, revision, data["requests"]))
        return hp_reader.browse(hp, revision, **{k: v for k, v in data.items() if k != "action"})
    if action == "model":
        path = Path(os.environ["HP_ROOT"]) / "hyper_parallel/components/ops/impl/dsa_indexer_kl.py"
        return {"module": "dsa_indexer_kl", "lines": path.read_text(encoding="utf8").splitlines()[160:225]}
    if not re.fullmatch("[a-f0-9]{32}", data["token"]):
        raise ValueError("Invalid request id")
    ticket = HERE / "tickets" / data["token"]
    if action == "start":
        _screen_request(load(HERE / "binding.json"), data["request"])
        ticket.mkdir(parents=True, exist_ok=False)
        save(ticket / "request.json", data["request"])
        with (ticket / "worker.log").open("xb") as log:
            worker = subprocess.Popen([sys.executable, "-B", "-m", "graph_rsi.backends.npu.remote", ticket.name],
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
        try:
            queued = load(ticket / "queue.json")
        except FileNotFoundError:
            queued = None
        owner = ticket / "owner.json"
        if not owner.exists() and time.time() - ticket.stat().st_mtime > 90:
            return dict(result=dict(decision="blocked", metrics=dict(reason="unknown_owner")))
        if owner.exists() and not Path(f"/proc/{load(owner)['pid']}").exists() and not result.exists():
            checkpoint = ticket / "measurement.json"
            if checkpoint.is_file() and not checkpoint.is_symlink():
                state, request = load(HERE / "binding.json"), load(ticket / "request.json")
                if (not _screen_only(state) and request.get("profile_candidate") is True and request["stage"] == "preflight"
                        and state["sources"] == _seal() and _identity() == state["identity"]):
                    from graph_rsi.experiment import source
                    digest = request["sha256"]
                    if not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise ValueError("Invalid measured digest")
                    source.read(ROOT / "passes" / (digest + ".py"), digest)
                    measured = load(checkpoint)
                    measured["metrics"]["candidate_profile"] = dict(
                        available=False, reason="profile_worker_exited", sha256=digest,
                        parent_sha256=request.get("parent_sha256", ""),
                        profile_memory=request.get("candidate_memory", False))
                    return dict(result=measured)
            return dict(result=dict(decision="blocked", metrics=dict(reason="worker_exited")))
        return dict(pending=True, progress=queued or (load(progress) if progress.exists() else {}))
    raise ValueError("Unknown operation")


def main():
    if len(sys.argv) == 2:
        _execute(HERE / "tickets" / sys.argv[1])
    else:
        print(json.dumps(rpc(json.load(sys.stdin)), allow_nan=False))


if __name__ == "__main__":
    main()
