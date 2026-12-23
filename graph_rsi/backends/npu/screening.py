"""Disposable three-layer screens. No writes to the training ledger, bank or original job."""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from uuid import uuid4

from graph_rsi.backends.npu import transport
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.source import sha
from graph_rsi.tools.graph.chain import pack


def _root(out):
    root = out / "screens"
    if root.is_symlink():
        raise ValueError("Invalid screen directory")
    if (root / "three-layer").is_symlink():
        raise ValueError("Invalid screen partition")
    return root / "three-layer"


def _device(out, spec):
    root = _root(out)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / "deployment.json"
    original = spec["device"]
    if original.get("executor") != "local" or not spec.get("continuous"):
        raise ValueError("Only the local continuous NPU controller can run a screen")
    if path.is_symlink():
        raise ValueError("Invalid screen deployment")
    if not path.exists():
        device = transport.bind(original["recipe"], original["devices"], original["host"], original["container"],
                                defer_idle=True, executor="local", screen_only=True)
        save(path, device)
    device = load(path)
    if (device["run"] == original["run"] or
            any(device[k] != original[k] for k in ("recipe", "devices", "host", "container", "executor", "identity"))):
        raise ValueError("Screen must use the same immutable inputs in a different deployment")
    binding = load(Path(transport._validate(device)) / "binding.json")
    if binding.get("screen_only") is not True or binding["identity"] != original["identity"]:
        raise ValueError("Expected an isolated screen deployment")
    return device


def _hash(obj):
    return sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def _finish(out, spec, device, record):
    """Poll the saved ticket, even on recovery. Never replay a lost start response."""
    while True:
        reply = transport.rpc(device, "poll", token=record["token"])
        if reply.get("missing"):
            raise RuntimeError("Missing screen ticket. Inspect the original job before resuming.")
        if "result" in reply:
            break
        if not reply.get("pending") or time.time() > spec["deadline"] + 90:
            raise RuntimeError("Unresolved screen ticket")
        time.sleep(5)
    path = Path(transport._validate(device)) / "tickets" / record["token"]
    if (record["run"] != device["run"] or _hash(load(path / "request.json")) != record["request_sha256"]):
        raise ValueError("Changed screen ticket")
    result = reply["result"]
    if result["decision"] != "blocked" and result != load(path / "result.json"):
        raise ValueError("Changed screen result")
    receipt = dict(record, result=result, finished=time.time())
    save(_root(out) / (record["token"] + ".json"), receipt)
    (_root(out) / "active.json").unlink()
    return receipt


def recent(out, spec, parent):
    """Recover an outstanding screen at a research boundary, not as a formal trial."""
    root = _root(out)
    if not root.exists():
        return []
    if (root / "active.json").exists():
        _finish(out, spec, _device(out, spec), load(root / "active.json"))
    records = [load(f) for f in root.glob("?" * 32 + ".json")]
    return sorted((r for r in records if r["parent"] == parent), key=lambda r: r["finished"])


def run(out, spec, parent, candidate, members, direction, *, cpu_map=None):
    """Caller holds the continuous session lock and has already waited for idle devices."""
    if not parent or not candidate or spec["deadline"] <= time.time():
        raise ValueError("Missing measured parent or expired experiment")
    mode = "affinity" if cpu_map is not None else "pass"
    if mode == "affinity" and (candidate != parent or members):
        raise ValueError("CPU diagnostics cannot introduce a new Pass")
    parent_id, digest = sha(parent), sha(candidate)
    history = recent(out, spec, parent_id)
    for record in reversed(history):
        if record["candidate"] == digest and record["mode"] == mode and record["members"] == members:
            if record["result"]["decision"] != "blocked":
                # A prior positive screen is reusable only with its original sealed receipt.
                device = _device(out, spec)
                ticket = Path(transport._validate(device)) / "tickets" / record["token"]
                original = load(ticket / "request.json")
                if (record["run"] != device["run"] or _hash(original) != record["request_sha256"]
                        or original["sha256"] != digest or original["parent_sha256"] != parent_id
                        or original["members"] != members or original.get("cpu_map") != cpu_map
                        or record["result"] != load(ticket / "result.json")):
                    raise ValueError("Stale screening record")
                return record
    device = _device(out, spec)
    token = uuid4().hex
    request = dict(stage="screen", deadline=spec["deadline"], wait_devices_s=spec.get("wait_devices_s", 0),
                   parent_sha256=parent_id, sha256=digest, parent_source=parent.decode(), source=candidate.decode(),
                   members=members)
    if cpu_map is not None:
        request.update(mode="affinity", cpu_map=cpu_map)
    row = dict(token=token, run=device["run"], mode=mode, parent=parent_id, candidate=digest,
               direction=direction, members=members, started=time.time(), formal_trial=False,
               request_sha256=_hash(request))
    save(_root(out) / "active.json", row)
    try:
        transport.rpc(device, "start", token=token, request=request)
    except transport.Disconnected:
        pass
    return _finish(out, spec, device, row)


def summary(r):
    return {k: r[k] for k in ("mode", "candidate", "parent", "direction", "formal_trial", "result")}


def positive(result):
    m = result["metrics"]
    values = [m.get(k) for k in ("gain", "parent_ms", "step_ms")]
    return (result["decision"] == "promising"
            and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values)
            and m.get("verified_ranks") == 8 and m.get("reason") == "positive_gain"
            and isinstance(m.get("max_error"), dict) and isinstance(m.get("memory"), dict)
            and values[2] < values[1] and math.isclose(values[0], 1 - values[2] / values[1], abs_tol=1e-8))


def screen(loop, status, author, group, chain):
    """Called only after independent approval and full-graph coverage checks."""
    ctx = loop.call("inspect", {})
    if (ctx["next_action"] != "trial" or ctx["context_id"] != status["context_id"]
            or ctx["best_sha256"] != status["analysis_parent"]):
        raise ValueError("Changed parent before screen")
    layers = loop.parent_layers(status)
    parent, proposal = pack(layers), pack([*layers, author["source"]])
    if sha(parent) != status["analysis_parent"] or sha(proposal) != chain:
        raise ValueError("Changed reviewed chain")
    record = run(loop.out, loop.spec, parent, proposal, (group or {}).get("targets", []), author["direction"])
    note = summary(record)
    loop.log.setdefault("screens", []).append(note)
    loop.team.live.screen = note
    return positive(record["result"])
