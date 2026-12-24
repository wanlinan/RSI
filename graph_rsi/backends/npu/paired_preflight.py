"""Controller-owned A1 / B / A2 for local continuous trials with a measured parent.

Executed as a script in the original deployment. All training, signatures, checks,
the B verdict and the subsequent diagnostic capture use its sealed Python package.
One durable ticket per B, even across a controller restart. Only A roots are new.
"""
import json
import os
import re
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from graph_rsi.experiment import records
from graph_rsi.experiment.records import load, save


def eligible(request):
    # An explicit empty digest denotes the measured, unmodified graph.
    parent = request.get("parent_sha256")
    return (request.get("stage") == "preflight" and request.get("profile_candidate") is True
            and not request.get("restore") and "min_gain" in request
            and isinstance(parent, str) and (not parent or bool(re.fullmatch("[a-f0-9]{64}", parent))))


def contrast(a1, b, a2, history, threshold):
    """A same-window estimate, never a replacement verdict or an ABBA leg."""
    import math
    if not all(type(x) in (int, float) and math.isfinite(x) and x > 0
               for x in (a1, b, a2, history, threshold)):
        raise ValueError("Invalid measurement")
    mid = median([a1, a2])
    spread = abs(a2 - a1) / min(a1, a2)
    return dict(available=True, a1_ms=a1, b_ms=b, a2_ms=a2, midpoint_ms=mid,
                historical_ms=history, shift_ms=mid - history, drift=spread,
                gain=(mid - b) / mid, versus_a1=(a1 - b) / a1, versus_a2=(a2 - b) / a2,
                uncertain=spread >= threshold or min(a1, a2) <= b <= max(a1, a2))


class _BusyParent(ValueError):
    """The last device check failed before this control could start."""


def _parent(root, recipe, request, directory):
    from graph_rsi.backends.npu import experiment, job, verify
    from graph_rsi.experiment.judge import evaluate
    digest, config = request["parent_sha256"], request["config_sha256"]
    control = dict(stage="baseline", config_sha256=config, deadline=request["deadline"],
                   timeout=request["timeout"], min_gain=request["min_gain"])
    relative = Path("baseline")
    verdicts = ("ok",)
    directory.mkdir()
    if digest:
        # A resumed job may still load the previous sealed package.
        read_source = records.read_source if hasattr(records, "read_source") else experiment.source.read
        raw = read_source(root / "passes" / (digest + ".py"), digest)
        control.update(stage="preflight", restore=True, candidate=raw.decode(), sha256=digest, parent_sha256="")
        relative = Path("preflight") / digest
        verdicts = ("keep", "discard")
        (directory / "baseline").symlink_to(root / "baseline", target_is_directory=True)
    # Original controls write their own baseline. Never mount the historical one writable.
    prior = experiment.records(root / relative, config)
    if digest:
        experiment.check_pass(prior, digest)
    outcome = job.run(directory, recipe, control)
    save(directory / "result.json", outcome)
    if outcome["decision"] == "blocked" and outcome["metrics"].get("reason") == "devices_busy":
        raise _BusyParent("Parent devices busy")
    if outcome["decision"] not in verdicts or not outcome["metrics"].get("step_ms"):
        raise ValueError("Parent measurement unavailable")
    rows = experiment.records(directory / relative, config)
    if digest:
        experiment.check_pass(rows, digest)
    for old, new in zip(prior, rows, strict=True):
        left, right = old["audit"], new["audit"]
        if digest:
            left, right = left["python"], right["python"]
        keys = ("before", "after") if digest else ("before", "after", "hp_contract")
        if any(left[key] != right[key] for key in keys) or left.get("hp") != right.get("hp"):
            raise ValueError("Parent graph changed")
    measured = evaluate(rows, experiment.baseline(), verify.CONTRACT, prior)
    historical = evaluate(prior, experiment.baseline(), verify.CONTRACT)
    return measured["step_ms"], historical["step_ms"]


def _ready(ticket, request, label):
    from graph_rsi.backends.npu.remote import check
    # Initial quiet period was checked by the controller. Recheck at every launch.
    queued = False
    while time.time() < request["deadline"]:
        try:
            check()
        except RuntimeError:
            queued = True
            save(ticket / "queue.json", dict(stage="waiting_for_devices", variant=label))
            time.sleep(min(15, max(0, request["deadline"] - time.time())))
        else:
            (ticket / "queue.json").unlink(missing_ok=True)
            return queued
    (ticket / "queue.json").unlink(missing_ok=True)
    raise TimeoutError("Device deadline")


def run_window(ticket, root, recipe, request, verify_binding, launch, control=_parent, ready=_ready):
    """The sealed job invokes checkpoint after measuring B and before taking any Prof."""
    if not eligible(request):
        raise ValueError("Not a measured-parent preflight")
    parent = request["parent_sha256"]
    note = dict(diagnostic_only=True, parent_sha256=parent, candidate_sha256=request["sha256"],
                available=False, stages={})
    # Never spend the confirmation allowance or the next launch on an auxiliary run.
    auxiliary = dict(request, deadline=request["deadline"] - 1200)
    latest_start = auxiliary["deadline"] - request["timeout"]
    note["queued_before"] = []

    def announce(label):
        note["stages"][label] = dict(start=time.time())
        save(ticket / "window.json", note)
        save(root / "progress.json", dict(stage="contemporary_parent", variant=label))

    def arm(label):
        if time.time() >= latest_start:
            note["reason"] = "insufficient_time"
            return None
        try:
            if ready(ticket, dict(request, deadline=latest_start), label):
                note["queued_before"].append(label)
        except TimeoutError:
            note["queued_before"].append(label)
            note["reason"] = label + "_queue_timeout"
            return None
        verify_binding()
        if time.time() >= latest_start:
            note["reason"] = "insufficient_time"
            return None
        announce(label)
        try:
            value, history = control(root, recipe, auxiliary, ticket / label)
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            note.update(reason=label + "_unavailable", error=type(exc).__name__)
            if isinstance(exc, _BusyParent):
                note["busy_parent"] = label
            return None
        finally:
            note["stages"][label]["end"] = time.time()
        note["stages"][label]["step_ms"] = value
        return value, history

    first = arm("A1")
    if ready(ticket, request, "B"):
        note["queued_before"].append("B")
    verify_binding()
    announce("B")

    def checkpoint(result):
        verify_binding()
        note["stages"]["B"]["end"] = time.time()
        save(ticket / "measurement.json", result)
        m = result["metrics"]
        if first and m.get("step_ms") and m.get("parent_sha256") == parent:
            last = arm("A2")
            if last:
                if first[1] != last[1]:
                    raise ValueError("Historical control changed")
                note.update(contrast(first[0], m["step_ms"], last[0], first[1], request["min_gain"]))
                stages = note["stages"]
                note["gaps_s"] = [stages[right]["start"] - stages[left]["end"]
                                  for left, right in (("A1", "B"), ("B", "A2"))]
                # A wait before A1 is outside the comparison. Never trust an
                # interrupted bracket, even when the two parent medians agree.
                if (set(note["queued_before"]) & {"B", "A2"}
                        or any(not 0 <= gap < request["timeout"] for gap in note["gaps_s"])):
                    note.update(uncertain=True, interrupted=True)
        verify_binding()
        m["contemporary_parent"] = note
        save(ticket / "window.json", note)
        save(ticket / "measurement.json", result)

    result = launch(root, recipe, request, checkpoint=checkpoint)
    verify_binding()
    if "contemporary_parent" not in result["metrics"]:
        note.setdefault("reason", "no_matched_window")
        save(ticket / "window.json", note)
        result["metrics"]["contemporary_parent"] = note
    return result


def execute(ticket):
    import fcntl

    from graph_rsi.backends.npu import job, remote
    try:
        request = load(ticket / "request.json")
        state = load(remote.HERE / "binding.json")
        def verify_binding():
            if (state.get("screen_only") or state != load(remote.HERE / "binding.json")
                    or state["sources"] != remote._seal() or remote._identity() != state["identity"]
                    or request["config_sha256"] != state["identity"]["resources"][0]):
                raise ValueError("Deployment changed")
        _ready(ticket, request, "A1")
        with ExitStack() as stack:
            devices = sorted(map(int, os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))
            if len(set(devices)) != 8 or len(devices) != 8:
                raise ValueError("Eight devices required")
            for number in devices:
                fd = os.open(f"/tmp/graph-rsi-die-{number}.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                stack.callback(os.close, fd)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify_binding()
            result = run_window(ticket, remote.ROOT, remote.RECIPE, request, verify_binding, job.run)
    except BlockingIOError:
        result = dict(decision="blocked", metrics=dict(reason="devices_locked"))
    except Exception as exc:
        traceback.print_exc()
        result = dict(decision="blocked", metrics=dict(reason="window_error", error=type(exc).__name__))
    save(ticket / "result.json", result)


def start(data):
    from graph_rsi.backends.npu import remote
    token, req = data["token"], data["request"]
    if (remote.HERE != Path.cwd() or not re.fullmatch("[a-f0-9]{32}", token)
            or data["action"] != "start" or not eligible(req)
            or not re.fullmatch("[a-f0-9]{64}", req["sha256"])
            or load(remote.HERE / "binding.json").get("screen_only")):
        raise ValueError("Invalid comparison ticket")
    ticket = remote.HERE / "tickets" / token
    ticket.mkdir(parents=True, exist_ok=False)
    save(ticket / "request.json", req)
    with (ticket / "worker.log").open("xb") as log:
        worker = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), token],
                                  cwd=remote.HERE, start_new_session=True, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT)
    save(ticket / "owner.json", dict(pid=worker.pid))
    return dict(started=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(json.dumps(start(json.load(sys.stdin))))
    elif len(sys.argv) == 2 and re.fullmatch("[0-9a-f]{32}", sys.argv[1]):
        from graph_rsi.backends.npu import remote
        execute(remote.HERE / "tickets" / sys.argv[1])
    else:
        raise SystemExit("Invalid ticket")
