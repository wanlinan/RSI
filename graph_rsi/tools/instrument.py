"""Small stdio MCP tool surface for a single trusted local graph workload."""
from __future__ import annotations

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

from graph_rsi.backends.cpu import planner
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save


def tool(name, description, props, required=()):
    return dict(name=name, description=description, inputSchema=dict(
        type="object", properties=props, required=list(required), additionalProperties=False))


STR = {"type": "string"}
CONTEXT = {"context_id": STR}
FIELDS = (*source.CODE_FIELDS, *planner.FIELDS)
TOOLS = [
    tool("inspect", "Read status, profile and experience, or select an evidence view. Use trial_id for source/failure.",
         dict(view=dict(type="string", enum=["status", "workload", "seed", "source", "failure", "graph"]),
              trial_id=STR, offset=dict(type="integer", minimum=0))),
    tool("baseline", "Measure the fixed workload once. Never starts or chooses a candidate.", {}),
    tool("trial", "Submit one Agent proposal. seed uses the original file. new requires source defining rewrite(gm). "
         "Name must match [a-z][a-z0-9_]{2,48}. Explanation fields are single lines up to 600 characters.",
         dict(**CONTEXT, mode=dict(type="string", enum=["seed", "new"]), source=STR,
              **{k: STR for k in FIELDS}), ["context_id", "mode", *FIELDS]),
    tool("confirm", "Remeasure the frozen best without changing any code.", CONTEXT, ["context_id"]),
    tool("finish", "Seal this campaign with your own evidence-bound reflections. No more trials afterwards.",
         dict(**CONTEXT, reason=STR, lessons=dict(type="array", items=dict(type="object"))),
         ["context_id", "reason", "lessons"]),
]


def _command(args):
    # Keep stdout exclusively for JSON-RPC, including during native controller calls.
    from graph_rsi.main import cli
    with redirect_stdout(sys.stderr):
        if cli(["infra", *args]):
            raise RuntimeError("Experiment failed. Inspect status before continuing.")


def _summary(ctx):
    keys = ("next_action", "pending", "context_id", "target_confirmed", "target_speedup", "parent", "rules",
            "lessons", "attempts_left", "stop_reason", "seconds_left", "noise_fraction")
    info = {k: ctx[k] for k in keys}
    for key in ("profile", "imported_profile"):
        info[key] = (ctx[key] or {}).get("ops", [])[:20]
    info["history"] = [{k: t.get(k) for k in (
        "id", "kind", "decision", "failure", "detail", "pass_name", "pass_sha256", "paired_cpu",
        "observation", "mechanism", "parity", "memory", "edits")} for t in ctx["history"]]
    info["learning_complete"] = ctx["learning"].get("complete")
    return info


class Tools:
    """Expose fixed actions. Never schedule the next experiment here."""

    def __init__(self, out):
        self.out, self.run = out, out / "job"
        self.spec = load(out / "mission.json")
        self.common = ["--hp", self.spec["hp"], "--out", str(self.run)]

    def context(self):
        _command(["status", *self.common])
        return load(self.run / "graph_context.json")

    def read(self):
        return load(self.run / "graph_context.json")

    def call(self, name, args):
        schema = next((t["inputSchema"] for t in TOOLS if t["name"] == name), None)
        if not schema or not isinstance(args, dict) or set(args) - set(schema["properties"]) or not set(
                schema["required"]).issubset(args):
            raise ValueError("Unknown tool or unexpected fields")
        spec = self.spec
        if name == "inspect" and args.get("view") in ("workload", "seed"):
            view = args["view"]
            if not spec[view]:
                raise ValueError("No seed was supplied")
            return {"source": source.read(self.out / (view + ".py"), spec[view]).decode("utf-8-sig")}
        left = int(spec["deadline"] - time.time())
        if name == "inspect" and not self.run.exists():
            return dict(next_action="baseline", seconds_left=left, target_speedup=spec["target"],
                        max_trials=spec["trials"], workload=spec["workload"], seed_sha256=spec["seed"])
        if name not in ("inspect", "finish") and left <= 0:
            raise ValueError("No remaining experiment time")
        if name == "baseline":
            source.read(self.out / "workload.py", spec["workload"])
            _command(["init", *self.common, "--trust-python", "--workload-py", str(self.out / "workload.py"),
                      "--memory", spec["memory"], "--target-speedup", str(spec["target"]),
                      "--max-trials", str(spec["trials"]), "--budget-s", str(left),
                      *(["--prof", spec["prof"]] if spec["prof"] else [])])
            return _summary(self.read())
        ctx = self.context()
        if name == "inspect":
            view = args.get("view", "status")
            if view == "status":
                return dict(_summary(ctx), seed_sha256=spec["seed"])
            if view == "graph":
                n = args.get("offset", 0)
                if type(n) is not int or n < 0:
                    raise ValueError("Invalid offset")
                return dict(count=len(ctx["joint_graph"]), nodes=ctx["joint_graph"][n:n + 48])
            trial = next((t for t in ctx["history"] if t["id"] == args.get("trial_id")), None)
            if not trial or trial["kind"] != "candidate":
                raise ValueError("Need a candidate trial_id")
            if view == "source":
                path = Path(trial["workspace"]) / source.filename(len(trial["actions"]) - 1)
                return dict(source=source.read(path, trial["pass_sha256"]).decode("utf-8-sig"))
            if view == "failure" and trial["failure"]:
                return {k: trial[k] for k in ("failure", "detail", "memory", "observation", "mechanism")}
            raise ValueError("No such record")
        if ctx["pending"] or ctx["context_id"] != args["context_id"] or ctx["next_action"] == "closed":
            raise ValueError("Pending, stale or closed campaign. Inspect status.")
        if name == "confirm":
            if ctx["next_action"] != "confirm_best":
                raise ValueError("No confirmation due")
            _command(["step", *self.common, "--trust-python"])
            return _summary(self.read())
        folder = self.out / "requests" / uuid4().hex
        folder.mkdir(parents=True)
        if name == "finish":
            if not isinstance(args["lessons"], list) or not isinstance(args["reason"], str) or not args["reason"].strip():
                raise ValueError("Supply a reason and a lessons array")
            path = folder / "lessons.json"
            save(path, args["lessons"])
            save(folder / "stop.json", dict(reason=args["reason"], context_id=ctx["context_id"]))
            _command(["finalize", *self.common, "--lessons", str(path)])
            review = load(self.run / "rsi/review.json")
            return dict(_summary(self.read()), review=[{k: t.get(k) for k in ("id", "decision", "reason",
                                                                              "qualification")}
                                                      for t in review["lessons"]])
        if ctx["next_action"] != "write_pass":
            raise ValueError("Cannot submit a candidate at this time")
        if args["mode"] == "seed" and spec["seed"] and not args.get("source"):
            raw = source.read(self.out / "seed.py", spec["seed"])
        elif args["mode"] == "new" and isinstance(args.get("source"), str):
            raw = args["source"].encode("utf-8")
        else:
            raise ValueError("Use mode seed without source, or new with complete source")
        proposal = dict(context_id=ctx["context_id"], parent=ctx["parent"], **{k: args[k] for k in FIELDS})
        planner._candidate(ctx, proposal, raw)
        save(folder / "proposal.json", proposal)
        (folder / "rewrite.py").write_bytes(raw)
        _command(["step", *self.common, "--trust-python", "--proposal", str(folder / "proposal.json"),
                  "--pass-py", str(folder / "rewrite.py")])
        return _summary(self.read())

    def dispatch(self, method, params):
        if method == "initialize":
            return dict(protocolVersion=params["protocolVersion"], capabilities={"tools": {}},
                        serverInfo=dict(name="graph_rsi", version="1"))
        if method == "ping":
            return {}
        if method == "tools/list":
            return dict(tools=getattr(self, "catalog", TOOLS))
        if method != "tools/call":
            raise KeyError(method)
        name, args = params.get("name"), params.get("arguments", {})
        record = dict(time=time.time(), tool=name, view=args.get("view"), mode=args.get("mode"))
        try:
            result = self.call(name, args)
            if result.get("pending") and hasattr(self, "catalog"):
                record.update(pending=result["pending"], progress=result.get("progress"))
            elif result.get("history"):
                last = result["history"][-1]
                record.update(trial_id=last["id"], decision=last["decision"], failure=last["failure"])
            record.update(context_id=result.get("context_id"), next_action=result.get("next_action"))
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        except Exception as error:
            text = str(error)[:1500]
            record["error"] = text
        with (self.out / "tools.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        return dict(content=[dict(type="text", text=text)], isError="error" in record)


def serve(tools):
    for line in sys.stdin.buffer:
        msg = None
        try:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            result = tools.dispatch(msg["method"], msg.get("params", {}))
            response = {"result": result}
        except KeyError:
            response = dict(error=dict(code=-32601, message="Method not found"))
        except (ValueError, TypeError, AttributeError):
            response = dict(error=dict(code=-32600, message="Invalid request"))
        response.update(jsonrpc="2.0", id=msg.get("id") if isinstance(msg, dict) else None)
        sys.stdout.buffer.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] != "--trust-python":
        raise SystemExit("Specify the experiment directory and --trust-python")
    serve(Tools(Path(sys.argv[1]).resolve(strict=True)))
