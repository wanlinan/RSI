"""Read-only Codex tools scoped to one controller decision. No device submission tools."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from graph_rsi.agents import lead_prof, lead_raw
from graph_rsi.agents.client import python_env
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.session import DeviceTools
from graph_rsi.tools import research
from graph_rsi.tools.graph import window_index
from graph_rsi.tools.instrument import STR, serve, tool


SERVER = "rsi_evidence"
LIMIT = 16


def catalog(out, trial_id, source):
    items = lead_prof.catalog(trial_id=trial_id) + lead_raw.catalog(out, trial_id)
    if source:
        items.append(tool("hp_source", "Read training HyperParallel sources. Up to three batches. "
                          "requests is a JSON array string of 1..6 objects with operation (tree/search/read/fx), "
                          "path (hyper_parallel/...; omit for fx), query ('' for read/tree), offset (zero-based), "
                          "limit (1..120, fx up to 30). Cite a read line, not a search hit.",
                          dict(requests=STR), ["requests"]))
    return items


def configure(cmd, folder, out, view):
    """Only the broker gets the campaign path and the optional candidate binding."""
    trial = view.get("trial_id")
    source = view["task"] == "propose" and view["autonomous"]
    status = DeviceTools(out).call("inspect", {})
    if view.get("profile_id") and view["profile_id"] != status.get("analysis_id"):
        raise ValueError("Profile changed since the decision was requested")
    names = [item["name"] for item in catalog(out, trial, source)]
    config = folder / "binding.json"
    save(config, dict(out=str(out), trial_id=trial, source=source, context=status["context_id"]))
    options = dict(command=sys.executable, cwd=str(Path(__file__).resolve().parents[2]),
                   args=["-B", "-E", "-s", "-m", __name__, str(config)], required=True,
                   tool_timeout_sec=180, enabled_tools=names, default_tools_approval_mode="approve")
    # A standalone libpython installation in the training container needs its own library directory.
    env = python_env()
    if "TMPDIR" in os.environ:
        env["TMPDIR"] = os.environ["TMPDIR"]
    options.update({"env." + name: value for name, value in env.items()})
    for key, value in options.items():
        cmd.extend(["-c", f"mcp_servers.{SERVER}.{key}={json.dumps(value, ensure_ascii=False)}"])
    return names


class Evidence:
    def __init__(self, config):
        binding = load(config)
        self.context = binding["context"]
        self.out = Path(binding["out"])
        self.trial = binding["trial_id"]
        self.tools = DeviceTools(self.out)
        self.catalog = catalog(self.out, self.trial, binding["source"])
        self.log = config.with_name("queries.json")
        self.rows = load(self.log) if self.log.exists() else []

    def call(self, name, args):
        if len(self.rows) >= LIMIT or name not in {t["name"] for t in self.catalog}:
            raise ValueError("Tool unavailable or query limit reached")
        status = self.tools.call("inspect", {})
        if status["context_id"] != self.context or status["next_action"] in ("wait", "closed", "finish"):
            raise ValueError("Expired evidence context")
        if name == "hp_source":
            if (not isinstance(args, dict) or set(args) != {"requests"}
                    or sum(row["tool"] == name for row in self.rows) >= research.MAX_ROUNDS):
                raise ValueError("Invalid source batch or source limit reached")
            requests = research.query_batch(args["requests"])
            index = window_index.fetch(self.out, status)
            result = dict(requests=requests, pages=research.execute(self.tools, index, requests))
        elif name.startswith("prof_csv_"):
            result = lead_raw.query(self.out, name, args, trial_id=self.trial)
        else:
            result = lead_prof.query(self.tools.call, name, args, trial_id=self.trial)
        self.rows.append(dict(tool=name, arguments=args, result=result))
        save(self.log, self.rows)
        return result

    def dispatch(self, method, params):
        if method == "initialize":
            return dict(protocolVersion=params["protocolVersion"], capabilities={"tools": {}},
                        serverInfo=dict(name=SERVER, version="1"))
        if method == "ping":
            return {}
        if method == "tools/list":
            return dict(tools=self.catalog)
        if method != "tools/call":
            raise KeyError(method)
        try:
            result = self.call(params["name"], params.get("arguments", {}))
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError, RecursionError):
            return dict(isError=True, content=[dict(type="text", text="查询参数、可用证据、上下文或次数不符合约束。")])
        return dict(isError=False, content=[dict(type="text", text=text)])


if __name__ == "__main__":
    serve(Evidence(Path(sys.argv[1])))
