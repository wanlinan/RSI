"""Codex optimizer MCP adapters for read-only stdio evidence and the campaign's loopback server."""
from __future__ import annotations

import json
import os
import secrets
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from graph_rsi.agents import lead_prof
from graph_rsi.agents.client import encode, python_env
from graph_rsi.agents.server import VERSION
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.session import DeviceTools
from graph_rsi.tools import research
from graph_rsi.tools.graph import window_index
from graph_rsi.tools.instrument import STR, serve, tool

SERVER = "rsi_evidence"
LIMIT = 16
LAB = "rsi_lab"
TOKEN = "RSI_SESSION_TOKEN"


def _settings(cmd, server, **options):
    options.update(required=True, default_tools_approval_mode="approve", tool_timeout_sec=180)
    for key, value in options.items():
        cmd.extend(["-c", f"mcp_servers.{server}.{key}={encode(value)}"])


def configure_live(cmd, url):
    _settings(cmd, LAB, url=url, bearer_token_env_var=TOKEN)


def _dispatch(method, params, server, tools, call):
    if method == "initialize":
        version = params["protocolVersion"] if server == SERVER else params.get("protocolVersion", VERSION)
        return dict(protocolVersion=version, capabilities={"tools": {}}, serverInfo=dict(name=server, version="1"))
    if method == "ping":
        return {}
    if method == "tools/list":
        return dict(tools=tools)
    if method != "tools/call":
        raise KeyError(method)
    try:
        text = encode(call(params["name"], params.get("arguments", {})))
    except (ValueError, TypeError, KeyError, AttributeError, OSError, RuntimeError,
            RecursionError, OverflowError, SyntaxError) as exc:
        # Never expose paths or implementation exceptions through the isolated evidence broker.
        reason = "查询参数、可用证据、上下文或次数不符合约束。"
        if server == LAB:
            reason = str(exc)[:360] if isinstance(exc, ValueError) else type(exc).__name__
        return dict(isError=True, content=[dict(type="text", text=reason or "Invalid record")])
    return dict(isError=False, content=[dict(type="text", text=text)])


def source_tool(policy):
    return tool("hp_source", "Read-only HyperParallel Python at the bound training revision, or parent FX. "
                "requests is a JSON array string of 1..6 objects. Each has operation (tree/search/read/fx), "
                "path (hyper_parallel or a subpath, omit for fx), query ('' for tree/read, "
                "2..100 literal characters for search, node or target for fx), zero-based offset, "
                "limit (1..120, up to 30 for fx). " + policy,
                dict(requests=STR), ["requests"])


def catalog(out, trial_id, source):
    items = lead_prof.catalog(trial_id=trial_id) + lead_prof.csv_catalog(out, trial_id)
    if source:
        items.append(source_tool("Up to three batches. Upstream Pass calls need a read-line citation."))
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
                   args=["-B", "-E", "-s", "-m", __name__, str(config)], enabled_tools=names)
    # A standalone libpython installation in the training container needs its own library directory.
    env = python_env()
    if "TMPDIR" in os.environ:
        env["TMPDIR"] = os.environ["TMPDIR"]
    options.update({"env." + name: value for name, value in env.items()})
    _settings(cmd, SERVER, **options)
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
        else:
            result = lead_prof.query(self.tools.call, name, args, trial_id=self.trial, out=self.out)
        self.rows.append(dict(tool=name, arguments=args, result=result))
        save(self.log, self.rows)
        return result

    def dispatch(self, method, params):
        return _dispatch(method, params, SERVER, self.catalog, self.call)


@contextmanager
def loopback(lab):
    token = secrets.token_hex(32)
    tools = list(lab.tools.values())

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_error(405)

        def do_POST(self):
            auth = self.headers.get("Authorization", "")
            if (self.path != "/mcp" or self.headers.get("Origin") or
                    not secrets.compare_digest(auth.encode(), ("Bearer " + token).encode())):
                self.send_error(403)
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 512 * 1024:
                    raise ValueError
                msg = json.loads(self.rfile.read(size))
                method = msg["method"]
                params = msg.get("params", {})
                if not isinstance(params, dict):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                self.send_error(400)
                return
            if "id" not in msg:
                self.send_response(202)
                self.end_headers()
                return
            response = dict(jsonrpc="2.0", id=msg["id"])
            try:
                response["result"] = _dispatch(method, params, LAB, tools, lab.call)
            except KeyError:
                response["error"] = dict(code=-32601, message="Method not found")
            raw = encode(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        # Join in-flight requests before the paired wire can serve the next role.
        httpd.daemon_threads = False
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}/mcp", token
        finally:
            httpd.shutdown()
            thread.join()


if __name__ == "__main__":
    serve(Evidence(Path(sys.argv[1])))
