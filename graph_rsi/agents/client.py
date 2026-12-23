"""Fixed MCP transport and a stateless Responses API adapter."""
from __future__ import annotations

import base64
import http.client
import json
import math
import os
import subprocess
import sys
import sysconfig
import time
from contextlib import contextmanager
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import getproxies, proxy_bypass

from graph_rsi.agents.server import ROLES, VERSION

DEFAULT_MODEL = "gpt-6.2-sol"


class BudgetExpired(TimeoutError):
    """No more role requests may start after the shared experiment deadline."""


class _RateLimit(RuntimeError):
    """A confirmed, retryable HTTP 429. Retain no raw headers or error payload."""

    def __init__(self, message, delay):
        super().__init__(message)
        self.delay = delay


def _retry_after(value):
    if not isinstance(value, str):
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError, OSError):
            return None
    return delay if math.isfinite(delay) and delay > 0 else None


_DEADLINE = ContextVar("graph_rsi_deadline", default=None)


@contextmanager
def until(deadline):
    token = _DEADLINE.set(deadline)
    try:
        yield
    finally:
        _DEADLINE.reset(token)


def seconds_left(limit=None):
    deadline = _DEADLINE.get()
    if deadline is None:
        return limit
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BudgetExpired("角色请求时间预算已用尽")
    return min(remaining, limit) if limit is not None else remaining


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def python_env():
    """Load this interpreter's libpython without passing through the caller's library path."""
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "LANG") if k in os.environ}
    if sys.platform.startswith("linux"):
        libdir = sysconfig.get_config_var("LIBDIR")
        if libdir and os.path.isabs(libdir) and ":" not in libdir:
            env["LD_LIBRARY_PATH"] = libdir
    return env


@contextmanager
def channel(role, view):
    """Start a fresh stdio server. Neither API keys nor other views are inherited."""
    if role not in ROLES:
        raise ValueError("未知角色")
    env = python_env()
    env.update({k: os.environ[k] for k in ("TEMP", "TMP") if k in os.environ})
    cmd = [sys.executable, "-B", "-E", "-s", "-m", "graph_rsi.agents.server", role]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                          cwd=Path(__file__).resolve().parents[2]) as proc:
        counter = 0

        def rpc(method, **params):
            nonlocal counter
            counter += 1
            message = dict(jsonrpc="2.0", method=method, params=params)
            notify = method.startswith("notifications/")
            if not notify:
                message["id"] = counter
            proc.stdin.write((encode(message) + "\n").encode("utf-8"))
            proc.stdin.flush()
            if notify:
                return
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{role} MCP 子进程提前退出，请检查 Python 运行环境")
            reply = json.loads(line)
            if reply.get("id") != counter or "result" not in reply:
                raise RuntimeError(f"{role} MCP 请求失败")
            return reply["result"]

        try:
            meta = rpc("initialize", protocolVersion=VERSION, capabilities={},
                       clientInfo=dict(name="graph-rsi", version="1"), _meta={"graph-rsi/view": view})
            if meta.get("protocolVersion") != VERSION:
                raise RuntimeError("MCP 版本错误")
            rpc("notifications/initialized")
            yield rpc
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _connection():
    """Tunnel HTTPS to the fixed API host. Never send the API key in CONNECT headers."""
    host = "api.openai.com"
    proxy = getproxies().get("https")
    if not proxy or proxy_bypass(host):
        return http.client.HTTPSConnection(host, timeout=seconds_left(180))
    try:
        address = urlsplit(proxy if "://" in proxy else "http://" + proxy)
        if address.scheme != "http" or not address.hostname or address.path not in ("", "/"):
            raise ValueError
        port = address.port or 80
    except ValueError:
        raise RuntimeError("HTTPS_PROXY 需要 HTTP CONNECT 代理地址") from None
    conn = http.client.HTTPSConnection(address.hostname, port, timeout=seconds_left(180))
    headers = {}
    if address.username is not None:
        auth = unquote(address.username) + ":" + unquote(address.password or "")
        headers["Proxy-Authorization"] = "Basic " + base64.b64encode(auth.encode()).decode()
    conn.set_tunnel(host, 443, headers=headers)
    return conn


def post(key, body):
    """No redirects or automatic retries. Never put headers or response bodies in logs."""
    client = _connection()
    try:
        client.request("POST", "/v1/responses", body=encode(body).encode("utf-8"),
                       headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            code = ""
            reason = category = None
            if response.status in (400, 401, 403, 404, 429):
                try:
                    error = json.loads(response.read(65536))["error"]
                    if isinstance(error, dict):
                        reason, category = error.get("code"), error.get("type")
                    if reason in ("insufficient_quota", "rate_limit_exceeded", "invalid_api_key",
                                  "model_not_found", "unsupported_parameter", "invalid_function_parameters"):
                        code = " " + reason
                except (KeyError, TypeError, ValueError):
                    pass
            message = f"Responses API 返回 HTTP {response.status}{code}"
            if (response.status == 429 and reason in (None, "", "rate_limit_exceeded", "too_many_requests")
                    and category not in ("insufficient_quota", "billing_hard_limit_reached", "invalid_api_key",
                                         "invalid_request_error", "authentication_error", "permission_error",
                                         "model_not_found", "unsupported_parameter", "invalid_function_parameters")):
                raise _RateLimit(message, _retry_after(response.getheader("Retry-After")))
            raise RuntimeError(message)
        return json.loads(response.read(4 * 1024 * 1024))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        seconds_left()
        raise RuntimeError(f"Responses API 网络或 JSON 错误 ({type(exc).__name__})") from None
    finally:
        client.close()


class Responses:
    def __init__(self, role, model):
        prefix = "GRAPH_RSI_" + role.upper() + "_"
        self.model = os.getenv(prefix + "MODEL") or model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
        self._key = os.getenv(prefix + "API_KEY") or os.getenv("OPENAI_API_KEY")
        if not self._key:
            raise ValueError(f"{role} 缺少 API Key，请检查 {prefix}API_KEY 或 OPENAI_API_KEY")

    def request(self, body):
        # Retry only an explicitly refused model POST, never a turn, MCP call or device action.
        backoff = iter((20, 60, 120))
        while True:
            seconds_left()
            try:
                return post(self._key, body)
            except _RateLimit as exc:
                fallback = next(backoff, None)
                if fallback is None:
                    raise
                delay = exc.delay or fallback
                remaining = seconds_left()
                if remaining is not None and delay >= remaining:
                    raise BudgetExpired("角色请求预算不足以等待限流解除") from None
                time.sleep(delay)


def turn(backend, role, instructions, history, view, usage):
    """Both backends must read once and submit once through the same isolated role channel."""
    before = {key: usage[key] for key in ("input_tokens", "output_tokens")}
    with channel(role, view) as rpc:
        tools = rpc("tools/list")["tools"]
        names = [t["name"] for t in tools]
        if names != ["read_" + role, "submit_" + role]:
            raise RuntimeError("MCP 工具与角色不一致")

        def invoke(name, args, error=None):
            result = rpc("tools/call", name=name, arguments=args)
            if result["isError"]:
                raise RuntimeError(error or f"MCP 拒绝了 {role} 的 {name} 调用")
            return result["content"][0]["text"]

        if hasattr(backend, "decide"):
            content = invoke(names[0], {}, f"{role} 无法读取证据")
            args = backend.decide(instructions, history, content, tools[1], usage)
            seconds_left()
            content = invoke(names[1], args, f"MCP 拒绝了 {role} 的提交")
        else:
            items = [dict(role="user", content=encode(dict(own_history=history)))]
            for tool in tools:
                name = tool["name"]
                seconds_left()
                function = dict(type="function", name=name, description=tool["description"],
                                parameters=tool["inputSchema"], strict=True)
                response = backend.request(dict(
                    model=backend.model, input=list(items), instructions=instructions, store=False,
                    include=["reasoning.encrypted_content"], tools=[function], parallel_tool_calls=False,
                    tool_choice=dict(type="function", name=name)))
                usage["responses"] += 1
                seconds_left()
                try:
                    for key in before:
                        usage[key] += int((response.get("usage") or {}).get(key, 0))
                    if response["status"] != "completed":
                        raise ValueError
                    output = response["output"]
                    call, = [item for item in output if item["type"] == "function_call"]
                    if call["name"] != name or not call["call_id"]:
                        raise ValueError
                    args = json.loads(call["arguments"], object_pairs_hook=_unique)
                except (KeyError, ValueError, TypeError, AttributeError, RecursionError, OverflowError):
                    raise RuntimeError(f"{role} 返回的工具调用不符合本轮约束") from None
                content = invoke(name, args)
                items.extend(output)
                items.append(dict(type="function_call_output", call_id=call["call_id"], output=content))
    return dict(result=json.loads(content), tools=names, usage={k: usage[k] - v for k, v in before.items()})


def _unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError
    return data
