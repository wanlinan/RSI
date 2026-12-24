"""Carry a single role's command channel inside an existing paired inference turn."""
from __future__ import annotations

import json
import re
import time

from graph_rsi.agents import codex_backend as cb, direct, server, team
from graph_rsi.agents.client import seconds_left, until
from graph_rsi.agents.role_terminal import NAME, Terminal


def send(stream, data):
    stream.write((json.dumps(data, ensure_ascii=True, allow_nan=False) + "\n").encode())
    stream.flush()


def receive(stream):
    line = stream.readline()
    if not line:
        raise RuntimeError("Paired connection closed")
    return json.loads(line)


def request(source, sink, terminal, op, **args):
    """Linux side. Identity and working tree are fixed before sending the prompt."""
    send(sink, dict(op=op, **args))
    while True:
        item = receive(source)
        if "command" in item:
            try:
                value = terminal.call(NAME, item)
                reply = dict(value=value)
            except (ValueError, OSError, RuntimeError) as exc:
                reply = dict(error=type(exc).__name__)
            send(sink, reply)
            continue
        if item.get("error"):
            raise RuntimeError(str(item["error"])[:220])
        return item["value"]


def install(source, sink):
    """Install only in the dedicated Linux controller process."""
    def decide(self, instructions, history, content, tool, usage):
        if self.role not in ("lead", "reviewer"):
            raise ValueError("Unexpected role")
        result = request(source, sink, self.terminal, "decide", role=self.role,
                         content=content, history=history, remaining=seconds_left())
        return account(usage, result)

    def work(backend, root, logs, prompt, usage):
        if backend.role != "optimizer":
            raise ValueError("Unexpected developer")
        result = request(source, sink, backend.terminal, "work", role="optimizer", prompt=prompt,
                         api=logs.parents[1].name, remaining=seconds_left())
        return account(usage, result)

    def account(usage, response):
        for name in ("input_tokens", "output_tokens", "responses"):
            usage[name] += response["counts"][name]
        if "thread_id" in response["counts"]:
            usage["thread_id"] = response["counts"]["thread_id"]
        return response["result"]

    cb.Codex.decide = decide
    direct.develop = work


def infer(msg, source, sink, directory, model):
    """Workstation side. No native terminal, SSH key or privileged command template for the model."""
    def execute(command):
        send(sink, dict(command=command))
        response = receive(source)
        if "error" in response:
            raise ValueError("Linux command channel failed")
        return response["value"]

    role = msg["role"]
    backend = cb.Codex(role, model)
    backend.terminal = Terminal(execute)
    usage = dict(input_tokens=0, output_tokens=0, responses=0)
    with until(time.monotonic() + msg["remaining"]):
        if msg["op"] == "work" and role == "optimizer":
            if not re.fullmatch("api-[a-f0-9]{32}", msg["api"]):
                raise ValueError("Invalid session name")
            logs = directory / "inference" / msg["api"] / "sessions" / role
            logs.mkdir(parents=True, exist_ok=True)
            result = direct.develop(backend, logs, logs, msg["prompt"], usage)
        elif msg["op"] == "decide" and role in ("lead", "reviewer"):
            view = json.loads(msg["content"])
            if view != team._role_view(role, view) or (role == "reviewer" and msg["history"]):
                raise ValueError("Unexpected cross-role fields")
            schema = server.catalog(role, view)[-1]
            result = backend.decide(team.instructions(role), msg["history"], msg["content"], schema, usage)
        else:
            raise ValueError("Unexpected paired operation")
    return dict(result=result, counts=usage)
