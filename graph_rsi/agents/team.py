"""Route typed handoffs between isolated roles. Only the controller mutates experiments."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import time
from uuid import uuid4

from graph_rsi.experiment.records import save
from graph_rsi.agents.client import Responses, seconds_left, turn, until
from graph_rsi.agents.codex_backend import Codex
from graph_rsi.agents.server import DEVELOPERS, ROLES


def instructions(role):
    folder = Path(__file__).parent / "skills" / "npu"
    text = (folder / f"{role}.md").read_text(encoding="utf8")
    if role in DEVELOPERS:
        shared = (folder / "developer.md").read_text(encoding="utf8")
        text += "\n" + shared.replace("{role}", role)
    return text


class Team:
    def __init__(self, args):
        self.directory = args.out / "sessions"
        self.sessions = {}
        self.deadline = time.monotonic() + args.budget_s
        backend_type = {"openai": Responses, "codex": Codex}[args.backend]
        for role in ROLES:
            skill = instructions(role)
            backend = backend_type(role, args.model)
            self.sessions[role] = dict(
                backend=backend, instructions=skill, history=[],
                log=dict(role=role, session_id=uuid4().hex, model=backend.model,
                         skill_sha256=sha256(skill.encode()).hexdigest(), turns=0, responses=0,
                         input_tokens=0, output_tokens=0))

    def start(self):
        self.directory.mkdir()
        for role, session in self.sessions.items():
            folder = self.directory / role
            folder.mkdir()
            save(folder / "session.json", session["log"])

    def ask(self, role, index, view):
        session = self.sessions[role]
        log = session["log"]
        folder = self.directory / role
        try:
            with until(self.deadline):
                seconds_left()
                data = turn(session["backend"], role, session["instructions"], session["history"], view, log)
                seconds_left()
            session["history"] = [*session["history"][-2:], data["result"]]
            log["turns"] += 1
            save(folder / f"{index:04}.json", dict(session_id=log["session_id"], view=view, **data))
            return data["result"]
        finally:
            save(folder / "session.json", log)
