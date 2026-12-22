"""Route typed handoffs between isolated roles. Only the controller mutates experiments."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import time
from uuid import uuid4

from graph_rsi.experiment.records import save
from graph_rsi.agents.client import Responses, seconds_left, turn, until
from graph_rsi.agents.codex_backend import Codex
from graph_rsi.agents.offline import Offline
from graph_rsi.agents.server import DEVELOPERS, ROLES


def instructions(role, *, device, investigating=False):
    root = Path(__file__).parent / "skills"
    if device and role != "accuracy":
        folder = root / "npu"
        text = (folder / f"{role}.md").read_text(encoding="utf8")
        if role in DEVELOPERS:
            shared = (folder / "developer.md").read_text(encoding="utf8")
            text += "\n" + shared.replace("{role}", role)
        return text
    name = "profiler-investigation" if role == "profiler" and investigating else role
    return (root / name / "SKILL.md").read_text(encoding="utf8")


class Team:
    def __init__(self, args):
        self.directory = args.out / "sessions"
        self.sessions = {}
        self.analysis = None
        self.accuracy = None
        if getattr(args, "investigate_accuracy", False):
            from graph_rsi.agents.accuracy import Accuracy
            self.accuracy = Accuracy(args)
        if getattr(args, "investigate_prof", False):
            from graph_rsi.agents.analysis import Investigation
            self.analysis = Investigation(args)
        self.deadline = time.monotonic() + (getattr(args, "budget_s", None) or 1800)
        device = getattr(args, "npu", None) or getattr(args, "resume", False)
        for role in (*ROLES, "accuracy") if self.accuracy else ROLES:
            if args.write_pass and not device and role in ("comm", "memory"):
                continue
            skill = instructions(role, device=device, investigating=bool(self.analysis))
            if args.backend == "offline":
                backend = Offline()
            else:
                backend = {"openai": Responses, "codex": Codex}[args.backend](role, args.model)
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
