"""Route typed handoffs between isolated roles. Only the controller mutates experiments."""
from __future__ import annotations

import json
import time
from pathlib import Path
from uuid import uuid4

from graph_rsi.agents.client import Responses, seconds_left, turn, until
from graph_rsi.agents.codex_backend import Codex
from graph_rsi.agents.server import ROLES
from graph_rsi.experiment.records import save, sha


def _role_view(role, view):
    """Pass explicit handoffs only. Never forward optimizer traces or session histories."""
    if role == "reviewer":
        keys = ("mode", "task", "source", "kind", "layer_sha256", "chain_sha256", "code_context", "report")
    elif role == "lead":
        keys = ("mode", "task", "objective", "parent", "progress", "recent", "diagnosis",
                "feedback", "review", "proposal", "limits")
    else:
        return view
    scoped = {key: view[key] for key in keys if key in view}
    proposal = scoped.pop("proposal", None)
    if isinstance(proposal, dict):
        scoped["proposal"] = {key: proposal[key] for key in ("direction", "report")
                              if key in proposal}
    return scoped


def instructions(role):
    if role not in ROLES:
        raise ValueError("未知角色")
    folder = Path(__file__).parent / "skills" / "npu"
    return (folder / f"{role}.md").read_text(encoding="utf8")


class Team:
    def __init__(self, args):
        self.directory = args.out / "sessions"
        self.sessions = {}
        self.direct_research = False
        self.live = None
        self.source_reads = []
        self.profile_id = None
        self.observations = []
        self.accuracy = None
        if getattr(args, "investigate_accuracy", False):
            from graph_rsi.agents.accuracy import Accuracy
            self.accuracy = Accuracy(args)
        self.deadline = time.monotonic() + (getattr(args, "budget_s", None) or 43200)
        backend_type = {"openai": Responses, "codex": Codex}[args.backend]
        for role in ROLES:
            skill = instructions(role)
            backend = backend_type(role, args.model)
            if role == "optimizer" and args.backend == "codex":
                backend.campaign = args.out.resolve().parent
                self.direct_research = hasattr(backend, "decide")
            self.sessions[role] = dict(
                backend=backend, instructions=skill, history=[],
                log=dict(role=role, session_id=uuid4().hex, model=backend.model,
                         skill_sha256=sha(skill.encode()), turns=0, responses=0,
                         input_tokens=0, output_tokens=0))

    def start(self):
        self.directory.mkdir()
        for role, session in self.sessions.items():
            folder = self.directory / role
            folder.mkdir()
            save(folder / "session.json", session["log"])

    def ask(self, role, index, view):
        if self.live is not None and hasattr(self.live, "space"):
            self.live.space.refresh()
        session = self.sessions[role]
        view = _role_view(role, view)
        log = session["log"]
        folder = self.directory / role
        profile_turn = role == "optimizer" and self.direct_research and view.get("mode") == "npu"
        if profile_turn:
            if self.profile_id != view.get("profile_id"):
                self.profile_id = view.get("profile_id")
                self.observations.clear()
            if self.observations:
                view = dict(view, prof_queries=list(self.observations))
        try:
            with until(self.deadline):
                seconds_left()
                if self.live is not None and role == "optimizer":
                    data = self.live.exchange(view)
                else:
                    data = turn(session["backend"], role, session["instructions"], session["history"], view, log)
                seconds_left()
            if role != "reviewer":
                session["history"] = [*session["history"][-2:], data["result"]]
            if profile_turn:
                queries = data.get("queries", []) if self.live is not None else session["backend"].queries
                data["queries"] = queries
                if "research_catalog" in view or (self.live and view.get("task") == "submit_pass" and view["autonomous"]):
                    self.source_reads = (list(self.live.reads) if self.live else
                                         [q["result"] for q in queries if q["tool"] == "hp_source"])
                    view = dict(view, research_history=self.source_reads)
                # Carry compact evidence across optimizer turns only.
                for query in queries:
                    if query["tool"].startswith("prof_") or query["tool"] == "wait_chain":
                        row = dict(query, trial_id=view.get("trial_id"))
                        if len(json.dumps(row, ensure_ascii=False).encode()) <= 16384:
                            self.observations = [*self.observations[-3:], row]
            log["turns"] += 1
            prefix = "accuracy-" if role == "optimizer" and view.get("mode") == "accuracy" else ""
            save(folder / f"{prefix}{index:04}.json", dict(session_id=log["session_id"], view=view, **data))
            return data["result"]
        finally:
            save(folder / "session.json", log)
