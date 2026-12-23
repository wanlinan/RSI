"""Route typed handoffs between isolated roles. Only the controller mutates experiments."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import time
from uuid import uuid4

from graph_rsi.experiment.records import save
from graph_rsi.agents.client import Responses, seconds_left, turn, until
from graph_rsi.agents.codex_backend import Codex
from graph_rsi.agents.offline import Offline
from graph_rsi.agents.server import NPU_ROLES, ROLES


def instructions(role, *, device, investigating=False):
    root = Path(__file__).parent / "skills"
    if device:
        return (root / "npu" / f"{role}.md").read_text(encoding="utf8")
    name = "profiler-investigation" if role == "profiler" and investigating else role
    return (root / name / "SKILL.md").read_text(encoding="utf8")


class Team:
    def __init__(self, args):
        self.directory = args.out / "sessions"
        self.sessions = {}
        self.direct_research = False
        self.live = None
        self.source_reads = []
        self.profile_id = None
        self.observations = []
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
        roles = NPU_ROLES if device else (*ROLES, "accuracy") if self.accuracy else ROLES
        for role in roles:
            if args.write_pass and not device and role in ("comm", "memory"):
                continue
            skill = instructions(role, device=device, investigating=bool(self.analysis))
            if args.backend == "offline":
                backend = Offline()
            else:
                backend = {"openai": Responses, "codex": Codex}[args.backend](role, args.model)
                if role == "lead" and args.backend == "codex":
                    backend.campaign = args.out.resolve().parent
                    self.direct_research = hasattr(backend, "decide")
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
        if self.direct_research and view.get("mode") == "npu":
            if self.profile_id != view.get("profile_id"):
                self.profile_id = view.get("profile_id")
                self.observations.clear()
            if self.observations:
                view = dict(view, prof_queries=list(self.observations))
        try:
            with until(self.deadline):
                seconds_left()
                if self.live is not None and role == "lead":
                    data = self.live.exchange(view)
                else:
                    data = turn(session["backend"], role, session["instructions"], session["history"], view, log)
                seconds_left()
            session["history"] = [*session["history"][-2:], data["result"]]
            if self.direct_research and role == "lead" and view.get("mode") == "npu":
                queries = data.get("queries", []) if self.live is not None else session["backend"].queries
                data["queries"] = queries
                if "research_catalog" in view or (self.live and view.get("task") == "submit_pass" and view["autonomous"]):
                    self.source_reads = (list(self.live.reads) if self.live else
                                         [q["result"] for q in queries if q["tool"] == "hp_source"])
                    view = dict(view, research_history=self.source_reads)
                # Only tool evidence crosses the session boundary, never private conversation history.
                for query in queries:
                    if query["tool"].startswith("prof_") or query["tool"] == "wait_chain":
                        row = dict(query, trial_id=view.get("trial_id"))
                        if len(json.dumps(row, ensure_ascii=False).encode()) <= 16384:
                            self.observations = [*self.observations[-3:], row]
            log["turns"] += 1
            prefix = "accuracy-" if role == "lead" and view.get("mode") == "accuracy" else ""
            save(folder / f"{prefix}{index:04}.json", dict(session_id=log["session_id"], view=view, **data))
            return data["result"]
        finally:
            save(folder / "session.json", log)
