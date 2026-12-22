"""Route typed handoffs between isolated roles. Only the controller mutates experiments."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

from ..agent import controller
from ..agent.proposal import resolve
from ..loop import load, save
from .client import BudgetExpired, Responses, seconds_left, turn, until
from .codex_backend import Codex
from .offline import Offline
from .server import ROLES


class Team:
    def __init__(self, args):
        self.directory = args.out / "sessions"
        self.sessions = {}
        self.analysis = None
        if getattr(args, "investigate_prof", False):
            from .analysis import Investigation
            self.analysis = Investigation(args)
        self.deadline = time.monotonic() + (getattr(args, "budget_s", None) or 1800)
        device = getattr(args, "npu", None) or getattr(args, "resume", False)
        skills = Path(__file__).parent / "skills"
        for role in ROLES:
            if args.write_pass and not device and role in ("comm", "memory"):
                continue
            path = skills / "npu" / f"{role}.md" if device else skills / role / "SKILL.md"
            if role == "profiler" and self.analysis:
                path = skills / "profiler-investigation" / "SKILL.md"
            skill = path.read_text(encoding="utf-8")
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


def options_for(ctx, history):
    """Offer one legal child edit at a time, rooted in the last confirmed parent."""
    parent = ctx["best"] or ctx["baseline"]
    choices = {
        "comm": dict(prefetch=dict(fsdp_allgather_prefetch=True),
                     overlap=dict(fsdp_overlap_grad_reduce=True), bucket=dict(fsdp_bucketing=True)),
        "memory": dict(small_prefetch=dict(fsdp_allgather_prefetch=True, max_in_flight_gb=.0625),
                       zero_prefetch=dict(fsdp_allgather_prefetch=True, max_in_flight_gb=0.)),
        "graph": {f"rule_{i}": dict(rules=parent["rules"] + [rule])
                  for i, rule in enumerate(ctx["suggested_rules"])},
    }
    if ctx["scenario"] == "transpose":
        choices = {"graph": choices["graph"]}
    else:
        if ctx["tight"]:
            del choices["comm"]["prefetch"]
        choices["graph"].update(capture_large=dict(aclgraph_mode="static", aclgraph_min_capture_nodes=32),
                                capture_all=dict(aclgraph_mode="static", aclgraph_min_capture_nodes=0))
    available = {}
    for role, patches in choices.items():
        for name, patch in patches.items():
            try:
                resolve(proposal(ctx, patch, "预检查", "预检查"), ctx, history)
            except ValueError:
                continue
            available.setdefault(role, {})[name] = patch
    return available


def proposal(ctx, patch, evidence, hypothesis):
    return dict(context_id=ctx["context_id"], parent="best" if ctx["best"] else "baseline",
                evidence=evidence, hypothesis=hypothesis, changes=patch)


def observed(entry):
    """Only Python-sourced fields. Never relay private sessions or free-form agent text."""
    result = {k: entry[k] for k in ("round", "spec", "screen", "step_ms", "baseline_ms", "screen_gain",
                                   "failure", "reason", "status", "promoted", "confirmed_gain", "hits", "max_error")}
    memory = entry["failed_memory"] or entry["memory"]
    result["memory"] = {k: v for k, v in (memory or {}).items() if k != "violations"}
    result["window_gains"] = [w.get("gain") for w in entry["windows"]]
    result["window_total_gains"] = [w.get("total_gain") for w in entry["windows"]]
    return result


def run(args, defaults):
    if not 1 <= args.max_rounds <= 100:
        raise ValueError("--max-rounds 需要在 1 到 100 之间")
    team = Team(args)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    team.start()
    summary = dict(backend=args.backend, simulation=not args.write_pass,
                   scenario="cpu_python_pass" if args.write_pass else args.scenario,
                   rounds=[], status="running", sessions={k: v["log"] for k, v in team.sessions.items()})
    save(out / "summary.json", summary)
    try:
        if args.write_pass:
            from .author import experiment
            summary["status"] = experiment(args, team, out, summary)
        else:
            summary["status"] = _experiment(args, defaults, team, out, summary)
    except BudgetExpired:
        summary["status"] = "time_budget_exhausted"
    except (Exception, KeyboardInterrupt):
        summary["status"] = "aborted"
        raise
    finally:
        save(out / "summary.json", summary)
    print(f"实验结束，{summary['status']}，详见 {out / 'summary.json'}")
    return 2 if summary["status"] in ("harness_stopped", "review_rejected", "time_budget_exhausted",
                                        "no_valid_trial", "baseline_noise") else 0


def _experiment(args, defaults, team, out, summary):
    experiment = out / "experiment"
    init = SimpleNamespace(repo=None, scenario=args.scenario, experience=None, max_rounds=args.max_rounds)
    if controller.initialize(init, experiment, defaults, None):
        raise RuntimeError("模拟基线建立失败")
    ctx = load(experiment / "context.json")
    summary.update(best_gain=ctx["best_gain"], best_round=ctx["best_round"])
    previous = reflection = None
    for index in range(1, args.max_rounds + 1):
        history = load(experiment / "state.json")["history"]
        options = options_for(ctx, history)
        if not options:
            return "exhausted"
        diagnosis = team.ask("profiler", index, dict(profile=ctx["profile"], sites=ctx["sites"]))
        limits = {k: ctx["limits"][k] for k in ("min_gain", "memory_slack", "memory_mib")}
        parent = ctx["best"] or ctx["baseline"]
        plan = team.ask("planner", index, dict(
            diagnosis=diagnosis, previous=previous, reflection=reflection, available=list(options),
            best_gain=ctx["best_gain"], limits=limits, remaining=ctx["remaining_rounds"]))
        role = plan["developer"]
        if role == "stop":
            return "planner_stop"
        view = dict(plan=plan, parent=parent, options=options[role], limits=limits)
        if role == "graph":
            view.update(sites=ctx["sites"], hotspots=ctx["profile"]["ops"])
        elif role == "memory":
            view.update(previous_memory=previous and previous["memory"])
        else:
            view.update(comm_fraction=ctx["profile"]["comm_fraction"])
        selection = team.ask(role, index, view)
        patch = options[role][selection["action"]]
        candidate = proposal(ctx, patch, selection["evidence"], selection["hypothesis"])
        if reflection:
            candidate["reflection"] = reflection["lesson"]
        spec = resolve(candidate, ctx, history)
        review = team.ask("reviewer", index, dict(
            parent=parent, candidate=spec, proposal=candidate, tight=ctx["tight"], limits=limits,
            profile=ctx["profile"], sites=ctx["sites"]))
        if review["verdict"] != "approve":
            return "review_rejected"
        path = out / f"proposal-{index:04}.json"
        save(path, candidate)
        code = controller.step(SimpleNamespace(repo=None, proposal=path), experiment, defaults)
        ctx = load(experiment / "context.json")
        previous = observed(ctx["history"][-1])
        summary.update(best_gain=ctx["best_gain"], best_round=ctx["best_round"])
        record = dict(index=index, developer=role, action=selection["action"], observed=previous,
                      reflection=None)
        summary["rounds"].append(record)
        reflection = team.ask("reflection", index, dict(observed=previous, best_gain=ctx["best_gain"],
                                                       limits=limits))
        record["reflection"] = reflection
        save(out / "summary.json", summary)
        print(f'{index}  {role}/{selection["action"]}  {previous["failure"] or previous["status"]}'
              f'  最佳模拟步时降幅 {ctx["best_gain"]:.2%}')
        if code or ctx["stopped"]:
            return "harness_stopped"
        if reflection["next_focus"] == "stop":
            return "reflection_stop"
    return "budget"
