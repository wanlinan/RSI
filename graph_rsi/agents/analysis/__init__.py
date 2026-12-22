"""Profiler investigation loop. Graph Agent receives only controller-rebuilt findings."""
from __future__ import annotations

import json

from graph_rsi.experiment.records import save
from graph_rsi.agents.client import seconds_left, turn, until
from graph_rsi.agents.analysis.data import Dataset
from graph_rsi.agents.analysis.library import Library
from graph_rsi.agents.analysis.validate import assess, corroborate


class Investigation:
    def __init__(self, args):
        self.out = args.out.resolve() / "investigations"
        self.path = args.prof_ranks or args.prof
        self.library = Library(args.analysis_skills or args.out.resolve() / "analysis-skills")
        self.library.check()
        self.limit = args.analysis_steps
        self.previous = None
        self.previous_method = None
        self.pending = None

    def diagnose(self, team, index, ctx):
        with until(team.deadline):
            seconds_left()
            data = Dataset(ctx, self.path)
            folder = self.out / f"{index:04}"
            folder.mkdir(parents=True)
            save(folder / "input.json", dict(parent=ctx["parent"], previous=self.previous,
                                             source=data.origin, tables=data.files))
            session = team.sessions["profiler"]
            log = session["log"]
            try:
                result, trace = self._investigate(session, data, folder)
                save(folder / "diagnosis.json", result)
                save(team.directory / "profiler" / f"{index:04}.json",
                     dict(session_id=log["session_id"], result=result, investigation=folder.name,
                          actions=[record["action"] for record in trace]))
                session["history"] = [*session["history"][-2:], result]
                return result
            finally:
                save(team.directory / "profiler" / "session.json", log)

    def _investigate(self, session, data, folder):
        skills = self.library.recall(data.origin)
        trace, inspected = [], set()
        source = reused = checked = None
        requested = False
        self.pending = None
        reason = "analysis_budget"
        for i in range(self.limit):
            seconds_left()
            matched = bool(checked and checked["hotspot"] in inspected)
            view = dict(mode="investigate", remaining=self.limit - i, trace=trace, skills=skills,
                        inspected_target=matched, requested_save=requested, validated=checked,
                        previous=self.previous, previous_method=self.previous_method)
            log = session["log"]
            answer = turn(session["backend"], "profiler", session["instructions"], session["history"], view, log)
            log["turns"] += 1
            seconds_left()
            action, payload = (answer["result"][k] for k in ("action", "payload"))
            done = False
            try:
                if action == "run_analysis_script":
                    checked = None
                    requested = False
                    reused = None
                    source = payload
                    if payload.lstrip().startswith("{"):
                        spec = json.loads(payload)
                        if (not isinstance(spec, dict) or set(spec) != {"skill"}
                                or not isinstance(spec["skill"], str) or spec["skill"] not in skills):
                            raise ValueError("unknown local skill")
                        reused = spec["skill"]
                        source = skills[reused]["source"]
                    (folder / f"method-{i+1:02}.py.txt").write_bytes(source.encode())
                    checked = result = assess(source, data)
                elif action in ("save_analysis_skill", "finish"):
                    if json.loads(payload) != {}:
                        raise ValueError("no parameters permitted")
                    if checked and not matched:
                        raise ValueError("query_fx_graph for the selected hotspot first")
                    if action == "save_analysis_skill":
                        if not checked:
                            raise ValueError("validate a script before requesting promotion")
                        requested = True
                        result = dict(status="pending_graph_trial")
                    else:
                        result = dict(status="ready" if checked else "insufficient_evidence")
                        reason = result["status"]
                        done = True
                else:
                    result = data.query(action, payload)
                    if action == "query_fx_graph" and result["items"]:
                        inspected.add(json.loads(payload).get("name"))
            except (ValueError, RecursionError) as exc:
                result = dict(error=str(exc)[:240])
            trace.append(dict(action=action, payload=payload, result=result))
            save(folder / f"step-{i+1:02}.json", dict(request=answer, result=result))
            if done:
                break
        if reason != "ready":
            return dict(focus="graph", finding="没有经过验证的热点，停止本轮。", status=reason), trace
        self.pending = (source, reused, checked, requested, data.origin, folder)
        row = checked["evidence"]
        finding = (f'{data.origin} 中 {row["name"]} 耗时占比 {row["share"]:.2%}，'
                   f'前向节点 {row["fx_count"]}，重复签名 {row["duplicates"]}，同类依赖 {row["chains"]}。'
                   '请验证减少该算子调用能否保持数值并降低配对步时。')
        return dict(focus="graph", finding=finding, status=reason, hotspot=row["name"],
                    nodes=checked["nodes"], method=checked["method"], reused=reused,
                    requested_save=requested, evidence=row), trace

    def feedback(self, ctx, observed, history):
        source, reused, checked, requested, origin, folder = self.pending
        self.pending = None
        trial = corroborate(ctx, checked, observed, history)
        trial.update(method=checked["method"], reused=reused, requested_save=requested,
                     skill=None, origin=origin)
        if trial["corroborated"] and requested:
            try:
                trial["skill"] = self.library.publish(source, origin, checked, trial.copy())
            except (OSError, ValueError):
                trial["storage_error"] = "skill_not_saved"
        self.previous = trial
        self.previous_method = dict(source=source, validation=checked, mismatch=observed.get("mismatch"))
        save(folder / "feedback.json", trial)
        return trial
