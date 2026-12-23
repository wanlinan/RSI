"""Post-rejection investigation and promotion from independent training receipts."""
from __future__ import annotations

import json
import math
import re

from graph_rsi.experiment.records import save
from graph_rsi.agents.client import BudgetExpired, seconds_left, until
from graph_rsi.agents.accuracy.library import AccuracyLibrary
from graph_rsi.agents.accuracy.locate import assess, project


_TESTS = {
    "preserve_accumulation": "保留原有梯度累加边界和归约顺序，缩小改图范围，复测输入和权重梯度。",
    "narrow_forward": "缩小前向改图范围，检查转换、广播、别名及舍入顺序，逐步对比损失。",
    "check_update": "保留原有参数更新顺序，检查同步和张量释放，复测更新后的参数。",
    "check_collective": "核对各卡通信组、等待点和归约顺序，使用相同输入重测。",
    "collect_evidence": "证据不足，保持父版，先补充对照测量。"
}


def _sha(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def _parity(row):
    p = row.get("parity") or {}
    return (not row.get("failure") and p.get("checked_seeds") == [1337, 2026]
            and all(p.get(key) is True for key in ("passed", "loss_equal", "grad_equal",
                                                   "input_grad_equal", "update_equal")))


class Accuracy:
    def __init__(self, args):
        self.out = args.out.resolve() / "accuracy"
        self.library = AccuracyLibrary(args.accuracy_skills or args.out.resolve() / "accuracy-skills")
        self.library.check()
        self.limit = args.accuracy_steps
        self.pending = None
        self.last = None
        self.count = 0

    def _investigate(self, team, folder, data):
        origin, primary = data["origin"], data["primary"]
        field = primary["label"]["field"]
        skills = self.library.recall(origin, field)
        trace = []
        checked = source = reused = None
        inspected = queried = requested = False
        for i in range(self.limit):
            seconds_left()
            view = dict(mode="accuracy", origin=origin, remaining=self.limit-i, primary=primary,
                        trace=trace, skills=skills, validated=checked, requested_save=requested)
            role = "lead" if "lead" in team.sessions else "accuracy"
            answer = team.ask(role, team.sessions[role]["log"]["turns"] + 1, view)
            action, payload = answer["action"], answer["payload"]
            if action == "run_locator":
                # A bad edit must invalidate both the previous score and the save request.
                checked = source = reused = None
                requested = False
            try:
                script = action == "run_locator" and not payload.lstrip().startswith("{")
                params = {} if script else json.loads(payload)
                if not isinstance(params, dict):
                    raise ValueError("expected a JSON object")
                if action == "inspect_mismatch" and not params:
                    inspected = True
                    result = dict(primary=primary, context=data["context"], count=len(data["rows"]))
                elif action == "query_trace" and set(params) <= {"offset"}:
                    offset = params.get("offset", 0)
                    if type(offset) is not int or not 0 <= offset < len(data["rows"]):
                        raise ValueError("invalid trace offset")
                    queried = True
                    result = dict(rows=data["rows"][offset:offset+20], total=len(data["rows"]))
                elif action == "run_locator":
                    if not inspected or not queried:
                        raise ValueError("inspect_mismatch and query_trace first")
                    if script:
                        source = payload
                    elif (set(params) == {"skill"} and isinstance(params["skill"], str)
                          and params["skill"] in skills):
                        reused = params["skill"]
                        source = skills[reused]["source"]
                    else:
                        raise ValueError("unknown accuracy skill")
                    (folder / f"method-{i+1:02}.py.txt").write_bytes(source.encode())
                    result = checked = assess(source, data)
                elif action == "save_accuracy_skill" and not params and checked:
                    requested = True
                    result = dict(status="pending_repair")
                elif (action == "finish" and set(params) == {"next_test"}
                      and isinstance(params["next_test"], str) and params["next_test"] in _TESTS):
                    test = params["next_test"]
                    if not checked and test != "collect_evidence":
                        raise ValueError("need a validated script or collect_evidence")
                    result = dict(status="located" if checked else "insufficient_evidence",
                                  next_test=test, advice=_TESTS[test], reused=reused,
                                  requested_save=requested and test != "collect_evidence", validation=checked)
                    save(folder / f"step-{i+1:02}.json", dict(request=answer, result=result))
                    return result, source
                else:
                    raise ValueError("invalid action or missing validation")
            except (ValueError, RecursionError) as exc:
                result = dict(error=str(exc)[:380])
            trace.append(dict(action=action, payload=payload, result=result))
            save(folder / f"step-{i+1:02}.json", trace[-1])
        return dict(status="investigation_budget", requested_save=False), None

    def diagnose(self, team, origin, case, mismatch, trace):
        self.pending = None
        self.count += 1
        folder = self.out / f"{self.count:04}"
        folder.mkdir(parents=True)
        try:
            with until(team.deadline):
                data = project(origin, mismatch, trace, case["sha"])
                save(folder / "input.json", dict(case=case, **data))
                result, source = self._investigate(team, folder, data)
                if result["requested_save"] and _sha(case["sha"]) and case.get("target"):
                    self.pending = dict(case=case, data=data, source=source, checked=result["validation"],
                                        folder=folder, origin=origin, field=data["primary"]["label"]["field"])
        except BudgetExpired:
            raise
        except (ValueError, KeyError, TypeError, IndexError, OverflowError, OSError, RuntimeError) as exc:
            result = dict(status="unavailable", error=type(exc).__name__)
        self.last = dict(trial=case["id"], origin=origin, **result)
        save(folder / "diagnosis.json", self.last)
        return self.last

    def _resolve(self, valid, fixed, sha, **evidence):
        pending, self.pending = self.pending, None
        case = pending["case"]
        repair = dict(failed=case["id"], fixed=fixed, failed_sha=case["sha"], fixed_sha=sha,
                      target=case["target"], parent=case["parent"], **evidence)
        feedback = dict(repair=repair, skill=None)
        repair["validated"] = bool(valid and _sha(sha) and sha != case["sha"] and fixed != case["id"])
        if repair["validated"]:
            try:
                # Replay the exact investigated bytes on the failure before publication.
                checked = assess(pending["source"], pending["data"])
                if checked != pending["checked"]:
                    raise ValueError("locator replay changed")
                feedback["skill"] = self.library.publish(pending["source"], pending["origin"],
                                                         pending["field"], checked, repair)
            except BudgetExpired:
                raise
            except (ValueError, OSError, RuntimeError):
                feedback["storage_error"] = "not_saved"
        save(pending["folder"] / "feedback.json", feedback)
        self.last = None
        return feedback

    def cpu(self, team, observed, ctx):
        """Use the hash-checked history, never a model claim or user-edited summary."""
        history = ctx["history"]
        rows = [r for r in history if r["id"] == observed.get("id") and r["kind"] == "candidate"]
        if len(rows) != 1 or rows[0].get("pass_sha256") != observed.get("pass_sha256"):
            return
        row = rows[0]
        sha = row["pass_sha256"]
        target = row.get("target_node")
        confirms = [r for r in history if r["kind"] == "confirm" and r["parent"] == row["id"]]
        if self.pending:
            case = self.pending["case"]
            changed = any(e["sha256"] == sha and target in e["changed"] for e in row.get("edits", []))
            valid = (case["parent"] == row["parent"] and case["target"] == target and changed
                     and _parity(row) and row["decision"] in ("keep", "discard")
                     and all(c["pass_sha256"] == sha and _parity(c) for c in confirms))
            with until(team.deadline):
                observed["accuracy_feedback"] = self._resolve(
                    valid, row["id"], sha, confirmations=[c["id"] for c in confirms],
                    seeds=(row.get("parity") or {}).get("checked_seeds"))
        failure = next((r for r in [row, *confirms] if r.get("failure") == "numerical_mismatch"), None)
        if failure:
            trace = failure.get("accuracy_trace") or {}
            bound = (failure is row and target in trace.get("changed", []) and trace.get("sha256") == sha)
            case = dict(id=failure["id"], parent=row["parent"], target=target if bound else None, sha=sha)
            observed["accuracy"] = self.diagnose(team, "cpu", case, failure.get("mismatch"), trace)

    def device(self, team, event, anchor, failure, verification):
        if event.get("failure") == "numerical_mismatch":
            case = dict(id=event["id"], parent=event["parent"], sha=event["sha256"], target=anchor)
            return self.diagnose(team, "npu", case, event.get("mismatch"), failure.get("accuracy_trace"))
        if not self.pending:
            self.last = None
            return None
        case = self.pending["case"]
        errors = verification.get("max_error", {})
        valid = (event["stage"] == "verify" and event["decision"] == "accepted"
                 and verification.get("status") == "accepted" and verification.get("pass_sha256") == event["sha256"]
                 and verification.get("parent_sha256") == event["parent"] == case["parent"]
                 and case["target"] == anchor and set(errors) == {"loss", "grad_norm", "sample"}
                 and all(type(x) in (int, float) and 0 <= x and math.isfinite(x) for x in errors.values()))
        with until(team.deadline):
            return self._resolve(valid, event["id"], event["sha256"], max_error=errors)
