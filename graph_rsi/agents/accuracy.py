"""Optimizer numerical diagnostics and reusable locators backed by independent repair receipts."""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_rsi.agents.client import BudgetExpired, python_env, seconds_left, until
from graph_rsi.experiment.records import json_sha, save, sha


def digest(text):
    return sha(text.encode("utf8"))


def run(source, samples):
    raw = json.dumps(dict(source=source, samples=samples), allow_nan=False).encode()
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("analysis input exceeds 32 MiB")
    cmd = [sys.executable, "-I", "-B", "-S", str(Path(__file__).with_name("accuracy_worker.py").resolve())]
    try:
        result = subprocess.run(cmd, env=python_env(), input=raw, capture_output=True, timeout=seconds_left(6))
    except subprocess.TimeoutExpired:
        seconds_left()
        raise ValueError("analysis timed out") from None
    if result.returncode or len(result.stdout) > 1024 * 1024:
        raise ValueError("analysis worker failed")
    data = json.loads(result.stdout)
    if "error" in data:
        raise ValueError(data["error"])
    scores = data["scores"]
    if (len(scores) != len(samples) or
            any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in scores)):
        raise ValueError("invalid score vector")
    return scores


def _device(m):
    field, step, rank = m["field"], m["step"], m["rank"]
    if field not in ("grad_norm", "sample", "loss"):
        raise ValueError("unknown device metric")
    if type(step) is not int or not 1 <= step <= 10000 or type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("invalid measurement location")
    delta, tolerance = m["absolute_error"], m["tolerance"]
    if any(type(v) not in (float, int) or not 0 <= v <= 1e30 for v in (delta, tolerance)):
        raise ValueError("invalid diagnostic scalar")
    # Keep the score() input schema stable for previously validated locators.
    row = dict(rank=rank, step=step, delta=delta, tolerance=tolerance, structural=0,
               changed=0, elements=1, fanout=0, backward=int(field == "grad_norm"))
    return dict(label=dict(field=field), row=row)


def project(mismatch, trace):
    """Only the acceptance check establishes failure, never the locator."""
    primary = _device(mismatch)
    rows = [_device(m) for m in (trace or [])[:720]]
    if primary not in rows:
        rows.append(primary)
    rows.sort(key=lambda x: (x["row"]["step"], x["row"]["rank"], x["label"]["field"]))
    if any(not bad(r["row"]) for r in rows):
        raise ValueError("invalid failure trace")
    context = dict(coverage="failed_metrics_only", ranks=sorted({r["row"]["rank"] for r in rows}))
    for i, record in enumerate(rows):
        record["row"]["order"] = i
    return dict(origin="npu", primary=primary, context=context, rows=rows)


def bad(row):
    return bool(row["structural"] or row["delta"] > row["tolerance"])


def assess(source, data):
    """Reject both permissive and over-sensitive locators. Check generalization off trace."""
    rows = [item["row"] for item in data["rows"]]
    seed = rows[0]
    controls = [dict(seed, order=47, structural=0, delta=0., tolerance=0.),
                dict(seed, order=3, structural=0, delta=.125, tolerance=.125),
                dict(seed, order=71, structural=0, delta=.0625, tolerance=.125),
                dict(seed, order=2, structural=0, delta=.126, tolerance=.125),
                dict(seed, order=3, structural=0, delta=1e-14, tolerance=0.),
                dict(seed, order=29, structural=1, delta=0., tolerance=0.)]
    full = rows + controls
    scores = run(source, full + full[::-1])
    if scores[:len(full)] != scores[len(full):][::-1]:
        raise ValueError("inconsistent replay")
    for row, score in zip(full, scores):
        if bool(score) != bad(row):
            raise ValueError(f"counterexample {row}: score must be positive only for structural or delta > tolerance")
    failed = [i for i, score in enumerate(scores[:len(rows)]) if score > 0]
    winner = max(failed, key=scores.__getitem__)
    return dict(method=digest(source), first=data["rows"][failed[0]], priority=data["rows"][winner],
                failures=len(failed), checked=len(rows), controls=len(controls), replay=True)


def _read(root, name, limit):
    file = root / name
    if file.resolve() != file or not file.is_file() or file.stat().st_size > limit:
        raise ValueError("invalid skill file")
    return file.read_bytes().decode("utf8")


def _name(source, field):
    return "accuracy-" + digest(f"accuracy-v1\nnpu\n{field}\n{source}")[:24]


# Keep the signed text stable so existing NPU locator receipts remain usable.
def _document(name, field):
    return f"""---
name: {name}
description: 在 Graph RSI 的 npu 实验中定位 {field} 精度异常，复查修复结果。
---

# 精度异常定位

1. 读取本次失败记录，用 query_trace 检查覆盖范围和缺失项。
2. 用 run_locator 重新解释 scripts/score.py。核对误差、容差边界、结构异常和反序重放。
3. 区分最早观测差异和最高优先级。CPU 只比较可匹配节点，NPU 只提供卡、步和观测项。
4. 缩小改图范围并复测。receipt.json 记录历史数值证据，不能替代当前验收或说明性能收益。
"""


def _seal(data):
    return json_sha({k: v for k, v in data.items() if k != "seal"})


class AccuracyLibrary:
    def __init__(self, path):
        self.path = Path(path).absolute()

    def check(self):
        if self.path.resolve() != self.path or (self.path.exists() and not self.path.is_dir()):
            raise ValueError("请使用独立且无链接的分析 Skill 目录")

    def recall(self, field):
        self.check()
        found = {}
        for folder in sorted(self.path.glob("accuracy-*")):
            try:
                source = _read(folder, "scripts/score.py", 4096)
                name = _name(source, field)
                if folder.name != name:
                    continue
                doc = _document(name, field)
                receipt = json.loads(_read(folder, "receipt.json", 16384))
                if (_read(folder, "SKILL.md", 4096) != doc or receipt["origin"] != "npu"
                        or receipt["field"] != field or receipt["skill"] != digest(doc)
                        or receipt["method"] != digest(source) or receipt["seal"] != _seal(receipt)
                        or receipt["repair"]["validated"] is not True
                        or receipt["repair"]["failed_sha"] == receipt["repair"]["fixed_sha"]):
                    continue
                found[name] = dict(source=source, instructions=doc)
                if len(found) == 4:
                    break
            except (OSError, TypeError, KeyError, ValueError, RecursionError, RuntimeError):
                continue
        return found

    def publish(self, source, field, checks, repair):
        if (checks["method"] != digest(source) or not checks["replay"] or not repair["validated"]
                or repair["failed_sha"] == repair["fixed_sha"]):
            raise ValueError("missing repair evidence")
        self.check()
        self.path.mkdir(parents=True, exist_ok=True)
        name = _name(source, field)
        target = self.path / name
        if target.exists():
            if name not in self.recall(field):
                raise ValueError("existing accuracy skill failed integrity check")
            return name
        doc = _document(name, field)
        receipt = dict(origin="npu", field=field, method=digest(source), skill=digest(doc),
                       checks=checks, repair=repair)
        receipt["seal"] = _seal(receipt)
        with TemporaryDirectory(dir=self.path, prefix=".accuracy-") as tmp:
            folder = Path(tmp)
            (folder / "scripts").mkdir()
            (folder / "scripts/score.py").write_bytes(source.encode())
            (folder / "SKILL.md").write_bytes(doc.encode())
            save(folder / "receipt.json", receipt)
            folder.rename(target)
        return name


_TESTS = {
    "preserve_accumulation": "保留原有梯度累加边界和归约顺序，缩小改图范围，复测输入和权重梯度。",
    "narrow_forward": "缩小前向改图范围，检查转换、广播、别名及舍入顺序，逐步对比损失。",
    "check_update": "保留原有参数更新顺序，检查同步和张量释放，复测更新后的参数。",
    "check_collective": "核对各卡通信组、等待点和归约顺序，使用相同输入重测。",
    "collect_evidence": "证据不足，保持父版，先补充对照测量。"
}


def _sha(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


class Accuracy:
    def __init__(self, args):
        root = args.out.resolve()
        self.out = root / "accuracy"
        self.library = AccuracyLibrary(args.accuracy_skills or root / "accuracy-skills")
        self.library.check()
        self.limit = args.accuracy_steps
        self.pending = None
        self.last = None
        self.count = 0

    def _investigate(self, team, folder, data):
        primary = data["primary"]
        field = primary["label"]["field"]
        skills = self.library.recall(field)
        trace = []
        checked = source = reused = None
        inspected = queried = requested = False
        for i in range(self.limit):
            seconds_left()
            view = dict(mode="accuracy", origin=data["origin"], remaining=self.limit - i, primary=primary,
                        trace=trace, skills=skills, validated=checked, requested_save=requested)
            answer = team.ask("optimizer", team.sessions["optimizer"]["log"]["turns"] + 1, view)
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

    def diagnose(self, team, case, mismatch, trace):
        self.pending = None
        self.count += 1
        folder = self.out / f"{self.count:04}"
        folder.mkdir(parents=True)
        try:
            with until(team.deadline):
                data = project(mismatch, trace)
                save(folder / "input.json", dict(case=case, **data))
                result, source = self._investigate(team, folder, data)
                if result["requested_save"] and _sha(case["sha"]) and case.get("target"):
                    self.pending = dict(case=case, data=data, source=source, checked=result["validation"],
                                        folder=folder, field=data["primary"]["label"]["field"])
        except BudgetExpired:
            raise
        except (ValueError, KeyError, TypeError, IndexError, OverflowError, OSError, RuntimeError) as exc:
            result = dict(status="unavailable", error=type(exc).__name__)
        self.last = dict(trial=case["id"], origin="npu", **result)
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
                feedback["skill"] = self.library.publish(pending["source"], pending["field"], checked, repair)
            except BudgetExpired:
                raise
            except (ValueError, OSError, RuntimeError):
                feedback["storage_error"] = "not_saved"
        save(pending["folder"] / "feedback.json", feedback)
        self.last = None
        return feedback

    def device(self, team, event, anchor, failure, verification):
        if event.get("failure") == "numerical_mismatch":
            case = dict(id=event["id"], parent=event["parent"], sha=event["sha256"], target=anchor)
            return self.diagnose(team, case, event.get("mismatch"), failure.get("accuracy_trace"))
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
