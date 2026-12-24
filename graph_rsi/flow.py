"""Serial five-feature loop. Only an approved, measured patch advances the baseline."""

import re

from .agents import ask, save
from .experiment import benchmark, git, head, promote, scope_error, snapshot


def title(feature):
    return re.sub(r"^\d+[.、)）]\s*", "", feature["title"].strip().casefold())


def required_fixes(findings, decisions):
    ids = [d["id"] for d in decisions]
    if len(ids) != len(findings) or set(ids) != {item["id"] for item in findings}:
        raise ValueError("Lead 必须恰好裁决每条检视意见一次")
    reasons = {d["id"]: d["reason"] for d in decisions if d["required"]}
    return [dict(item, lead_reason=reasons[item["id"]]) for item in findings if item["id"] in reasons]


def try_design(best, feature, directory, args, context):
    base, src = head(best), directory / "src"
    directory.mkdir()
    git(best, "worktree", "add", "--detach", "-q", str(src), base)
    save(directory / "feature.json", feature)
    history, fixes = [], []
    previous = b""
    misses = reviews = 0
    # A gain on the last performance attempt must still leave room for review fixes.
    while misses < args.attempts and reviews < args.attempts:
        number = len(history) + 1
        trial = directory / f"try-{number}"
        trial.mkdir()
        dev = ask("develop", src, trial, **context, feature=feature, base=base,
                  history=history, required_fixes=fixes)
        patch = snapshot(src, base)
        (trial / "change.patch").write_bytes(patch)
        error = scope_error(src)
        if not dev["ready"]:
            error = f"开发尚未完成验证准备。{dev['limitations']}"
        elif patch == previous and not error:
            error = "候选与上次相同，请根据反馈修改后重新送测"
        if error:
            result = dict(passed=False, reason=error)
        else:
            previous = patch
            result = benchmark(best, src, args.config, trial, args.min_gain)
            if snapshot(src, base) != patch:
                raise RuntimeError("训练过程中候选发生变化，测量作废")
        save(trial / "result.json", result)
        history.append(dict(attempt=number, developer=dev, result=result, measurements=str(trial)))
        if not result["passed"]:
            misses += 1
            continue

        evidence = dict(**context, feature=feature, base=base, developer=dev, result=result,
                        measurements=str(trial), required_fixes=fixes)
        review = ask("review", src, trial, **evidence)
        # A silent re-review cannot close a previously confirmed problem.
        findings = fixes + [dict(id=f"R{number}-{i}", **item) for i, item in enumerate(review["findings"], 1)]
        decisions = ask("adjudicate", src, trial, **evidence, inspection=review["inspection"],
                        findings=findings)["decisions"]
        fixes = required_fixes(findings, decisions)
        save(trial / "required.json", fixes)
        if not fixes:
            commit = promote(best, src, base, patch, feature["title"])
            return dict(accepted=True, commit=commit, trial=number, result=result)
        reviews += 1

    limits = ask("diagnose", src, directory, **context, feature=feature, history=history,
                 required_fixes=fixes)
    return dict(accepted=False, limits=limits, attempts=history, required_fixes=fixes)


def run(best, args):
    out = args.out
    context = dict(recipe=args.config.read_text(encoding="utf-8"), min_gain=args.min_gain)
    args.config = out / "recipe.yaml"
    args.config.write_text(context["recipe"], encoding="utf-8")
    evidence = args.evidence.read_text(encoding="utf-8") if args.evidence else ""
    plan = ask("plan", best, out, **context, evidence=evidence, revision=head(best))["features"]
    seen = {title(f) for f in plan}
    if len(plan) != 5 or len(seen) != 5 or "" in seen:
        raise ValueError("Lead 必须按优先级给出恰好五项不同特性")
    if args.plan_only:
        return 0

    summary = dict(original=head(best), best=head(best), accepted=[], pending=[])
    for slot, feature in enumerate(plan, 1):
        failures = []
        for revision in range(args.redesigns + 1):
            directory = out / f"feature-{slot}-v{revision}"
            print(f"[{slot}/5] {feature['title']}  v{revision}", flush=True)
            outcome = try_design(best, feature, directory, args, context)
            if outcome["accepted"]:
                summary["best"] = outcome["commit"]
                summary["accepted"].append(dict(slot=slot, feature=feature, **outcome))
                (out / "accepted.patch").write_bytes(git(best, "diff", "--binary", summary["original"], "HEAD"))
                break

            failures.append(dict(feature=feature, limits=outcome["limits"]))
            redesign = ask("redesign", best, directory, **context, evidence=evidence,
                           plan=plan, progress=summary, failures=failures, latest=outcome)
            feature = redesign["feature"]
            if not title(feature) or title(feature) in seen:
                raise ValueError("重设计必须提出不同的特性")
            seen.add(title(feature))
        else:
            summary["pending"].append(dict(slot=slot, failures=failures, next=redesign))
        save(out / "summary.json", summary)
    return 1 if summary["pending"] else 0
