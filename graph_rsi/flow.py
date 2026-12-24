"""Profile the accepted base, then let the developer plan and iterate."""
import fcntl
import hashlib
import json

from .agents import ACTIONS, ask, save
from .experiment import benchmark, git, head, promote, scope_error, snapshot
from .profiling import profile_baseline


def required_fixes(findings, decisions):
    ids = [d["id"] for d in decisions]
    if len(ids) != len(findings) or set(ids) != {item["id"] for item in findings}:
        raise ValueError("Lead 必须恰好裁决每条检视意见一次")
    reasons = {d["id"]: d["reason"] for d in decisions if d["required"]}
    return [dict(item, lead_reason=reasons[item["id"]]) for item in findings if item["id"] in reasons]


def record_experiment(ledger, trial, feature, base, recipe_hash, patch, result, status, **extra):
    """Publish measurements and references, never a role's transcript or prompt."""
    entry = dict(feature=feature["title"], base=base, recipe_sha256=recipe_hash,
                 patch_sha256=hashlib.sha256(patch).hexdigest(), directory=str(trial),
                 status=status, result=result, **extra)
    save(trial / "experiment.json", entry)
    with ledger.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def run_task(best, feature, slot, directory, args, context):
    base = head(best)
    name = f"feature-{slot}"
    directory.mkdir()
    src = args.out / "work" / name
    git(best, "worktree", "add", "--detach", "-q", str(src), base)
    profile_dir = directory / "baseline"
    profile = profile_baseline(best, args.config, profile_dir)
    if head(best) != base or git(best, "status", "--porcelain"):
        raise RuntimeError("基线采样改变了工作树，已停止")
    save(profile_dir / "base.json", dict(commit=base, recipe_sha256=args.recipe_hash))
    shared = dict(**context, feature=feature, base=base, profile_dir=str(profile_dir),
                  experiment_log=str(args.ledger))
    sessions = {}
    history, fixes = [], []
    measured = set()
    misses = reviews = 0
    plan = None

    def call(stage, number, **inputs):
        role = ACTIONS[stage][0]
        private = args.out / "private" / role / name / f"try-{number}"
        return ask(stage, src, private, sessions=sessions, **shared, **inputs)

    def publish(status, **extra):
        record_experiment(args.ledger, trial, feature, base, args.recipe_hash, patch, result, status, **extra)

    while not args.attempts or (misses < args.attempts and reviews < args.attempts):
        number = len(history) + 1
        trial = directory / f"try-{number}"
        trial.mkdir()
        # Re-plan on a performance miss. A review return keeps the validated plan.
        prior = dict(history=history[-8:], required_fixes=fixes)
        if plan is None:
            plan = call("plan", number, profile=profile, evidence=args.evidence, **prior)
        dev = call("develop", number, plan=plan, **prior)
        patch = snapshot(src, base)
        error = scope_error(src)
        digest = hashlib.sha256(patch).digest()
        if not dev["ready"]:
            error = "开发尚未就绪，原因保存在开发私有输出"
        elif digest in measured and not error:
            error = "该候选已送测过，请基于反馈调整方案"
        if error:
            result = dict(passed=False, reason=error)
        else:
            measured.add(digest)
            (trial / "change.patch").write_bytes(patch)
            try:
                result = benchmark(best, src, args.config, trial, args.min_gain)
                if snapshot(src, base) != patch:
                    raise RuntimeError("训练过程中候选发生变化，测量作废")
            except (OSError, RuntimeError, ValueError) as exc:
                result = dict(passed=False, reason=str(exc))
                save(trial / "result.json", result)
                publish("aborted")
                raise
        save(trial / "result.json", result)
        history.append(dict(attempt=number, result=result, measurements=str(trial)))
        if not result["passed"]:
            publish("not_ready" if error else "failed")
            plan = None
            misses += 1
            continue

        evidence = dict(result=result, measurements=str(trial), required_fixes=fixes,
                        implementation=dev["change"], checks=dev["checks"], limitations=dev["limitations"])
        try:
            review = call("review", number, **evidence)
            findings = fixes + [dict(id=f"R{number}-{i}", **item)
                                for i, item in enumerate(review["findings"], 1)]
            if findings:
                verdict = call("adjudicate", number, **evidence, inspection=review["inspection"],
                               findings=findings)
                fixes = required_fixes(findings, verdict["decisions"])
            if not fixes:
                commit = promote(best, src, base, patch, feature["title"])
        except (OSError, RuntimeError, ValueError):
            publish("review_incomplete")
            raise
        if not fixes:
            publish("accepted", commit=commit)
            return dict(accepted=True, commit=commit, trial=number, result=result)
        publish("revision_required", required_ids=[item["id"] for item in fixes])
        reviews += 1

    call("diagnose", number, history=history[-8:], required_fixes=fixes)
    diagnosis = args.out / "private" / "developer" / name / f"try-{number}" / "diagnose.json"
    return dict(accepted=False, limits=str(diagnosis), required_fixes=[fix["id"] for fix in fixes])


def run(best, args):
    out = args.out
    context = dict(recipe=args.config.read_text(encoding="utf-8"), min_gain=args.min_gain)
    args.config = out / "recipe.yaml"
    args.config.write_text(context["recipe"], encoding="utf-8")
    args.recipe_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()
    root = args.history_dir or out / "public"
    root.mkdir(exist_ok=True, parents=True)
    args.ledger = root / "history.jsonl"
    args.ledger.touch(exist_ok=True)
    public = root
    if args.history_dir:
        public = root / "runs" / out.name
        public.mkdir(parents=True)
    (out / "work").mkdir()
    for role in ("developer", "reviewer", "lead"):
        (out / "private" / role).mkdir(parents=True, mode=0o700)
    save(out / "tasks.json", dict(features=args.features))
    summary = dict(original=head(best), best=head(best), accepted=[], pending=[],
                   history=str(args.ledger), experiments=str(public))
    for slot, feature in enumerate(args.features, 1):
        print(f"[{slot}/{len(args.features)}] {feature['title']}", flush=True)
        outcome = run_task(best, feature, slot, public / f"feature-{slot}", args, context)
        entry = dict(slot=slot, feature=feature, **outcome)
        if outcome["accepted"]:
            summary["best"] = outcome["commit"]
            summary["accepted"].append(entry)
            (out / "accepted.patch").write_bytes(git(best, "diff", "--binary", summary["original"], "HEAD"))
        else:
            summary["pending"].append(entry)
        save(out / "summary.json", summary)
    return 1 if summary["pending"] else 0
