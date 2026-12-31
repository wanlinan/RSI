"""Persistent Leader -> Developer -> Reviewer -> Leader workflow."""
import errno
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
from uuid import uuid4

import convergence
import metrics
import verification


def obj(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def many(item):
    return dict(type="array", items=item)


STR, BOOL = dict(type="string"), dict(type="boolean")
REQ = obj(id=STR, description=STR, acceptance_criteria=many(STR), sources=many(STR))
ACCEPTANCE_REVIEW = obj(objective_covered=BOOL, summary=STR, checks=many(obj(id=STR, passed=BOOL, evidence=STR)))
FINDING = obj(id=STR, location=STR, issue=STR, evidence=STR, suggestion=STR)
BLOCKER = obj(kind=dict(type="string", enum=["implementation", "resource", "information"]),
              detail=STR, evidence=STR, next_step=STR)
ROLES = dict(analyze="leader", develop="developer", triage="leader", review="reviewer", decide="leader",
             design="developer", design_review="reviewer", plan="leader")


def choice(*values):
    return dict(type="string", enum=list(values))


SCHEMAS = {
    "analyze": obj(requirements=many(REQ), constraints=many(STR)),
    "triage": obj(action=choice("continue", "pause"), summary=STR, blockers=many(BLOCKER), constraints=many(STR)),
    "design": obj(approach=STR, interfaces=many(STR), unsupported=many(STR), tests=many(STR)),
    "design_review": obj(risks=many(STR), counterexamples=many(STR), recommendation=STR),
    "plan": obj(strategy=choice("proceed", "redesign", "restrict", "revert", "split", "pause"),
                guidance=STR, public_paths=many(STR)),
    "develop": obj(status=choice("passed", "blocked"), report=dict(type=["string", "null"])),
    "review": obj(report=STR, scope_changed=BOOL,
                  findings=many(obj(**FINDING["properties"], severity=choice("P0", "P1", "P2", "P3"),
                                    blocking=BOOL, root_cause=STR, origin=choice("existing", "new", "regression"),
                                    reproducer=STR)),
                  rechecks=many(obj(id=STR, passed=BOOL, evidence=STR))),
    "decide": obj(action=choice("complete", "repair", "revise", "redesign"), summary=STR,
                  acceptance_review=ACCEPTANCE_REVIEW,
                  decisions=many(obj(id=STR, action=choice("fix", "reject", "defer", "merge", "restrict", "revert"),
                                     reason=STR, requirement_ids=many(STR), merge_into=STR)),
                  resolutions=many(obj(id=STR, verified=BOOL, test_ids=many(STR), reason=STR))),
}


def validate(value, schema, key="response"):
    kind = schema["type"]
    if kind == ["string", "null"]:
        if value is None:
            return
        kind = "string"
    if kind == "object" and type(value) is dict and value.keys() == schema["properties"].keys():
        for k, spec in schema["properties"].items():
            validate(value[k], spec, f"{key}.{k}")
    elif kind == "array" and type(value) is list:
        for i, child in enumerate(value):
            validate(child, schema["items"], f"{key}[{i}]")
    elif kind == "string" and type(value) is str and value.strip() and value in schema.get("enum", [value]):
        return
    elif kind == "boolean" and type(value) is bool:
        return
    else:
        raise ValueError(f"Invalid {key}, expected {kind}")


def validate_reply(stage, answer):
    # Strict CLI schemas use null for an absent note. Store only meaningful fields.
    if stage == "develop" and isinstance(answer, dict):
        answer = {"report": None, **answer}
    validate(answer, SCHEMAS[stage])
    if stage == "develop" and answer["report"] is None:
        if answer["status"] == "blocked":
            raise ValueError("A blocked submission needs a report with evidence and next steps")
        del answer["report"]
    return answer


def ids(rows):
    keys = {r["id"] for r in rows}
    if len(keys) != len(rows) or any(k != k.strip() for k in keys):
        raise ValueError("Duplicate or invalid ID")
    return keys


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    tmp = path.with_name("." + uuid4().hex)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def git(repo, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0")
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "core.fsmonitor=false",
         "-c", "core.untrackedCache=false", *args], cwd=repo, env=env)


def check_directory(path):
    mode = path.lstat().st_mode
    if not stat.S_ISDIR(mode) or getattr(path, "is_junction", lambda: False)():
        raise ValueError(f"Invalid directory: {path}")


def check_tree(path, *, project=False):
    """Reject links and special files before staging or copying a role's output."""
    check_directory(path)
    for item in path.iterdir():
        info = item.lstat()
        if item.name.lower() == ".git":
            if not project or not stat.S_ISDIR(info.st_mode) or getattr(item, "is_junction", lambda: False)():
                raise ValueError(f"Unexpected Git metadata: {item}")
        elif stat.S_ISDIR(info.st_mode):
            check_tree(item)
        elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Unsafe file: {item}")


def export_tree(repo, target):
    if any(row[:6] not in (b"100644", b"100755") for row in git(repo, "ls-files", "-s", "-z").split(b"\0") if row):
        raise ValueError("Only regular Git files are supported")
    target.mkdir()
    git(repo, "checkout-index", "--all", "--prefix=" + target.as_posix() + "/")


def copy_acceptance(source, target, *, include_plan=True):
    """Copy the test definition only. Reports and run evidence stay separate."""
    for sub in ("scripts", "configs"):
        shutil.copytree(source / sub, target / sub)
    if include_plan:
        shutil.copyfile(source / "plan.json", target / "plan.json")


def snapshot(dev, folder, state, request, answer):
    base = state["base"]
    number = folder.name
    repo = dev / "workspace/project"
    evidence = dev / "experiments" / number
    check_directory(dev / "workspace")
    check_directory(dev / "experiments")
    check_tree(repo, project=True)
    check_tree(dev / "acceptance")
    check_tree(evidence)
    passed = answer["status"] == "passed"
    checks = verification.collect(dev, request, ids(state["registry"])) if passed else []
    answer = dict(answer, checks=checks)
    if not (repo / ".git").is_dir() or git(repo, "rev-parse", "HEAD").decode().strip() != base:
        raise ValueError("Developer changed the Git baseline")
    git(repo, "add", "-A")
    export_tree(repo, folder / "project")
    patch = git(repo, "diff", "--cached", "--binary", "--full-index", "--no-ext-diff",
                "--no-textconv", "--no-renames", base, "--")
    (folder / "candidate.patch").write_bytes(patch)
    if passed:
        previous = state.get("tree", base)
        opts = ("diff", "--cached", "--no-ext-diff", "--no-textconv", "--no-renames")
        delta = git(repo, *opts, "--binary", "--full-index", previous, "--")
        (folder / "incremental.patch").write_bytes(delta)
        paths = git(repo, *opts, "--name-only", "-z", previous, "--")
        convergence.set_scope(state, [os.fsdecode(p) for p in paths.split(b"\0") if p])
        state["tree"] = git(repo, "write-tree").decode().strip()
    copy_acceptance(dev / "acceptance", folder / "acceptance", include_plan=passed)
    if passed:
        attempt = verification.output_dir(dev, request)
        shutil.copytree(attempt, folder / "evidence" / attempt.name)
    else:
        shutil.copytree(evidence, folder / "evidence")
    save(folder / "development.json", answer)


def copy_delivery(folder, delivery, stage, attempt):
    """Build a read-only handoff without the Developer's request or earlier verdicts."""
    delivery.mkdir()
    shutil.copytree(folder / "project", delivery / "project")
    shutil.copyfile(folder / "candidate.patch", delivery / "candidate.patch")
    copy_acceptance(folder / "acceptance", delivery / "acceptance", include_plan=stage != "triage")
    if stage != "triage":
        shutil.copyfile(folder / "incremental.patch", delivery / "incremental.patch")
    if stage == "review":
        return
    # The archive retains generated checks. Leader uses the actual results and logs.
    development = load(folder / "development.json")
    save(delivery / "development.json", {k: development[k] for k in ("status", "report") if k in development})
    if stage == "triage":
        shutil.copytree(folder / "evidence", delivery / "evidence")
    else:
        evidence = Path("evidence") / f"attempt-{attempt:03d}"
        shutil.copytree(folder / evidence, delivery / evidence)
        shutil.copyfile(folder / "review.json", delivery / "review.json")


def leader_files(stage, attempt):
    """Role-relative references. The canonical requirements are mounted from public/."""
    files = dict(requirements_path="public/requirements_registry.json",
                 development_path="inbox/delivery/development.json")
    if stage == "decide":
        files.update(review_path="inbox/delivery/review.json",
                     results_path=f"inbox/delivery/evidence/attempt-{attempt:03d}/results.json")
    return files


def upgrade_checkpoint(out, state):
    """Convert a pre-plan run once. Keep its workspace, history and requirement IDs."""
    runtime = out / "controller/runtime.json"
    settings = load(runtime).get("policy", {}) if runtime.exists() else {}
    convergence.initialize(state, settings)
    if state["stage"] == "export" or state["status"] == "completed":
        return  # An approved delivery can still be exported offline.
    # Old role replies use different schemas and cannot certify a new candidate.
    state.pop("pending", None)
    if state["previous_result"]:
        state["previous_result"].pop("checks", None)
    if state["stage"] in ("review", "decide"):
        state.update(stage="develop", direction="保留当前代码，在送审前生成验收计划并重新验证。")
    known = ids(state["registry"])
    for n in range(1, state["round"]):
        folder = out / "deliveries" / f"round-{n:03d}"
        decision = load(folder / "decision.json")
        accepted = {d["id"]: d["reason"] for d in decision["decisions"] if d["accept"]}
        for row in load(folder / "review.json")["findings"]:
            key = row["id"]
            if key not in accepted:
                continue
            refs = [r["id"] for r in decision["requirements"] if key in r["sources"]]
            if not refs or not set(refs) <= known:
                raise ValueError("Cannot recover the requirement for a historical finding")
            name = f"v{n}/{key}"
            state["findings"].append(dict(row, id=name, root_cause=name, status="open", reason=accepted[key],
                                          requirement_ids=refs, severity="unknown", blocking=True,
                                          reproducer=row["evidence"], revision=n, disposition="fix"))
    state["revision"] = state["round"] - 1


def register_requirements(state, answer):
    reqs = answer["requirements"]
    if not ids(reqs) or any(not r["acceptance_criteria"] or r["sources"] for r in reqs):
        raise ValueError("Initial requirements need unique IDs, nonempty criteria and no finding sources")
    state.update(registry=reqs, requirements=reqs, regression=[],
                 constraints=list(dict.fromkeys(answer["constraints"])))


def apply_triage(state, answer):
    """Triage blockers without growing the product requirements."""
    if not answer["blockers"]:
        raise ValueError("Leader must identify the blocking issues and cite evidence")
    if answer["action"] == "pause":
        if (answer["constraints"]
                or any(row["kind"] == "implementation" for row in answer["blockers"])):
            raise ValueError("Only outstanding resource or information needs can justify a pause")
        state["status"] = "paused"
    else:
        state["constraints"] = list(dict.fromkeys(state["constraints"] + answer["constraints"]))
    state["previous_result"]["triage"] = answer
    state["attempt"] += 1
    state["stage"] = "develop"
    state["direction"] = answer["summary"]
    if state["attempt"] > state["policy"]["max_attempts"]:
        state.update(round=state["round"] + 1, attempt=1, stage="design", dispatch="redesign",
                     reasons=["blocked_attempt_limit"])


def start(source, task, out, rounds, resources, ask, *, runtime=None):
    source, out = Path(source).resolve(), Path(out).resolve()
    if rounds < 1 or any(out.iterdir()):
        raise ValueError("Use a positive round limit and an empty output directory")
    validate(task, obj(requirement=STR))
    (out / "controller").mkdir(mode=0o700)
    setup = metrics.Stage(out, "setup")
    try:
        _initialize(source, task, out, resources, runtime)
    except (Exception, KeyboardInterrupt):
        setup.record["status"] = "error"
        raise
    finally:
        setup.finish()
    return resume(out, ask, rounds)


def _initialize(source, task, out, resources, runtime):
    if runtime is not None:
        save(out / "controller/runtime.json", runtime)
    (out / "deliveries").mkdir()
    public = out / "public"
    public.mkdir()
    save(public / "objective.json", task)
    save(public / "resources.json", resources)
    save(public / "requirements_registry.json", [])
    for role in set(ROLES.values()):
        root = out / "agents" / role
        root.mkdir(mode=0o700, parents=True)
        for name in ("inbox", "outbox", "memory", "public", "workspace"):
            (root / name).mkdir()
    dev = out / "agents/developer"
    for name in ("acceptance/scripts", "acceptance/configs", "experiments"):
        (dev / name).mkdir(parents=True)
    project = dev / "workspace/project"
    base = git(source, "rev-parse", "--verify", "HEAD").decode().strip()
    git(source, "clone", "-q", "--no-local", "--no-checkout", "--", str(source), str(project))
    git(project, "remote", "remove", "origin")
    git(project, "checkout", "-q", "--detach", base)
    export_tree(project, public / "baseline")
    state = dict(base=base, round=1, attempt=1, stage="analyze", status="ready",
                 registry=[], constraints=[], previous_result=None)
    convergence.initialize(state, (runtime or {}).get("policy", {}))
    save(out / "controller/state.json", state)


def check_final(out, number):
    """A stopped export may have completed the atomic rename before saving state."""
    final = out / "final"
    check_directory(final)
    for name in ("project", "acceptance", "acceptance/scripts", "acceptance/configs",
                 "evidence", "review_history", f"review_history/{number}"):
        check_directory(final / name)
    files = ["accepted.patch", "summary.md", f"review_history/{number}/decision.json"]
    if (out / "deliveries" / number / "acceptance/plan.json").is_file():
        files.append("evidence/self-test.md")
    for name in files:
        if not stat.S_ISREG((final / name).lstat().st_mode):
            raise ValueError("Invalid final export")
    decision = load(final / "review_history" / number / "decision.json")
    if (decision.get("completed") is not True
            or decision != load(out / "deliveries" / number / "decision.json")
            or (final / "summary.md").read_text(encoding="utf-8").strip() != decision["summary"].strip()):
        raise ValueError("Final export does not match the Leader decision")


def _publish(out, folder, summary):
    final = out / "final"
    if final.exists():
        check_final(out, folder.name)
        return
    tmp = out / "controller" / uuid4().hex
    tmp.mkdir()
    for item in ("project", "acceptance", "evidence"):
        shutil.copytree(folder / item, tmp / item)
    # Legacy approved exports may predate verification plans.
    if (tmp / "acceptance/plan.json").is_file():
        verification.report(tmp, load(folder / "requirements.json"), load(folder / "development.json"))
    shutil.copyfile(folder / "candidate.patch", tmp / "accepted.patch")
    for item in sorted((out / "deliveries").glob("round-*")):
        history = tmp / "review_history" / item.name
        history.mkdir(parents=True)
        for path in item.glob("*.json"):
            shutil.copyfile(path, history / path.name)
        for attempt in sorted((out / "blockers" / item.name).glob("attempt-*")):
            (history / attempt.name).mkdir()
            for path in attempt.glob("*.json"):
                shutil.copyfile(path, history / attempt.name / path.name)
        for attempt in sorted((out / "attempts" / item.name).glob("attempt-*")):
            target = history / "revisions" / attempt.name
            target.mkdir(parents=True)
            for path in attempt.glob("*.json"):
                shutil.copyfile(path, target / path.name)
    if (out / "controller/findings.json").is_file():
        shutil.copyfile(out / "controller/findings.json", tmp / "findings.json")
    if (out / "designs").is_dir():
        shutil.copytree(out / "designs", tmp / "review_history/designs")
    (tmp / "summary.md").write_text(summary + "\n", encoding="utf-8")
    tmp.rename(final)


def prepare_revision(out, folder):
    """Keep reviewed attempts separate from partial writes during crash recovery."""
    if folder.exists():
        if (folder / "decision.json").is_file():
            old = load(folder / "requirements.json").get("attempt", 1)
            archive = out / "attempts" / folder.name / f"attempt-{old:03d}"
            archive.parent.mkdir(parents=True, exist_ok=True)
        else:
            archive = out / "controller" / f"{folder.name}-{uuid4().hex}"
        folder.rename(archive)
    folder.mkdir()


def prepare_request(state, stage, request):
    request["attempt"] = state["attempt"]
    interval = state["policy"]["reset_every"]
    if interval:
        request["context_window"] = (state["round"] - 1) // interval
    if stage == "review":
        request.update(convergence.review_request(state))
    elif stage == "design_review":
        request["proposal"] = state["proposal"]
    elif stage == "plan":
        request.update(work=convergence.work(state), proposal=state["proposal"], critique=state["critique"])
    elif stage in ("develop", "design", "decide"):
        request["work"] = convergence.work(state)
        if stage == "decide":
            request.update(mode=state["mode"], revision=state["revision"], shared_changes=state["shared_changes"])
        if stage == "develop":
            request["previous_result"] = state["previous_result"]
            request["mode"] = state["dispatch"]


def resume(out, ask, rounds):
    out = Path(out).resolve()
    path = out / "controller/state.json"
    public, deliveries = out / "public", out / "deliveries"
    state = load(path)
    statuses = {"ready", "running", "blocked", "paused", "error", "round_limit", "budget_limit", "completed"}
    if (rounds < 1 or not isinstance(state, dict) or state.get("stage") not in (*SCHEMAS, "export")
            or type(state.get("round")) is not int or state["round"] < 1
            or type(state.get("attempt", 1)) is not int or state.get("attempt", 1) < 1
            or state.get("status") not in statuses):
        raise ValueError("Invalid controller state or round limit")
    state.setdefault("attempt", 1)
    if "policy" not in state:
        upgrade_checkpoint(out, state)
        save(path, state)
    if state["status"] == "blocked":  # Upgrade an interrupted pre-triage run.
        state.update(stage="triage", status="ready")
        save(path, state)
    objective = load(public / "objective.json")["requirement"]
    while state["status"] != "completed":
        n, stage = state["round"], state["stage"]
        timer = metrics.Stage(out, stage, n, state["attempt"])
        before = load(path)
        save(public / "requirements_registry.json", state["registry"])
        save(out / "controller/findings.json", state["findings"])
        budget = state["policy"]["budget_seconds"]
        if (stage != "export" and budget and state["spent"] >= budget and
                not (state.get("pending") and
                     (out / "controller" / f"reply-{state['pending']}.json").is_file())):
            save(path, dict(state, status="budget_limit"))
            return 1
        if n > rounds:
            save(path, dict(state, status="round_limit"))
            return 1
        number = f"round-{n:03d}"
        folder = deliveries / number
        ticket = state.pop("pending", None) or uuid4().hex
        if not isinstance(ticket, str) or len(ticket) != 32 or not all(c in "0123456789abcdef" for c in ticket):
            raise ValueError("Invalid pending role call")
        timer.record["ticket"] = ticket
        try:
            save(path, dict(state, status="running", pending=ticket))
            state.pop("error", None)
            state["status"] = "ready"
            if stage == "export":
                _publish(out, folder, load(folder / "decision.json")["summary"])
                save(path, dict(state, status="completed"))
                return 0
            root = out / "agents" / ROLES[stage]
            inbox = root / "inbox"
            delivery = inbox / "delivery"
            # Planning and design reviews must not inherit the previous candidate's files.
            if root.name in ("leader", "reviewer") and delivery.exists():
                shutil.rmtree(delivery)
            request = dict(round=n, objective=objective)
            references = {}
            if stage == "develop":
                prepare_revision(out, folder)
                (root / "experiments" / number).mkdir(exist_ok=True)
                request.update(requirements=state["requirements"], regression_requirements=state["regression"],
                               constraints=state["constraints"])
            elif stage in ("triage", "review", "decide"):
                if stage == "triage":
                    # Preserve the complete interrupted snapshot even on a failed Leader call.
                    archive = out / "blockers" / number / f"attempt-{state['attempt']:03d}"
                    if not archive.exists():
                        archive.parent.mkdir(parents=True, exist_ok=True)
                        folder.rename(archive)
                    folder = archive
                request["delivery"] = "inbox/delivery/"
                copy_delivery(folder, delivery, stage, state["attempt"])
                if stage in ("triage", "decide"):
                    files = leader_files(stage, state["attempt"])
                    request.update(constraints=state["constraints"], **files)
                    # Only the private receipt needs hashes for crash recovery.
                    references = {key: verification.digest((out if path.startswith("public/") else root) / path)
                                  for key, path in files.items()}
            prepare_request(state, stage, request)
            if stage == "develop":
                save(folder / "requirements.json", request)
            save(inbox / "request.json", request)
            # A disk interruption after a validated answer must not repeat the role
            # (in particular, a potentially expensive Developer training turn).
            receipt = out / "controller" / f"reply-{ticket}.json"
            if receipt.exists():
                timer.record["reused_reply"] = True
                record = load(receipt)
                if (record["stage"] != stage or record["request"] != request
                        or record.get("references", {}) != references):
                    raise ValueError("Pending reply does not match the current stage")
                answer = record["answer"]
            else:
                answer = timer.invoke(ask, root, load(inbox / "request.json"), SCHEMAS[stage], state)
            answer = validate_reply(stage, answer)
            if not receipt.exists():
                save(receipt, dict(stage=stage, request=request, references=references, answer=answer))
            if stage == "analyze":
                register_requirements(state, answer)
                state["stage"] = "design" if state["policy"]["design_review"] else "develop"
            elif stage in ("design", "design_review", "plan"):
                design_dir = out / "designs" / number
                design_dir.mkdir(exist_ok=True, parents=True)
                save(design_dir / (stage + ".json"), answer)
                if stage == "design":
                    state.update(proposal=answer, stage="design_review")
                elif stage == "design_review":
                    state.update(critique=answer, stage="plan")
                elif answer["strategy"] == "pause":
                    state.update(status="paused", direction=answer["guidance"])
                else:
                    state["policy"]["public_paths"] = sorted(set(
                        state["policy"]["public_paths"] + answer["public_paths"]))
                    state.update(stage="develop", design=answer, root_streak={}, failure_streak={}, last_blockers=0)
                    state.pop("proposal")
                    state.pop("critique")
            elif stage == "develop":
                snapshot(root, folder, state, request, answer)
                timer.record["status"] = answer["status"]
                state["previous_result"] = dict(round=n, workspace="workspace/project/", **answer)
                state["stage"] = "triage" if answer["status"] == "blocked" else "review"
            elif stage == "triage":
                apply_triage(state, answer)
                save(folder / "triage.json", answer)
            elif stage == "review":
                ids(answer["findings"])
                if not convergence.review_complete(state, answer):
                    save(folder / "incremental-review.json", answer)
                else:
                    save(folder / "review.json", answer)
                    state["stage"] = "decide"
            elif stage == "decide":
                review = load(root / request["review_path"])
                results = load(root / request["results_path"])
                convergence.decide(state, review, answer, results["checks"])
                if state["stage"] == "review":
                    # Even a rejected false positive must not bypass the full release review.
                    save(folder / "incremental-review.json", review)
                    save(folder / "incremental-decision.json", answer)
                else:
                    save(folder / "decision.json", dict(answer, completed=state["stage"] == "export",
                                                        outcome=convergence.status(state)))
            save(path, state)
            if state["status"] == "paused":
                timer.record["status"] = "paused"
                return 1
        except (Exception, KeyboardInterrupt) as exc:
            timer.record["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
            # Rejected outputs must be corrected by the role on an explicit resume.
            before.update(spent=state["spent"], attempt_seconds=state.get("attempt_seconds", 0))
            before.pop("pending", None)
            if isinstance(exc, KeyboardInterrupt) or (isinstance(exc, OSError) and exc.errno in {
                    errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC), errno.EIO, errno.EINTR}):
                before["pending"] = ticket
            save(path, dict(before, status="error", error=str(exc) or type(exc).__name__))
            raise
        finally:
            timer.finish()
    return 0
