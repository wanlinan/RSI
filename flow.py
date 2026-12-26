"""Persistent Intake -> Developer -> Reviewer -> Intake workflow."""
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
from uuid import uuid4


def obj(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def many(item):
    return dict(type="array", items=item)


STR, BOOL = dict(type="string"), dict(type="boolean")
REQ = obj(id=STR, description=STR, acceptance_criteria=many(STR), sources=many(STR))
PLAN = dict(requirements=many(REQ), constraints=many(STR))
CHECK = obj(id=STR, passed=BOOL, script=STR, evidence=STR, detail=STR)
FINDING = obj(id=STR, location=STR, issue=STR, evidence=STR, suggestion=STR)
BLOCKER = obj(kind=dict(type="string", enum=["implementation", "resource", "information"]),
              detail=STR, evidence=STR, next_step=STR)
SCHEMAS = {
    "analyze": obj(**PLAN),
    "develop": obj(status=dict(type="string", enum=["passed", "blocked"]), report=STR, checks=many(CHECK)),
    "triage": obj(action=dict(type="string", enum=["continue", "pause"]), summary=STR,
                  blockers=many(BLOCKER), **PLAN),
    "review": obj(report=STR, findings=many(FINDING)),
    "decide": obj(completed=BOOL, summary=STR, decisions=many(obj(id=STR, accept=BOOL, reason=STR)), **PLAN),
}
ROLES = dict(analyze="intake", develop="developer", triage="intake", review="reviewer", decide="intake")


def validate(value, schema, key="response"):
    kind = schema["type"]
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


def verify_checks(answer, root, number, active):
    checks = answer["checks"]
    covered = ids(checks)
    if not covered <= active:
        raise ValueError("Unknown requirement ID")
    if answer["status"] == "blocked":
        return
    if covered != active or not all(row["passed"] for row in checks):
        raise ValueError("Passed requires a passing check for every active requirement")
    for row in checks:
        for key, prefix in (("script", "acceptance/scripts"), ("evidence", f"experiments/{number}")):
            value = row[key]
            path = PurePosixPath(value)
            if ("\\" in value or ":" in value or ".." in path.parts or not path.is_relative_to(prefix)
                    or not (root / path).is_file() or not (root / path).stat().st_size):
                raise ValueError(f"Missing or invalid {key} for {row['id']}")


def snapshot(dev, folder, number, base, answer, active):
    repo = dev / "workspace/project"
    evidence = dev / "experiments" / number
    check_directory(dev / "workspace")
    check_directory(dev / "experiments")
    check_tree(repo, project=True)
    check_tree(dev / "acceptance")
    check_tree(evidence)
    verify_checks(answer, dev, number, active)
    if not (repo / ".git").is_dir() or git(repo, "rev-parse", "HEAD").decode().strip() != base:
        raise ValueError("Developer changed the Git baseline")
    git(repo, "add", "-A")
    export_tree(repo, folder / "project")
    patch = git(repo, "diff", "--cached", "--binary", "--full-index", "--no-ext-diff",
                "--no-textconv", "--no-renames", base, "--")
    (folder / "candidate.patch").write_bytes(patch)
    for sub in ("scripts", "configs"):
        shutil.copytree(dev / "acceptance" / sub, folder / "acceptance" / sub)
    shutil.copytree(evidence, folder / "evidence")
    save(folder / "development.json", answer)


def schedule(state, answer, findings=None, *, extend=False):
    accepted = set()
    if findings is not None:
        if ids(answer["decisions"]) != ids(findings):
            raise ValueError("Every finding needs exactly one decision")
        accepted = {row["id"] for row in answer["decisions"] if row["accept"]}
    reqs = answer["requirements"]
    if ids(reqs) & ids(state["registry"]) or any(not row["acceptance_criteria"] for row in reqs):
        raise ValueError("New requirements need unique IDs and nonempty criteria")
    if {ref for row in reqs for ref in row["sources"]} != accepted:
        raise ValueError("Requirement sources must cover exactly the accepted findings")
    if bool(reqs) == answer.get("completed", False):
        raise ValueError("Completion requires no changes, otherwise provide next requirements")
    state["constraints"] = list(dict.fromkeys(state["constraints"] + answer["constraints"]))
    if extend:
        # Triage extends the current work. Only review can start a new round.
        state["requirements"].extend(reqs)
    else:
        state["regression"] = [r["id"] for r in state["registry"]]
        state["requirements"] = list(reqs)
    state["registry"].extend(reqs)


def apply_triage(state, answer):
    """Intake can pause only for external dependencies, or extend the current task."""
    if not answer["blockers"]:
        raise ValueError("Intake must identify the blocking issues and cite evidence")
    if answer["action"] == "pause":
        if (answer["requirements"] or answer["constraints"]
                or any(row["kind"] == "implementation" for row in answer["blockers"])):
            raise ValueError("Only outstanding resource or information needs can justify a pause")
        state["status"] = "paused"
    else:
        schedule(state, answer, extend=True)
    state["previous_result"]["triage"] = answer
    state["attempt"] += 1
    state["stage"] = "develop"


def start(source, task, out, rounds, resources, ask):
    source, out = Path(source).resolve(), Path(out).resolve()
    if rounds < 1 or any(out.iterdir()):
        raise ValueError("Use a positive round limit and an empty output directory")
    validate(task, obj(requirement=STR))
    (out / "controller").mkdir(mode=0o700)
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
    save(out / "controller/state.json", dict(base=base, round=1, attempt=1, stage="analyze", status="ready",
                                           registry=[], constraints=[], previous_result=None))
    return resume(out, ask, rounds)


def _publish(out, folder, summary):
    final = out / "final"
    if final.exists():
        return
    tmp = out / "controller" / uuid4().hex
    tmp.mkdir()
    for item in ("project", "acceptance", "evidence"):
        shutil.copytree(folder / item, tmp / item)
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
    (tmp / "summary.md").write_text(summary + "\n", encoding="utf-8")
    tmp.rename(final)


def resume(out, ask, rounds):
    out = Path(out).resolve()
    path = out / "controller/state.json"
    public, deliveries = out / "public", out / "deliveries"
    state = load(path)
    statuses = {"ready", "running", "blocked", "paused", "error", "round_limit", "completed"}
    if (rounds < 1 or not isinstance(state, dict) or state.get("stage") not in (*ROLES, "export")
            or type(state.get("round")) is not int or state["round"] < 1
            or type(state.get("attempt", 1)) is not int or state.get("attempt", 1) < 1
            or state.get("status") not in statuses):
        raise ValueError("Invalid controller state or round limit")
    state.setdefault("attempt", 1)
    if state["status"] == "blocked":  # Upgrade an interrupted pre-triage run.
        state.update(stage="triage", status="ready")
        save(path, state)
    objective = load(public / "objective.json")["requirement"]
    while state["status"] != "completed":
        before = load(path)
        n, stage = state["round"], state["stage"]
        save(public / "requirements_registry.json", state["registry"])
        if n > rounds:
            save(path, dict(state, status="round_limit"))
            return 1
        number = f"round-{n:03d}"
        folder = deliveries / number
        try:
            save(path, dict(state, status="running"))
            state.pop("error", None)
            state["status"] = "ready"
            if stage == "export":
                _publish(out, folder, load(folder / "decision.json")["summary"])
                save(path, dict(state, status="completed"))
                return 0
            root = out / "agents" / ROLES[stage]
            inbox = root / "inbox"
            request = dict(round=n, objective=objective)
            if stage == "develop":
                if folder.exists():
                    folder.rename(out / "controller" / f"{number}-{uuid4().hex}")
                folder.mkdir()
                (root / "experiments" / number).mkdir(exist_ok=True)
                request.update(requirements=state["requirements"], regression_requirements=state["regression"],
                               constraints=state["constraints"], previous_result=state["previous_result"])
                save(folder / "requirements.json", request)
            elif stage in ("triage", "review", "decide"):
                if stage == "triage":
                    # Preserve the complete interrupted snapshot even on a failed Intake call.
                    archive = out / "blockers" / number / f"attempt-{state['attempt']:03d}"
                    if not archive.exists():
                        archive.parent.mkdir(parents=True, exist_ok=True)
                        folder.rename(archive)
                    folder = archive
                    request.update(attempt=state["attempt"], development=load(folder / "development.json"))
                delivery = inbox / "delivery"
                if delivery.exists():
                    shutil.rmtree(delivery)
                shutil.copytree(folder, delivery)
                request.update(delivery="inbox/delivery/", requirements=state["requirements"],
                               constraints=state["constraints"], regression_requirements=state["regression"])
                if stage == "decide":
                    request["review"] = load(folder / "review.json")
            save(inbox / "request.json", request)
            answer = ask(stage, root, load(inbox / "request.json"), SCHEMAS[stage])
            validate(answer, SCHEMAS[stage])
            if stage == "analyze":
                schedule(state, answer)
                state["stage"] = "develop"
            elif stage == "develop":
                snapshot(root, folder, number, state["base"], answer, ids(state["registry"]))
                state["previous_result"] = dict(round=n, workspace="workspace/project/", **answer)
                state["stage"] = "triage" if answer["status"] == "blocked" else "review"
            elif stage == "triage":
                apply_triage(state, answer)
                save(folder / "triage.json", answer)
            elif stage == "review":
                ids(answer["findings"])
                save(folder / "review.json", answer)
                state["stage"] = "decide"
            else:
                schedule(state, answer, request["review"]["findings"])
                save(folder / "decision.json", answer)
                state["stage"] = "export" if answer["completed"] else "develop"
                if not answer["completed"]:
                    state["round"] += 1
                    state["attempt"] = 1
            save(path, state)
            if state["status"] == "paused":
                return 1
        except (Exception, KeyboardInterrupt) as exc:
            save(path, dict(before, status="error", error=str(exc)))
            raise
    return 0
