"""Iteration policy for stable product requirements and bounded repair attempts."""
from collections import Counter
from fnmatch import fnmatchcase


DEFAULTS = dict(max_attempts=3, redesign_after=2, fix_timeout=600, budget_seconds=0,
                reset_every=0, design_review=False, public_paths=[])


def policy(overrides):
    if not isinstance(overrides, dict) or overrides.keys() - DEFAULTS.keys():
        raise ValueError("Invalid iteration settings")
    config = {**DEFAULTS, **overrides}
    for key in ("max_attempts", "redesign_after", "fix_timeout", "budget_seconds", "reset_every"):
        minimum = 0 if key in ("budget_seconds", "reset_every") else 1
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"Invalid {key}")
    if (type(config["design_review"]) is not bool or not isinstance(config["public_paths"], list)
            or not all(isinstance(v, str) and v.strip() for v in config["public_paths"])):
        raise ValueError("Invalid design or path policy")
    return config


def initialize(state, settings):
    state.update(policy=policy(settings), findings=[], failure_streak={}, repairs=[], reasons=[],
                 revision=0, design=None, dispatch="initial", root_streak={}, spent=0.0)


def open_items(state):
    return [f for f in state["findings"] if f["status"] == "open"]


def index(rows, expected, label):
    by_id = {row["id"]: row for row in rows}
    if set(by_id) != set(expected) or len(by_id) != len(rows):
        raise ValueError(f"Missing, unknown or duplicate {label}")
    return by_id


def work(state):
    """Pass only actionable instructions, not rejected opinions or old reports."""
    rows = [dict(id=f["id"], root_cause=f["root_cause"], requirement_ids=f["requirement_ids"],
                 location=f["location"], fix=f["reason"], reproduce=f["reproducer"])
            for f in open_items(state)]
    return dict(findings=rows, gaps=state["repairs"], design=state["design"],
                reason=state.get("direction"), triggers=state["reasons"])


def review_request(state):
    mode = state["mode"]
    history = [f for f in state["findings"] if f["status"] in ("open", "verified", "deferred")
               and (mode != "incremental" or f["status"] == "open")]
    # Only pass finding details needed for rechecks, not the private handoff or verdict.
    return dict(mode=mode, changed_files=state["changed_files"],
                accepted_findings=[{k: f[k] for k in ("id", "issue", "location", "root_cause",
                                                     "reproducer", "severity", "status")} for f in history],
                recheck_ids=[f["id"] for f in history if f["status"] != "deferred"])


def set_scope(state, files):
    state["changed_files"] = files
    state["revision"] += 1
    patterns = state["policy"]["public_paths"]
    widened = sorted(f for f in files if any(fnmatchcase(f, p) for p in patterns))
    state["shared_changes"] = widened
    targeted = state["dispatch"] == "repair" and not widened
    state["mode"] = "incremental" if targeted else "full"


def review_complete(state, review):
    rechecks = index(review["rechecks"], review_request(state)["recheck_ids"], "independent rechecks")
    if state["mode"] == "incremental" and not review["findings"] and all(
            r["passed"] for r in rechecks.values()) and not review["scope_changed"]:
        state["mode"] = "final"
        return False
    return True


def settle_history(state, review, answer, tests):
    verifications = index(answer["resolutions"], (row["id"] for row in review["rechecks"]), "resolutions")
    by_id = {f["id"]: f for f in state["findings"]}
    for opinion in review["rechecks"]:
        key = opinion["id"]
        item, decision = by_id[key], verifications[key]
        if decision["verified"]:
            if not opinion["passed"] or not decision["test_ids"] or not set(decision["test_ids"]) <= tests.keys():
                raise ValueError("Closing a finding requires independent recheck and current tests")
            mapped = {a["id"] for k in decision["test_ids"] for a in tests[k]["assertions"] if a["passed"]}
            if not set(item["requirement_ids"]) <= mapped:
                raise ValueError("Resolution must cover every affected requirement")
            item.update(status="verified", test_ids=decision["test_ids"], resolved_revision=state["revision"])
        else:
            item.update(status="open", reason=decision["reason"])
            item.pop("resolved_revision", None)
            item.pop("test_ids", None)
        item["last_recheck"] = opinion["evidence"]


def record(state, review, answer):
    """Every observation gets a disposition. Multiple observations may share one open repair."""
    observations = review["findings"]
    decisions = index(answer["decisions"], (row["id"] for row in observations), "dispositions")
    known = {r["id"] for r in state["registry"]}
    roots = set()
    for finding in observations:
        choice = decisions[finding["id"]]
        kind = choice["action"]
        refs = choice["requirement_ids"]
        critical = finding["blocking"] or finding["severity"] in ("P0", "P1")
        if (not set(refs) <= known or (not refs and kind != "reject")
                or (kind == "defer" and critical)):
            raise ValueError("Invalid requirement mapping or deferred blocker")
        prefix = "incremental/" if state["mode"] == "incremental" and answer["action"] == "complete" else ""
        key = f"v{state['revision']}/{prefix}{finding['id']}"
        if any(f["id"] == key for f in state["findings"]):
            raise ValueError("Duplicate scoped finding")
        row = dict(finding, id=key, requirement_ids=refs, reason=choice["reason"],
                   disposition=kind, revision=state["revision"], blocking=critical,
                   status={"reject": "rejected", "defer": "deferred"}.get(kind, "open"))
        if row["status"] == "open":
            roots.add(row["root_cause"])
            if kind == "merge":
                parent = next((f for f in open_items(state) if f["id"] == choice["merge_into"]), None)
                if not parent or parent["root_cause"] != row["root_cause"]:
                    raise ValueError("Merge needs an open finding with the same root cause")
                row.update(status="merged", merged_into=parent["id"])
                parent["blocking"] |= critical
                parent["requirement_ids"] = sorted(set(parent["requirement_ids"] + refs))
                parent["reproducer"] += "\n" + row["reproducer"]
        state["findings"].append(row)
    return roots


def decide(state, review, answer, tests):
    index(review["rechecks"], review_request(state)["recheck_ids"], "independent rechecks")
    audit = answer["acceptance_review"]
    checks = index(audit["checks"], (r["id"] for r in state["registry"]), "Leader checks including regressions")
    settle_history(state, review, answer, tests)
    roots = record(state, review, answer)
    pending = open_items(state)
    failed = [k for k, v in checks.items() if not v["passed"]]
    state["repairs"] = [checks[k] for k in failed]
    state["direction"] = answer["summary"]
    action = answer["action"]
    if action == "complete":
        if pending or failed or not audit["objective_covered"]:
            raise ValueError("Completion requires a full review, no open defects and all Leader checks")
        if state["mode"] == "incremental":
            state.update(stage="review", mode="final")
        else:
            state.update(stage="export", reasons=[])
        return

    reasons = []
    roots.update(f["root_cause"] for f in pending)
    counts = {name: state["root_streak"].get(name, 0) + 1 for name in roots}
    state["root_streak"] = counts
    failures = {k: state["failure_streak"].get(k, 0) + 1 for k in failed}
    state["failure_streak"] = failures
    threshold = state["policy"]["redesign_after"]
    reasons.extend("root:" + name for name, v in sorted(counts.items()) if v >= threshold)
    reasons.extend("requirement:" + k for k, v in failures.items() if v >= threshold + 1)
    blockers = sum(f["blocking"] for f in pending)
    if blockers and 0 < state.get("last_blockers", 0) <= blockers:
        reasons.append("blockers_not_reduced")
    state["last_blockers"] = blockers
    if state["shared_changes"] or review["scope_changed"]:
        reasons.append("shared_impact")
    if not audit["objective_covered"]:
        reasons.append("objective_gap")
    if state["dispatch"] == "repair" and state.get("attempt_seconds", 0) >= state["policy"]["fix_timeout"]:
        reasons.append("repair_timeout")
    if action == "redesign":
        reasons.append("leader_request")
    if not (pending or failed or reasons):
        raise ValueError("Rework needs a finding, an acceptance gap or a design decision")
    state["reasons"] = reasons
    state["requirements"] = []
    state["regression"] = list(checks)
    if not reasons and action == "repair" and state["attempt"] < state["policy"]["max_attempts"]:
        state.update(attempt=state["attempt"] + 1, dispatch="repair", stage="develop")
    else:
        state.update(round=state["round"] + 1, attempt=1, dispatch="redesign" if reasons else "revise",
                     stage="design" if reasons else "develop")
    state["attempt_seconds"] = 0.0


def status(state):
    return dict(revision=state["revision"], strategy=state["dispatch"], triggers=state["reasons"],
                active_requirements=len(state["registry"]), findings=dict(Counter(
                    f["status"] for f in state["findings"])),
                open_findings=[dict(id=f["id"], cause=f["root_cause"], next_step=f["reason"])
                               for f in open_items(state)], failed_requirements=[r["id"] for r in state["repairs"]],
                spent_seconds=round(state["spent"], 3), budget_seconds=state["policy"]["budget_seconds"])
