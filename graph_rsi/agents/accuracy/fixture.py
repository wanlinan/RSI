"""Deterministic offline role, using only its MCP view; online roles supply their own programs."""
import json


def decide(view):
    trace = view["trace"]

    def ask(action, **params):
        return dict(action=action, payload=json.dumps(params))

    if not trace:
        return ask("inspect_mismatch")
    if not any(t["action"] == "query_trace" for t in trace):
        return ask("query_trace", offset=0)
    if view["validated"]:
        if not view["requested_save"]:
            return ask("save_accuracy_skill")
        field = view["primary"]["label"]["field"]
        test = ("preserve_accumulation" if "grad" in field else
                "check_update" if field in ("sample", "weight_update") else "narrow_forward")
        return ask("finish", next_test=test)
    attempts = [t for t in trace if t["action"] == "run_locator"]
    if not attempts:
        if view["skills"]:
            return ask("run_locator", skill=next(iter(view["skills"])))
        return dict(action="run_locator", payload='def score(row, events):\n    return row["delta"]')
    if len(attempts) > 1:
        return ask("finish", next_test="collect_evidence")
    priority = ('1 + row["backward"]' if view["origin"] == "cpu" else '1 / row["step"]')
    source = ('def score(row, events):\n'
              '    excess = max(0, row["delta"] - row["tolerance"])\n'
              '    if row["structural"]:\n'
              '        return 1\n'
              f'    return excess * ({priority})')
    return dict(action="run_locator", payload=source)
