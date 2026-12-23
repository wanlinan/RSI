from unittest import TestCase

from graph_rsi.experiment import scheduler


class DeadlineTest(TestCase):
    def status(self, seconds, decision="failed", timed=True, pending=False):
        state = dict(pending={"stage": "preflight"} if pending else None, closed=False, reads=["profile"],
                     reflected={"trial": "lesson"}, events=[
                         dict(stage="baseline", decision="ok", sha256="", id="base"),
                         dict(stage="profile", decision="ok", sha256="", id="profile"),
                         dict(stage="preflight", decision=decision, id="trial", sha256="a"*64, parent="",
                              direction="optimizer", metrics=dict(step_ms=100))])
        config = dict(patience=1, direction_limit=1, inherited="", min_gain=.003,
                      until_deadline=timed)
        for event in state["events"]:
            event.setdefault("direction", "")
            event.update(restore=False, parent="")
        result = dict(history=[{} for _ in state["events"]], attempts_left=0, seconds_left=seconds, target_speedup=1.02)
        scheduler.status(state, config, result)
        return result

    def test_time_only_never_bypasses_pending_or_verification(self):
        self.assertEqual(self.status(3000)["next_action"], "trial")
        self.assertEqual(self.status(3000, timed=False)["stop_reason"], "patience")
        self.assertEqual(self.status(3000, "keep")["next_action"], "confirm")
        self.assertEqual(self.status(0, pending=True)["next_action"], "wait")
        self.assertEqual(self.status(0)["stop_reason"], "deadline")
        self.assertEqual(self.status(100)["stop_reason"], "insufficient_trial_time")
        self.assertEqual(self.status(300, "keep")["stop_reason"], "insufficient_verification_time")
