"""A screen is evidence, never a replacement for the reviewed formal trial."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import time

from graph_rsi.agents import persistent
from graph_rsi.backends.npu import affinity, screening, transport
from graph_rsi.controller import Controller
from graph_rsi.experiment.records import save
from graph_rsi.experiment.source import sha
from graph_rsi.tools.graph.chain import pack


def result():
    metrics = dict(gain=0.01, parent_ms=100, step_ms=99, reason="positive_gain",
                   verified_ranks=8, max_error={"loss": 0}, memory={"max_extra_mib": 0})
    return dict(decision="promising", metrics=metrics)


class ScreenTest(TestCase):
    def test_affinity_disjoint(self):
        nodes = [list(range(n, n+40)) for n in range(0, 320, 40)]
        masks = affinity._partition(nodes)
        self.assertEqual(len(set().union(*map(set, masks))), 64)
        for node, mask in zip(nodes, masks, strict=True):
            self.assertTrue(set(mask) <= set(node))
        with self.assertRaises(ValueError):
            affinity._partition([[1, 2]])

    def test_affinity_reuses_parent_without_explicit_device_wait(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = b"def rewrite(gm):\n    gm.graph.lint()\n"
            (out / "parent.py").write_bytes(source)
            spec = dict(device=dict(executor="local"), deadline=1000)
            save(out / "mission.json", spec)
            save(out / "campaign.json", dict(closed=False, pending=None))
            current = dict(next_action="trial", best_id="parent",
                           best_sha256=sha(source), analysis_parent=sha(source))
            tools = SimpleNamespace(out=out, spec=spec, _check_archive=lambda _: None,
                                    _status=lambda _: current)
            masks = affinity._partition([range(64)])
            with (patch.object(affinity, "plan", return_value=masks),
                  patch.object(transport, "wait_idle", return_value=True) as wait,
                  patch.object(screening, "run") as run):
                self.assertIs(affinity.diagnose(tools), run.return_value)
                wait.assert_called_once_with(spec["device"], 0, spec["deadline"])
                run.assert_called_once_with(out, spec, source, source, [], "cpu_affinity", cpu_map=masks)

    def test_profile_schema_and_feature_gates(self):
        local = {item["name"]: item for item in persistent.catalog(True, False)}
        other = {item["name"]: item for item in persistent.catalog(False, False)}
        self.assertIn("wait_chain", local)
        self.assertNotIn("wait_chain", other)
        self.assertIn("screen", local["review_pass"]["inputSchema"]["properties"])
        self.assertNotIn("screen", other["review_pass"]["inputSchema"]["properties"])
        self.assertNotIn("screen", local["review_pass"]["inputSchema"]["required"])

    def test_only_valid_improvement(self):
        self.assertTrue(screening.positive(result()))
        for decision in ("inconclusive", "blocked", "screened_out", "diagnostic"):
            self.assertFalse(screening.positive(dict(result(), decision=decision)))
        for k, v in (("step_ms", 101), ("gain", float("nan")), ("gain", 0.3),
                     ("verified_ranks", 7), ("reason", "memory_limit"), ("max_error", None)):
            bad = result()
            bad["metrics"][k] = v
            self.assertFalse(screening.positive(bad))

    def test_disconnected_start_is_polled_once_and_reused(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            scope = out / "screens" / "three-layer"
            scope.mkdir(parents=True)
            device = dict(run="b"*32)
            request = []
            spec = dict(deadline=time.time()+1000)
            def rpc(device, action, **kw):
                path = out / "tickets" / kw["token"]
                if action == "start":
                    path.mkdir(parents=True)
                    request.append(kw)
                    save(path / "request.json", kw["request"])
                    save(path / "result.json", result())
                    raise transport.Disconnected("reply lost")
                self.assertEqual(action, "poll")
                return dict(result=result())

            with patch.object(screening, "_device", return_value=device), \
                    patch.object(transport, "_validate", return_value=str(out)), patch.object(transport, "rpc", rpc):
                args = (out, spec, b"parent", b"candidate", ["launch"], "probe")
                first = screening.run(*args)
                self.assertEqual(screening.run(*args), first)
                self.assertFalse(first["formal_trial"])
                self.assertFalse((scope / "active.json").exists())
                self.assertFalse((out / "campaign.json").exists())
                self.assertEqual(len(request), 1)
                save(out / "tickets" / first["token"] / "result.json", {})
                with self.assertRaisesRegex(ValueError, "Stale"):
                    screening.run(*args)

    def test_submission_routes_after_approval(self):
        parent = "def rewrite(gm):\n    return gm\n"
        layer = "def rewrite(gm):\n    pass\n"
        status = dict(context_id="X", next_action="trial", analysis_parent=sha(pack([parent])))
        update = dict(status, best_sha256=status["analysis_parent"])
        fields = dict(direction="test_speed", kind="rewrite", observation="a", source=layer,
                      mechanism="b", falsifier="c", scope=dict(anchor="node", screen="three_layer"))
        for decision, stale, count in (("promising", False, 1), ("promising", True, 0),
                                       ("inconclusive", False, 0), ("screened_out", False, 0)):
            sent, checked = [], []
            def call(name, args):
                if name == "inspect":
                    checked.append(True)
                    if stale and len(checked) > 1:
                        return dict(update, context_id="Y")
                    return update
                self.assertEqual(name, "trial")
                sent.append(args)
            loop = SimpleNamespace(spec={}, team=SimpleNamespace(live=SimpleNamespace()), out=None,
                                   parent_layers=lambda _: [parent], autonomous=False, turn=2, log={}, refusals=[], prior_rejections=[],
                                   wait_for_slot=lambda: True, call=call)
            reply = dict(mode="pass", parent=status["analysis_parent"], candidate="candidate",
                         direction="test_speed", result=dict(result(), decision=decision), formal_trial=False)
            with patch.object(screening, "run", return_value=reply):
                Controller.submit(loop, status, {}, {}, fields, 1, sha(layer.encode()), sha(pack([parent, layer])), None)
            self.assertEqual(len(sent), count)
            if sent:
                self.assertEqual(sent[0]["source"], layer)
                self.assertNotIn("screen", sent[0])
