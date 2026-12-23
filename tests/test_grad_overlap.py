"""Check the exact grad_ready primitive without needing an NPU."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from graph_rsi.tools.graph import grad_overlap
from graph_rsi.tools.graph.comm_pass import inspect_windows
from graph_rsi.tools.graph.codepass import _graph, transform
from graph_rsi.tools.graph.review import review
from graph_rsi.tools.profiler.replay import replay

try:
    import torch
except ImportError:
    torch = None


def _request(depth=4):
    return ("from graph_rsi.comm_pass import optimize_communication\n"
            "def rewrite(gm):\n"
            f"    optimize_communication(gm, mode='grad_ready', budget_mib=64, depth={depth})\n").encode()


def _gloo_worker(uri, rank):
    """Use real functional collectives and distinct data on the two workers."""
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        for padded in (False, True):
            gm = GradReadyTest()._model(padded=padded)
            for node in gm.graph.nodes:
                if node.meta.get("comm_type") in ("fsdp_reduce_scatter", "source_all_reduce"):
                    node.args = (*node.args[:-1], dist.group.WORLD.group_name)
                    node.meta["comm_group"] = dist.group.WORLD.group_name
            gm.recompile()
            x = torch.arange(3 if padded else 4, dtype=torch.float32) + rank
            expected = gm(x)
            transform(gm, [_request()])
            for actual, reference in zip(gm(x), expected, strict=True):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@contextmanager
def _peers(mismatch=None):
    def exchange(reports, local):
        for rank in range(4):
            reports[rank] = deepcopy(local)
            if rank % 2 and not local.get("failed"):
                reports[rank]["groups"] = {"another_group": (1, 3), "source": (1, 3)}
                reports[rank]["sites"] = ["another_group", "source"]
        if mismatch == "membership":
            reports[2]["groups"]["grad"] = (2, 0)
        if mismatch == "schedule":
            reports[3]["signature"] = "wrong"
        if mismatch == "site":
            reports[2]["sites"].reverse()
        if mismatch == "peer":
            reports[1] = dict(failed=True)

    with (patch("torch.distributed.is_initialized", return_value=True),
          patch("torch.distributed.get_world_size", return_value=4),
          patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=object()),
          patch("torch.distributed.get_process_group_ranks", return_value=[0, 2]),
          patch("torch.distributed.all_gather_object", side_effect=exchange) as check):
        yield check


class GroupReportTest(unittest.TestCase):
    def test_disjoint_slices_and_ordered_groups(self):
        reports = [dict(signature="a", sites=["a", "b"], groups={"a": (n % 2, n % 2 + 2), "b": (0, 1, 2, 3)})
                   for n in range(4)]
        grad_overlap._check_reports(reports)
        reports[1]["sites"] = ["b", "a"]
        with self.assertRaisesRegex(ValueError, "membership"):
            grad_overlap._check_reports(reports)


@unittest.skipUnless(torch, "requires torch")
class GradReadyTest(unittest.TestCase):
    def _model(self, *, padded=False, shared=False, barrier=False):
        graph = torch.fx.Graph()
        c, aten = torch.ops._c10d_functional, torch.ops.aten

        def backward(target, *args):
            node = graph.call_function(target, args)
            node.meta["autograd_backward"] = True
            return node

        x = graph.placeholder("x")
        src = backward(aten.clone.default, x)
        src.meta["val"] = torch.empty(3 if padded else 4)
        work = x
        for i in range(12):
            target = aten.relu_.default if barrier and i == 0 else aten.relu.default
            work = backward(target, work)
        scale = graph.call_function(aten.mul.Tensor, (src, 0.5))
        prep = scale
        if padded:
            prep = graph.call_function(aten.constant_pad_nd.default, (prep, (0, 1)))
            prep.meta["comm_type"] = "fsdp_grad_pad"
        layout = backward(aten.contiguous.default, prep)
        rs = backward(c.reduce_scatter_tensor, layout, "sum", 2, "grad")
        rs.meta.update(comm_type="fsdp_reduce_scatter", comm_group="grad", fsdp_degree=2,
                       state_idx=5, param_name="foo.weight")
        wait = backward(c.wait_tensor, rs)
        ar = backward(c.all_reduce, wait, "sum", "source")
        ar.meta["comm_type"] = "source_all_reduce"
        finished = backward(c.wait_tensor, ar)
        graph.output((work, finished, scale) if shared else (work, finished))
        return torch.fx.GraphModule({}, graph)

    def test_lint_and_wait_order(self):
        for padded in (False, True):
            gm = self._model(padded=padded)
            before = _graph(gm)
            expected, = grad_overlap.plan(before, 64 << 20, 1)
            self.assertEqual((expected["end"], expected["stop"]), (2, 10))
            self.assertEqual(expected["size"], 24)
            self.assertEqual(expected["transient"], 48 if padded else 32)
            self.assertEqual(grad_overlap.plan(before, 23, 4), [])
            with _peers() as check:
                outcome = transform(gm, [_request(1)])
                check.assert_called_once()
            self.assertNotEqual(outcome["before"], outcome["after"])
            after = list(gm.graph.nodes)
            i = next(i for i, n in enumerate(after) if n.meta.get("comm_type") == "fsdp_reduce_scatter")
            self.assertIs(after[i+9].args[0], after[i])
            self.assertIs(after[-3].args[0], after[i+9])
            self.assertEqual(len(before), len(after))

    def test_rank_disagreement_never_modifies_the_graph(self):
        for failure in ("membership", "schedule", "site", "peer"):
            gm = self._model()
            rows = _graph(gm)
            error = {"site": "membership", "peer": "local planning"}.get(failure, failure)
            with _peers(failure), self.assertRaisesRegex(ValueError, error):
                transform(gm, [_request()])
            self.assertEqual(_graph(gm), rows)

    def test_local_group_failure_still_participates(self):
        gm = self._model()
        rows = _graph(gm)
        with (_peers() as check,
              patch("torch.distributed.get_process_group_ranks", side_effect=RuntimeError),
              self.assertRaisesRegex(ValueError, "local planning")):
            transform(gm, [_request()])
        check.assert_called_once()
        self.assertEqual(check.call_args.args[1], {"failed": True})
        self.assertEqual(_graph(gm), rows)

    def test_moving_first_preparation_does_not_move_its_wait_before_its_launch(self):
        gm = self._model()
        with _peers():
            transform(gm, [_request()])
        graph = list(gm.graph.nodes)
        self.assertEqual(graph[-4].target, torch.ops._c10d_functional.wait_tensor)
        self.assertEqual(graph[-4].args[0], next(n for n in graph if n.meta.get("comm_type") == "fsdp_reduce_scatter"))

    def test_refuse_unsafe_or_unproven(self):
        for kwargs in ({"shared": True}, {"barrier": True}):
            self.assertEqual(grad_overlap.plan(_graph(self._model(**kwargs)), 64 << 20, 4), [])
        for change in (dict(shape=None), dict(recomputed=True), dict(phase="forward"),
                       dict(mutable=True), dict(aliases=True), dict(dtype="torch.int64")):
            rows = _graph(self._model())
            rows[1].update(change)
            self.assertEqual(grad_overlap.plan(rows, 64 << 20, 4), [])
        review(_request())
        with self.assertRaises(ValueError):
            review(_request() + b"    gm.graph.lint()\n")
        with patch("torch.distributed.is_initialized", return_value=False), self.assertRaisesRegex(
                ValueError, "distributed validation"):
            transform(self._model(), [_request()])

    def test_replay_reports_matching_sites(self):
        with tempfile.TemporaryDirectory() as root:
            rows = _graph(self._model())
            (Path(root) / "rank-0-graph.json").write_text(json.dumps(rows))
            options = [x for x in inspect_windows(root)["options"] if x["mode"] == "grad_ready"]
            self.assertEqual({x["depth"] for x in options}, {1, 4})
            evidence = replay(Path(root), _request())
            self.assertTrue(evidence["valid"], evidence)
            self.assertTrue(evidence["needs_group_validation"])
            self.assertEqual(evidence["planned_launches"], [options[0]["launch"]])

    def test_static_audit_tracks_preparation_through_downstream_all_reduce(self):
        from graph_rsi.tools.graph.gradient_audit import inspect_plan
        for padded in (False, True):
            gm = self._model(padded=padded)
            rows = _graph(gm)
            picks = grad_overlap.plan(rows, 64 << 20, 1)
            self.assertEqual(len(picks), 1)
            audit = inspect_plan(rows, picks)
            member = dict(zip(audit["columns"], audit["members"][0], strict=True))
            self.assertEqual(member["factor"], 0.5)
            self.assertEqual(member["zero_pad"], [0, 1] if padded else [])
            self.assertIn("all_reduce", member["consumers"][0][2])
            self.assertEqual(audit["possible_read_after_free"], 0)
            with self.assertRaises(ValueError):
                inspect_plan(rows, picks * 2)
            with self.assertRaises(ValueError):
                inspect_plan(rows, [dict(picks[0], end=picks[0]["end"]+1)])

    @unittest.skipUnless(torch and torch.distributed.is_available() and torch.distributed.is_gloo_available(),
                         "requires a CPU Gloo backend")
    def test_two_process_collective_equivalence(self):
        # Fresh interpreters avoid polluting the unit-test process group.
        entry = Path(__file__).resolve()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(entry.parent.parent), *sys.path]))
        with tempfile.TemporaryDirectory() as root:
            uri = (Path(root).resolve() / "store").as_uri()
            workers = []
            try:
                for rank in range(2):
                    workers.append(subprocess.Popen(
                        [sys.executable, str(entry), "--gloo-worker", uri, str(rank)],
                        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
                for worker in workers:
                    log, _ = worker.communicate(timeout=75)
                    self.assertEqual(worker.returncode, 0, log.decode(errors="replace")[-2400:])
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                        worker.communicate()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--gloo-worker"]:
        _gloo_worker(sys.argv[2], int(sys.argv[3]))
    else:
        unittest.main()
