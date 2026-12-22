"""Do not let static accessibility, missing attribution or top-k hide large blocked collectives."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json

from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import save
from graph_rsi.tools.graph import opportunities, window_index


def _site(i, tag, size=None, advance=0):
    return dict(name=f"n{i}", launch=i, wait=i+1, first_use=i+2, phase="backward",
                kind=tag, advance_compute=advance, delay_compute=0, earliest_start=i-advance,
                latest_wait=i+1, output_bytes=size, private_prepare=False, extra_window_ops={},
                advance_stop="dependency", delay_stop="phase")


def _index():
    rows = []

    def node(op, *inputs, phase="backward"):
        i = len(rows)
        rows.append(dict(position=i, name=f"n{i}", target=op, inputs=[f"n{j}" for j in inputs],
                         inputs_count=len(inputs), users=[], users_count=0, phase=phase))
        for j in inputs:
            rows[j]["users"].append(f"n{i}")
            rows[j]["users_count"] += 1

    node("aten.view.default")
    node("aten.matmul_backward.default")
    node("aten.mul.Tensor", 0, phase="forward")
    node("aten.constant_pad_nd.default", 2, phase="forward")
    node("aten.contiguous.default", 3)
    node("_c10d_functional.reduce_scatter_tensor", 4)
    node("_c10d_functional.wait_tensor", 5)
    node("aten.contiguous.default", 6)
    node("aten.bmm.default")
    node("_c10d_functional.all_reduce", 7)
    node("aten.mul.Tensor", 0)
    node("aten.contiguous.default", 10)
    node("_c10d_functional.reduce_scatter_tensor", 11)
    node("_c10d_functional.wait_tensor", 12)
    node("aten.view.default", 13)
    node("_c10d_functional.all_gather_into_tensor", 0)
    node("_c10d_functional.wait_tensor", 15)
    node("output", 9, 14, 16)
    return dict(rows=rows, sites=[_site(5, "fsdp_reduce_scatter"), _site(12, "fsdp_reduce_scatter"),
                                  _site(15, "fsdp_all_gather_backward", size=4096, advance=1)])


def _target():
    return dict(available=True, confidence="sequence", rank_steps=16,
                records=[dict(family="family_a", op="reducescatter", phase="backward",
                              sites=["n5", "n12"], ambiguous_size=True, exposed_ms=12.5, wait_ms=None,
                              site_exposed_ms=[10., 2.5],
                              slowest_exposed_ms=9., transit_ms=7.5, total_ms=14.)])


class OpportunityTest(TestCase):
    def test_bound_profile_and_blocked_gradient_preparation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = folder / "prof-t01.json"
            save(report, dict(target_overlap=_target()))
            digest = sha(report.read_bytes())
            save(folder / "index-t01.json", dict(_index(), profile="t01", parent="best", report=digest))
            status = dict(analysis_id="t01", analysis_parent="best", diagnosis=dict(report_sha256=digest))
            index = window_index.fetch(folder, status)
            self.assertEqual(sum(r["count"] for r in index["summary"] if r["blocked"]), 2)
            self.assertEqual(sum(r["count"] for r in index["summary"]), 3)
            view = opportunities.build(index)
            save(report, dict(target_overlap={}))
            with self.assertRaises(ValueError):
                window_index.fetch(folder, status)
        grad = view["grad_ready"]
        self.assertEqual(grad["direct_windows"], 0)
        self.assertEqual(grad["recognized"], 2)
        self.assertEqual(grad["with_padding"], 1)
        self.assertEqual(grad["intervening_matmul_backward"], 2)
        self.assertEqual(grad["downstream_all_reduce"], 1)
        self.assertEqual(grad["tail_nodes"], 13)
        family, other = view["records"]
        self.assertTrue(family["blocked"])
        self.assertTrue(family["ambiguous_size"])
        self.assertIsNone(family["wait_ms"])
        self.assertEqual(family["sites"], 2)
        self.assertEqual(family["exposed_ms"], 12.5)
        self.assertEqual(family["slowest_exposed_ms"], 9.)
        self.assertEqual(view["coverage"]["measured_sites"], 2)
        self.assertFalse(other["blocked"])
        self.assertIsNone(other["exposed_ms"])
        exact = window_index.neighborhood(index, family["example"])
        self.assertEqual(exact["grad_trace"], family["grad_trace"])
        self.assertEqual(exact["grad_trace"]["source"], 0)
        self.assertEqual(exact["site"]["earliest_start"], 5)

    def test_partial_duplicate_wrong_phase_or_wrong_op_never_bind(self):
        for update in (dict(sites=["n5", "no_such_site"]), dict(sites=["n5", "n5"]),
                       dict(phase="forward"), dict(op="allgather")):
            with self.subTest(update=update):
                target = _target()
                target["records"][0].update(update)
                view = opportunities.build(_index(), target)
                self.assertEqual(view["coverage"]["measured_sites"], 0)
                self.assertTrue(all(r["exposed_ms"] is None for r in view["records"]))

    def test_missing_evidence_is_not_zero_or_permission_to_schedule(self):
        self.assertEqual(opportunities.build(None), {})
        index = _index()
        index["rows"][2]["inputs_count"] = 2
        index["rows"][11]["users_count"] = 2
        target = _target()
        target["available"] = False
        view = opportunities.build(index, target)
        self.assertEqual(view["coverage"]["confidence"], "unknown")
        self.assertEqual(view["grad_ready"]["recognized"], 1)
        self.assertEqual(view["grad_ready"]["single_user_prep"], 0)
        self.assertIsNone(window_index.neighborhood(index, "n5")["grad_trace"])
        self.assertEqual(view["grad_ready"]["direct_windows"], 0)
        self.assertFalse(view["records"][0]["grad_trace"]["single_user_prep"])

    def test_high_cost_blocked_anchor_and_direct_alternative_survive_truncation(self):
        index, target = _index(), _target()
        index["capabilities"] = dict(examples=[dict(mode="grad_ready", launch=12)])
        for i in range(20):
            pos = len(index["rows"])
            index["rows"].extend([dict(name=f"n{pos+j}", position=pos+j, target="op") for j in range(3)])
            index["sites"].append(_site(pos, "fsdp_all_gather_backward", size=i+1))
            target["records"].append(dict(family=f"family_{i}", phase="backward", op="allgather",
                                          sites=[f"n{pos}"], exposed_ms=20.+i))
        view = opportunities.build(index, target)
        self.assertTrue(view["coverage"]["truncated"])
        self.assertEqual(view["records"][0]["example"], "n12")
        self.assertEqual(view["records"][0]["example_exposed_ms"], 2.5)
        self.assertIn("family_19", [r["family"] for r in view["records"]])
        self.assertIn("n15", [r["example"] for r in view["records"]])
        self.assertLessEqual(len(view["records"]), 12)
        json.dumps(view, allow_nan=False)
