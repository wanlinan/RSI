"""Parameter prefetch is allowed within backward replay, without reordering other work."""
import unittest
from unittest.mock import Mock, patch

from graph_rsi.tools.profiler import fx


class BackwardPrefetchTests(unittest.TestCase):
    def block(self):
        parameter = Mock(op="placeholder", meta={"is_param": True})
        launch = Mock(target="_c10d_functional.all_gather_into_tensor", all_input_nodes=[parameter])
        wait = Mock(all_input_nodes=[launch])
        launch.users = {wait: None}
        a, b = Mock(), Mock()
        return {parameter: ("boundary", (False, False), "p", None),
                a: (None, (True, True), "a", None), b: (None, (True, True), "b", None),
                launch: ("collective", (True, False), "ag", "fsdp_all_gather_backward"),
                wait: ("wait", (True, False), "w", None)}

    def check(self, before, order=(0, 3, 1, 2, 4)):
        nodes = list(before)
        after = {nodes[i]: before[nodes[i]] for i in order}
        with patch.object(fx, "snapshot", return_value=after):
            fx.check_schedule(None, before)

    def test_independent_launches_with_stationary_waits(self):
        before = self.block() | self.block()
        self.check(before, (0, 3, 1, 2, 4, 5, 6, 8, 7, 9))

    def test_cannot_cross_effects_or_forward_math(self):
        for barrier in ("mutation", "storage_free", "other_comm", "effect", "unknown", "boundary", None):
            before = self.block()
            a = list(before)[1]
            before[a] = (barrier, (barrier is not None, True), "a", None)
            with self.subTest(barrier=barrier), self.assertRaises(ValueError):
                self.check(before)

    def test_requires_a_functional_parameter_fetch_with_exclusive_wait(self):
        for case in ("input", "tag", "target", "other_user", "other_input", "kind"):
            before = self.block()
            param, a, b, launch, wait = before
            if case == "input":
                launch.all_input_nodes = [a]
            elif case == "tag":
                param.meta.clear()
            elif case == "target":
                launch.target = "_c10d_functional.reduce_scatter_tensor"
            elif case == "other_user":
                launch.users[b] = None
            elif case == "other_input":
                wait.all_input_nodes.append(b)
            else:
                before[launch] = (*before[launch][:3], "fsdp_reduce_scatter")
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.check(before)

    def test_wait_and_crossed_math_stay_in_original_order(self):
        for order in ((0, 3, 1, 4, 2), (0, 3, 2, 1, 4), (0, 4, 3, 1, 2)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                self.check(self.block(), order)

    def test_read_only_window_stops_at_first_effect(self):
        rows = [dict(name="p", op="placeholder", target="p", is_param=True),
                dict(name="mut", target="aten.add_.Tensor", phase="backward", recomputed=True, mutable=True),
                dict(name="op", target="aten.neg.default", phase="backward", recomputed=True, mutable=False),
                dict(name="ag", target="_c10d_functional.all_gather_into_tensor",
                     comm_type="fsdp_all_gather_backward", phase="backward"),
                dict(name="w", target="_c10d_functional.wait_tensor", phase="backward")]
        for is_param in (True, False):
            rows[0]["is_param"] = is_param
            site = fx._opportunity(rows, [[], [], [], [0], [3]], [[3], [], [], [4], []],
                                   list(map(fx._barrier, rows)), 3, 4)
            self.assertEqual(site["advance_compute"], int(is_param))
            self.assertEqual(site["advance_stop"], "mutation" if is_param else "phase")
