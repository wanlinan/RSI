"""The research map covers the full parent graph, including blocked launches."""
from unittest import TestCase

from graph_rsi.agents import persistent
from graph_rsi.tools.graph.parallel_strategy import inventory


GATHER = "fsdp_all_gather_backward"


def fixture():
    rows, sites = [], []
    for i, (size, advance, delay) in enumerate(((4096, 2, 0), (8192, 0, 1), (4096, 0, 0))):
        start = len(rows)
        for n in ("mul", "add", "gather", "wait", "cast", "matmul"):
            rows.append(dict(name=f"{n}_{i}", position=len(rows),
                             target="aten." + n, phase="backward", inputs=[], users=[]))
        # One older projection recorded the launch only in the site table.
        rows[start + 2].update(target="_c10d_functional.all_gather_into_tensor",
                               barrier="collective" if i != 1 else None, comm_type=GATHER if i != 1 else "?")
        rows[start + 3].update(barrier="wait", target="_c10d_functional.wait_tensor")
        sites.append(dict(name=f"gather_{i}", launch=start + 2, wait=start + 3, first_use=start + 5,
                          earliest_start=start + 2 - advance, latest_wait=start + 3 + delay,
                          advance_compute=advance, delay_compute=delay, output_bytes=size,
                          kind=GATHER, phase="backward", target=rows[start + 2]["target"]))
    return dict(rows=rows, sites=sites)


class StrategyMapTest(TestCase):
    def test_family_retains_different_sizes_windows_and_blocked_members(self):
        index = fixture()
        overview = inventory(index)
        self.assertEqual((overview["total"], overview["indexed"]), (3, 3))
        info = overview["families"][GATHER]
        self.assertEqual((info["total"], info["indexed"], info["advance"], info["delay"]), (3, 3, 1, 1))
        self.assertIn("backward", info["phases"])
        family = inventory(index, GATHER)
        self.assertEqual(family["family"], GATHER)
        keys = ("name", "launch", "wait", "first_use", "earliest_start", "latest_wait", "output_bytes", "phase")
        self.assertEqual([[m[k] for k in keys] for m in family["members"]],
                         [[s[k] for k in keys] for s in index["sites"]])

    def test_unpaired_launches_remain_visible_without_guessing_parallelism(self):
        index = fixture()
        index["sites"].pop()
        target = "_c10d_functional.all_to_all_single.default"
        index["rows"].append(dict(name="exchange", position=len(index["rows"]), phase="forward",
                                  barrier="collective", target=target, comm_type="?", inputs=[], users=[]))
        overview = inventory(index)
        self.assertEqual((overview["total"], overview["indexed"]), (4, 2))
        unknown = "unclassified:" + target
        self.assertEqual(set(overview["families"]), {GATHER, unknown})
        for family, name in ((GATHER, "gather_2"), (unknown, "exchange")):
            member = next(m for m in inventory(index, family)["members"] if m["name"] == name)
            self.assertIsNone(member["wait"])
        with self.assertRaises(ValueError):
            inventory(index, "not_present")

    def test_local_lead_can_query_without_autonomous_pass(self):
        self.assertIn("strategy_map", {item["name"] for item in persistent.catalog(True, False)})
