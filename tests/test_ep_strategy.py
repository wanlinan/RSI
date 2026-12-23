"""Small FX indexes for EP routing and independent chunk windows."""
from copy import deepcopy
from unittest import TestCase

from graph_rsi.tools.graph.ep_strategy import analyze, plan_chunks


def graph():
    rows, sites = [], []
    phase = "forward"

    def node(name, op, *deps, **extra):
        rows.append(dict(position=len(rows), name=name, phase=phase, target=op, inputs=list(deps),
                         inputs_count=len(deps), **extra))
        return name

    def exchange(name, *inputs, advance=0, delay=0, weight=False):
        launch = len(rows)
        kind = "fsdp_all_gather" if weight else "?"
        op = "all_gather_into_tensor" if weight else "all_to_all_single"
        node(name, "_c10d_functional." + op + ".default", *inputs, barrier="collective")
        wait = node(name + "_ready", "_c10d_functional.wait_tensor.default", name, barrier="wait")
        sites.append(dict(name=name, launch=launch, wait=launch+1, kind=kind,
                          earliest_start=launch-advance, latest_wait=launch+1+delay,
                          output_bytes=2048 if weight else None))
        return wait

    node("x", "input")
    node("w", "input")
    exchange("embedding", "x")
    node("chunks", "aten.split.Tensor", "x", args_summary=["$", 3, 0], users_count=2)
    for i in ("0", "1"):
        node("part"+i, "_operator.getitem", "chunks", args_summary=["$", int(i)])
        counts = exchange("counts"+i, "x")
        double_wait = node("counts_wait"+i, "_c10d_functional.wait_tensor", counts)
        node("recv"+i, "aten._local_scalar_dense.default", double_wait)
        node("send"+i, "aten._local_scalar_dense.default", "x")
    for i in ("0", "1"):
        if i == "1":
            node("act0", "aten.silu.default", "gmm0")
        dispatch = exchange("dispatch"+i, "part"+i, "recv"+i, "send"+i, advance=int(i))
        ids = exchange("ids"+i, "x", "recv"+i, "send"+i)
        node("order"+i, "aten.sort.default", ids)
        node("index"+i, "aten.index.Tensor", dispatch, "order"+i)
        node("score"+i, "aten.mul.Tensor", "index"+i)
        weights = exchange("weight"+i, "w", weight=True, advance=1)
        node("gmm"+i, "npu.npu_grouped_matmul.default", "score"+i, weights)
    for i in ("0", "1"):
        if i == "1":
            node("act1", "aten.silu.default", "gmm1")
        node("back"+i, "aten.index_put_.default", "x", "order"+i, "act"+i)
        exchange("combine"+i, "back"+i, "send"+i, "recv"+i, delay=1-int(i))
    node("join", "aten.cat.default", "combine0_ready", "combine1_ready", args_summary=[["$", "$"], 0])
    phase = "backward"
    for i in ("1", "0"):
        backward = exchange("bwd"+i, "join", "recv"+i, "send"+i)
        node("reorder"+i, "aten.sort.default", "ids"+i+"_ready", recomputed=True)
        node("saved"+i, "aten.index.Tensor", "dispatch"+i+"_ready", "reorder"+i, recomputed=True)
        node("grad"+i, "aten.index.Tensor", backward, "reorder"+i)
        node("mm"+i, "npu.npu_grouped_matmul.default", "grad"+i, "saved"+i)
        node("scatter"+i, "aten.index_put.default", "x", "reorder"+i, "mm"+i)
        exchange("reverse"+i, "scatter"+i, "send"+i, "recv"+i)
    return dict(rows=rows, sites=sites)


class ExpertStrategyTest(TestCase):
    def setUp(self):
        self.index = graph()
        self.rows = {n["name"]: n for n in self.index["rows"]}

    def test_dispatch_matmul_inverse_and_recomputed_backward_join_by_dependency(self):
        before = deepcopy(self.index)
        result = analyze(self.index)
        self.assertEqual(before, self.index)
        self.assertEqual(result["strategy"], "ep_chunk_overlap")
        self.assertEqual(result["all_to_all_pairs"], 13)
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(result["groups"][0]["expert_ids"], "ids0")
        self.assertEqual(result["groups"][0]["count_exchange"], "counts0")
        self.assertEqual(result["groups"][1]["backward"]["dispatch"], "bwd1")
        self.assertEqual(result["gaps"], [])
        self.assertEqual(result["existing_chunks"][0]["join"], "join")
        self.assertEqual(result["targets"], ["dispatch1", "combine0"])
        self.assertFalse(result["requires_new_protocol"])

    def test_independent_layers_and_feature_splits_are_not_token_chunks(self):
        for op in ("npu.npu_moe_token_permute.default", "aten.split.Tensor"):
            with self.subTest(op=op):
                self.rows["chunks"].update(target=op, args_summary=["$", 3, 1])
                result = analyze(self.index)
                self.assertTrue(result["requires_new_protocol"])
                self.assertFalse(result["targets"])
                self.assertEqual(result["expert_weight_prefetch"],
                                 [dict(bytes_per_weight=2048, targets=["weight0", "weight1"])])

    def test_missing_or_ambiguous_route_rejects_joint_target(self):
        for name, change in (
                ("join", dict(inputs=["combine1_ready", "combine0_ready"])),
                ("back0", dict(inputs=["x", "order1", "act0"])),
                ("dispatch0", dict(inputs_count=6)),
                ("act0", dict(barrier="storage_free")),
                ("reverse0", dict(inputs=["scatter0", "recv0", "send0"])),
                ("chunks", dict(users_count=3)),
                ("mm1", dict(target="aten.mm.default"))):
            with self.subTest(name=name):
                index = graph()
                next(n for n in index["rows"] if n["name"] == name).update(**change)
                self.assertFalse(analyze(index)["targets"])
        self.assertFalse(analyze(None)["targets"])

    def test_no_sending_before_split_check_or_across_effect_or_phase(self):
        for change in (dict(target="aten._assert_scalar.default"), dict(barrier="effect"),
                       dict(recomputed=True), dict(phase="backward"), dict(mutable=True)):
            with self.subTest(change=change):
                index = graph()
                next(n for n in index["rows"] if n["name"] == "act0").update(**change)
                result = analyze(index)
                self.assertEqual(result["existing_chunks"][0]["movable"], ["combine0"])
                self.assertEqual(result["targets"], [])
                self.assertIn("no_joint_compute_windows", result["gaps"])


class ChunkProtocolTest(TestCase):
    def test_nonuniform_tail_and_empty_peers_preserve_exact_token_order(self):
        send, recv = [[0, 5], [1, 2]], [[0, 1], [5, 2]]
        rounds = plan_chunks(send, recv, chunks=3)
        self.assertEqual([len(step) for step in rounds], [4, 4, 4])
        self.assertEqual([step[1]["count"] for step in rounds], [2, 2, 1])
        self.assertEqual([step[2]["count"] for step in rounds], [1, 0, 0])
        packed = [[(src, i) for i in range(sum(row))] for src, row in enumerate(send)]
        incoming = [[None] * sum(row) for row in recv]
        output = [[None] * sum(row) for row in send]

        def move(payload, buffers, steps):
            for step in steps:
                for edge in step:
                    a, b, n = edge["send_offset"], edge["recv_offset"], edge["count"]
                    buffers[edge["dst"]][b:b+n] = payload[edge["src"]][a:a+n]

        move(packed, incoming, rounds)
        self.assertEqual(incoming, [[(1, 0)], [*packed[0], (1, 1), (1, 2)]])
        move(incoming, output, plan_chunks(recv, send, 3))
        self.assertEqual(output, packed)

    def test_never_accept_mismatched_or_malformed_peer_counts(self):
        for invalid in ([[1, 0], [0, 1]], [[1, -1], [0, 1]], [[1, 2], [0, True]], [[1, 2], [0]]):
            with self.assertRaises(ValueError):
                plan_chunks([[1, 0], [2, 1]], invalid)
        with self.assertRaises(ValueError):
            plan_chunks([[1, 0], [2, 1]], [[1, 2], [0, 1]], 1)
