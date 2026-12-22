"""Offline upstream identity and collective-report checks. No graph is executed."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest import TestCase
from unittest.mock import Mock, patch

from graph_rsi.tools.graph import upstream_guard as guard


class UpstreamGuardTest(TestCase):
    def test_checkout_binding_and_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            modules = {}
            for name in ("hyper_parallel.compile.pass_config", "hyper_parallel.compile.passes.base",
                         "hyper_parallel.compile.passes.fixture"):
                module = modules[name] = ModuleType(name)
                file = Path(tmp).joinpath(*name.split(".")).with_suffix(".py")
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
                module.__file__ = str(file)
            config = modules["hyper_parallel.compile.pass_config"]
            config.PassConfig = type("PassConfig", (), {"__module__": config.__name__, "validate": Mock()})
            base = modules["hyper_parallel.compile.passes.base"]
            base.GraphPass = type("GraphPass", (), {"__module__": base.__name__})
            # A placeholder class with no implementation. Validation must never call run.
            module.FixturePass = type("FixturePass", (base.GraphPass,), {"__module__": name, "run": Mock()})
            request = dict(module=name, name="FixturePass", config={})
            with patch.dict(sys.modules, modules), patch.dict(os.environ, HP_ROOT=tmp):
                guard.validate(request)
                config.PassConfig.validate.assert_called_once()
                module.FixturePass.run.assert_not_called()
                config.PassConfig.validate.side_effect = ValueError("invalid config")
                with self.assertRaisesRegex(ValueError, "invalid config"):
                    guard.validate(request)
                module.__file__ = __file__
                with self.assertRaisesRegex(ValueError, "pinned"):
                    guard.validate(request)
                module.FixturePass = object
                with self.assertRaisesRegex(ValueError, "GraphPass"):
                    guard.validate(request)

    def setUp(self):
        torch = ModuleType("torch")
        dist = torch.distributed = ModuleType("torch.distributed")
        c10d = dist.distributed_c10d = ModuleType("torch.distributed.distributed_c10d")
        c10d._resolve_process_group = Mock(return_value=object())
        dist.is_initialized = Mock(return_value=True)
        dist.get_world_size = Mock(return_value=2)
        dist.get_process_group_ranks = Mock(return_value=[0, 1])
        dist.all_gather_object = Mock(side_effect=lambda out, item: out.__setitem__(slice(None), [item, item]))
        self.dist = dist
        imports = patch.dict(sys.modules, {m.__name__: m for m in (torch, dist, c10d)})
        imports.start()
        self.addCleanup(imports.stop)

    def test_group_membership_and_sequence(self):
        group = dict(members=(0, 1), sequence="a")
        good = {"x": group}
        guard.check([good, good])
        for other in (None, {}, {"x": dict(group, sequence="b")}, {"x": dict(group, members=(1, 0))}):
            with self.subTest(other=other), self.assertRaises(ValueError):
                guard.check([good, other])
        for members in ((0, 0, 1), (1,), (-1, 0, 1), (0, 1, 2)):
            with self.subTest(members=members), self.assertRaises(ValueError):
                guard.check([{"x": dict(group, members=members)}] * 2)

    def test_local_order_and_filtering(self):
        a = dict(target="_c10d_functional.fixture.default", comm_group="g", state_idx=0)
        b = dict(target="_c10d_functional.fixture", args=[None, "g"], state_idx=1)
        wait = dict(target="_c10d_functional.wait_tensor.default", comm_group="g")
        with patch("graph_rsi.tools.graph.codepass._graph", side_effect=lambda rows: rows):
            report = guard._local([a, b], self.dist)
            self.assertEqual(report["g"]["members"], (0, 1))
            self.assertEqual(report, guard._local([a, wait, dict(target="aten.fixture"), b], self.dist))
            with self.assertRaises(ValueError):
                guard.check([report, guard._local([b, a], self.dist)])

    def test_verify_requires_peers_and_votes_on_local_failure(self):
        self.dist.is_initialized.return_value = False
        with self.assertRaisesRegex(ValueError, "live group"):
            guard.verify(None, {}, {})
        self.dist.all_gather_object.assert_not_called()
        self.dist.is_initialized.return_value = True
        opaque = Mock(meta={}, args=())
        before = {opaque: ("collective", None, json.dumps({"target": "c10d.fixture"}), None)}
        with patch.object(guard, "_local", return_value={}) as local:
            guard.verify(None, before, before)
            with self.assertRaisesRegex(ValueError, "Missing"):
                guard.verify(None, before, {})
            local.assert_called_once()
            self.assertIsNone(self.dist.all_gather_object.call_args.args[1])
            local.side_effect = RuntimeError("unknown group")
            with self.assertRaisesRegex(ValueError, "Missing"):
                guard.verify(None, before, before)
            opaque.meta["comm_group"] = "new"
            with self.assertRaisesRegex(ValueError, "Missing"):
                guard.verify(None, before, before, original={opaque: {}})
            self.assertEqual(local.call_count, 2)
            self.assertEqual(self.dist.all_gather_object.call_count, 4)
            self.assertIsNone(self.dist.all_gather_object.call_args.args[1])
