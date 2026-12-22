"""Check the DSV4.1 key-bank rewrite and reject visible intermediates."""
from pathlib import Path
import unittest

from graph_rsi.tools.graph.codepass import transform

try:
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

PASS = (Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/dsv41/gather.py").read_bytes()


@unittest.skipIf(torch is None, "Needs PyTorch")
class GatherTest(unittest.TestCase):
    def test_skew_keeps_values_and_rejects_bad_indices(self):
        source = (Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/dsv41/spread_zero.py").read_bytes()

        def f(x, ids):
            rows = torch.index_select(x.view(-1, 128), 0, ids.view(-1))
            return rows.view(1, 256, 512, 128).float().neg()

        b = torch.randn(1, 1152, 128, dtype=torch.bfloat16)
        b[0, 0, 0] = -0.
        idx = torch.randint(0, 1152, (256, 512))
        idx[:, :412] = 0
        gm = make_fx(f)(b, idx)
        self.assertGreater(transform(gm, [source])["hits"][0], 0)
        expected, actual = f(b, idx), gm(b, idx)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual.signbit(), expected.signbit()))
        for bad in (1152, -1):
            idx[0, 0] = bad
            with self.assertRaises((IndexError, RuntimeError)):
                gm(b, idx)

    def test_only_private_large_gathers(self):
        for width, extra, n, edited in [
            (128, False, 64, True), (512, False, 64, True), (512, True, 64, False),
            (32, False, 64, False), (128, False, 4, False),
        ]:
            with self.subTest(width=width, extra=extra, n=n):
                def model(b, i):
                    y = torch.index_select(b, 0, i)
                    z = y.view(1, 2, n // 2, width).float()
                    return (torch.neg(z), y) if extra else torch.neg(z)

                b = torch.randn(16, width, dtype=torch.bfloat16)
                ids = torch.arange(n, dtype=torch.int64).remainder(16)
                b[0, 0] = -0.
                gm = make_fx(model)(b, ids)
                if not edited:
                    with self.assertRaisesRegex(ValueError, "no_effect"):
                        transform(gm, [PASS])
                    continue
                ref = gm(b, ids)
                audit = transform(gm, [PASS])
                self.assertGreater(audit["hits"][0], 0)
                actual = gm(b, ids)
                self.assertTrue(torch.equal(ref, actual))
                self.assertTrue(torch.equal(ref.signbit(), actual.signbit()))
                self.assertEqual(actual.stride(), ref.stride())
                with self.assertRaisesRegex(ValueError, "no_effect"):
                    transform(gm, [PASS])
