"""Independent CPU training check through HyperParallel's actual graph compiler."""
from __future__ import annotations

from copy import deepcopy
from statistics import median
from time import perf_counter_ns

from graph_rsi.backends.cpu.fx import _inputs, _loss, _rank, probe
from graph_rsi.tools.graph.pipeline import apply_upstream, compile_with_pass


def observe(hp, rules, prior, graph):
    """Validate minibatches against eager and plan on the native joint graph.

    A separate make_fx trace includes the SGD update and probes input gradients.
    The native path traces forward/backward, then runs the optimizer outside
    the graph, just as the trainer does. Neither path supplies hardware MFU.
    """
    import torch

    result = probe(rules, prior, pipeline=lambda gm, items: apply_upstream(gm, items, hp), graph=graph)
    from hyper_parallel.compile import GraphCompiler, PassConfig

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(_inputs(1337, graph)[0])

        def forward(self, a, b):
            return _loss(self.weight, a, b, graph=graph)

    def objective(model, *, a, b):
        return model(a, b)

    def batch(seed):
        _, a, b = _inputs(seed, graph)
        return dict(a=a, b=b)

    torch.set_num_threads(1)
    eager = Toy()
    model = deepcopy(eager)
    config = PassConfig(fsdp_enabled=False, enable_overlap=False,
                        fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False)
    compiler = GraphCompiler(model, objective, config, device=torch.device("cpu"))
    audit = compile_with_pass(compiler, rules, **batch(1337))
    optimizers = [torch.optim.SGD(m.parameters(), lr=0.01) for m in (model, eager)]
    for seed in (1337, 2026):
        inputs = batch(seed)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        expected = eager(**inputs)
        expected.backward()
        actual, _ = compiler.forward_backward(**inputs)
        if not torch.equal(expected, actual) or not torch.equal(model.weight.grad, eager.weight.grad):
            raise ValueError("numerical_mismatch")
        for opt in optimizers:
            opt.step()
        if not torch.equal(model.weight, eager.weight):
            raise ValueError("numerical_mismatch")

    def run_step():
        model.zero_grad(set_to_none=True)
        compiler.forward_backward(**inputs)

    # Independent CPU diagnostic, deliberately excluded from the synthetic
    # two-rank MFU decision. Keep compilation and profiling out of the window.
    elapsed = []
    for step in range(23):
        start = perf_counter_ns()
        run_step()
        optimizers[0].step()
        if step >= 3:
            elapsed.append((perf_counter_ns() - start) / 1000)

    for _ in range(2):
        run_step()
    with torch.autograd.profiler.profile(use_device=None, use_kineto=False) as prof:
        for _ in range(2):
            run_step()
    rows = [dict(name=e.key.removeprefix("aten::"), us=float(e.self_cpu_time_total), count=e.count)
            for e in prof.key_averages() if e.key.startswith("aten::") and e.self_cpu_time_total > 0]
    total = sum(row["us"] for row in rows)
    for row in rows:
        row["share"] = row["us"] / total
    profile = dict(source="torch_cpu", graph="HyperParallel.GraphCompiler", steps=2, warmup=2, comm_fraction=None,
                   ops=sorted(rows, key=lambda row: -row["us"]))
    # Require the same legal pattern in both the independent trace and native graph.
    gm = compiler.joint_graph.graph_module
    ideas, sites = _rank(gm, prior or profile)
    measured = _rank(gm, profile)[0]
    result["designs"] = [rule for rule in ideas if rule in result["designs"] and rule in measured]
    result["sites"] = sites
    result["profile"] = profile
    result["native"] = dict(audit=audit, passed=True, updates=2, cpu_step_median_us=median(elapsed),
                            cpu_step_us=elapsed, cpu_warmup=3,
                            nodes=sum(n.op == "call_function" for n in gm.graph.nodes))
    return result
