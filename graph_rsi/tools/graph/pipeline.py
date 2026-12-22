"""Connect a generated rewrite to HyperParallel's graph trainer pass pipeline."""
from __future__ import annotations

from contextlib import contextmanager
import sys
from pathlib import Path

from graph_rsi.backends.cpu.fx import SynthesizedPass, synthesize, validate_rule


def attach(pipeline, rules):
    """Install after native scheduling, before any split or terminal backend.

    This hook accepts a built PassPipeline, not an already compiled/captured graph.
    It is also usable on a joint graph supplied by the training process.
    """
    return _attach(pipeline, SynthesizedPass(rules))


def _attach(pipeline, extension):
    if any(getattr(p, "name", None) == extension.name for p in pipeline.passes):
        raise ValueError("Graph pass already installed")
    terminal = {"PpPass", "InductorPass", "ACLGraphPass"}
    names = [type(p).__name__ for p in pipeline.passes]
    if names[:2] != ["DeadCodeEliminationPass", "CanonicalizeGraphPass"]:
        raise ValueError("Expected a built HyperParallel pipeline")
    index = next((i for i, name in enumerate(names) if name in terminal), len(names))
    if any(name not in terminal for name in names[index:]):
        raise ValueError("Unexpected pass after terminal backend")
    pipeline.passes.insert(index, extension)
    return extension


def design_for(compiler, profile):
    """Synthesize for a compiled reference with the actual pre-backend FX nodes."""
    graph = compiler.joint_graph
    if graph is None:
        raise ValueError("Compile a baseline before planning")
    return synthesize(graph.graph_module, profile)


def training_pass(compiler, rules):
    """Intercept the trainer's first lazy compile inside an isolated worker."""
    if not isinstance(rules, list) or len(rules) > 64:
        raise ValueError("Invalid graph rule list")
    return _training_pass(compiler, SynthesizedPass([validate_rule(rule) for rule in rules]))


@contextmanager
def _training_pass(compiler, extension):
    """Attach one audited extension only to this compiler's native pipeline."""
    from unittest.mock import patch
    from hyper_parallel.compile.passes.pipeline import PassPipeline

    if compiler.joint_graph is not None:
        raise ValueError("A fresh GraphCompiler is required for each candidate")
    installed = []
    build = PassPipeline.build

    def with_candidate(pipe):
        result = build(pipe)
        if pipe.config is compiler.pass_config:
            installed.append(_attach(result, extension))
        return result

    # Only inside an isolated worker. Never patch a concurrent training service.
    audit = {}
    with patch.object(PassPipeline, "build", with_candidate):
        yield audit
    if len(installed) != 1 or installed[0].audit is None or 0 in installed[0].audit["hits"]:
        raise ValueError("Candidate did not match the joint graph")
    audit.update(installed[0].audit)


def compile_with_pass(compiler, rules, **inputs):
    """Explicit compile for a fresh GraphCompiler with the same guarded hook."""
    with training_pass(compiler, rules) as audit:
        compiler.compile(**inputs)
    return audit


def _load(hp):
    hp = hp.resolve(strict=True)
    sys.path.insert(0, str(hp))
    try:
        from hyper_parallel.compile.passes import pipeline
    finally:
        sys.path.pop(0)
    if Path(pipeline.__file__).resolve() != hp / "hyper_parallel/compile/passes/pipeline.py":
        raise RuntimeError("Loaded HyperParallel from the wrong installation")
    return pipeline


def apply_upstream(gm, rules, hp: Path):
    """Exercise the upstream pipeline on CPU, without a distributed runtime."""
    pipeline = _load(hp)
    config = pipeline.PassConfig(fsdp_enabled=False, enable_overlap=False,
                                 fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False)
    built = pipeline.PassPipeline.from_config(config)
    extension = attach(built, rules)
    result = built.run(gm)
    if result is not gm or extension.audit is None:
        raise RuntimeError("Expected a single in-place FX pipeline")
    return dict(extension.audit, pipeline=[type(p).__name__ for p in built.passes])
