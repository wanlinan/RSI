"""Bind exact HyperParallel edits to a fresh torchrun rank, never the shared checkout.

Like graph rewrites, these are trusted training code. Structural checks restrict
edits to model computation and keep the trainer, recipe and verifier out of scope.
"""
from __future__ import annotations

import ast
import builtins
import importlib.machinery
import linecache
import re
import sys
from contextlib import contextmanager
from pathlib import Path

from graph_rsi.experiment.records import sha


_SCOPES = ("models/", "components/", "distributed/", "collectives/", "compile/", "core/",
           "ops/", "kernels/", "functional/", "parallel/")
_CONTROL = re.compile(
    r"(?:^|[/_])(?:trainer|training|train|validate|validation|verification|verify|judge|evaluation|"
    r"accuracy|benchmark|tests|datasets?|dataloader|tokenizer|config(?:uration)?|recipe|"
    r"checkpoints?|serialization|profiling|profiler|logging|metrics|environment|launcher|io|"
    r"builders?|seed|data_loader|data_reader|data_pipeline)(?:[/_]|$)")
_BLOCKED = {"open", "exec", "eval", "compile", "globals", "locals", "vars", "getattr", "setattr", "delattr",
            "sys", "os", "pathlib", "subprocess", "importlib", "socket", "requests", "shutil", "inspect",
            "pickle", "graph_rsi", "load", "save", "load_library", "manual_seed", "exit", "quit",
            "builtins", "ctypes", "multiprocessing", "environ", "Path", "system", "popen", "io",
            "read_bytes", "write_bytes", "read_text", "write_text", "unlink", "mkdir", "input", "print"}


def api():
    return dict(kind="hp_patch", source='hp_edits = (("hyper_parallel/...py", "exact old text", "new text"),)',
                paths=["hyper_parallel/" + path for path in _SCOPES],
                rules="Edit tracked computation modules, including tensor helpers and autograd.Function pairs. "
                      "Preserve inputs/outputs, collective protocol and training semantics. The FX graph must change or the edited code must run on every rank. "
                      "No new imports, file or system access, trainer, dataset or verification edits.")


_JOINT = b"# graph_rsi.hp_overlay.v1 "


def joint(raw: bytes):
    return raw.startswith(_JOINT)


def combine(source: str, overlay: str) -> str:
    """Keep the FX program readable and bind its HP edits into the same signed layer."""
    changes = parse(overlay.encode())
    if not changes or joint(overlay.encode()) or joint(source.encode()) or parse(source.encode()):
        raise ValueError("Expected an ordinary graph implementation and one HyperParallel patch")
    return _JOINT.decode() + ascii(changes) + "\n" + source


def source_only(raw: bytes):
    """Only a pure HP layer is exempt from FX review and execution."""
    return bool(parse(raw)) and not joint(raw)


def parse(raw: bytes):
    """Return the HP portion of one layer, or () for an ordinary FX layer."""
    if joint(raw):
        line, _, graph = raw.partition(b"\n")
        if not graph.strip() or joint(graph) or parse(graph):
            raise ValueError("Expected one FX program after the HyperParallel overlay")
        changes = parse(b"hp_edits = " + line[len(_JOINT):])
        if not changes or line != _JOINT + ascii(changes).encode():
            raise ValueError("Invalid HyperParallel overlay")
        return changes
    if b"hp_edits" not in raw:
        return ()
    body = ast.parse(raw.decode("utf-8-sig")).body
    if not any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "hp_edits"
                                                for t in n.targets) for n in body):
        return ()
    if len(body) != 1 or len(body[0].targets) != 1:
        raise ValueError("hp_patch accepts only hp_edits = ((path, old, new), ...)")
    edits = ast.literal_eval(body[0].value)
    if type(edits) is not tuple or not edits:
        raise ValueError("Expected a nonempty tuple of HyperParallel edits")
    for edit in edits:
        if type(edit) is not tuple or len(edit) != 3 or not all(isinstance(s, str) and "\0" not in s for s in edit):
            raise ValueError("Each source edit requires (path, old, new) strings")
        path, old, new = edit
        if (not re.fullmatch(r"hyper_parallel/(?:[a-zA-Z_]\w*/)*[a-zA-Z_]\w*\.py", path, re.ASCII)
                or path.endswith("/__init__.py")
                or not path.removeprefix("hyper_parallel/").startswith(_SCOPES)
                or _CONTROL.search(path[:-3].lower()) or re.search(r"/data(?:/|\.py$)", path, re.I)):
            raise ValueError("Expected a HyperParallel computation module outside trainer, data and validation")
        if not old.strip() or old == new:
            raise ValueError("Expected an exact nonempty change")
    return edits


def _autograd_helper(helper):
    """A computation class can only define a forward/backward pair."""
    if (helper.decorator_list or helper.keywords or getattr(helper, "type_params", ())
            or len(helper.bases) != 1 or ast.unparse(helper.bases[0]) != "torch.autograd.Function"
            or len(helper.body) != 2 or not all(isinstance(n, ast.FunctionDef) for n in helper.body)
            or {n.name for n in helper.body} != {"forward", "backward"}):
        raise ValueError("Expected torch.autograd.Function with forward and backward only")
    for fn in helper.body:
        args = fn.args
        if (len(fn.decorator_list) != 1 or not isinstance(fn.decorator_list[0], ast.Name)
                or fn.decorator_list[0].id != "staticmethod" or fn.returns or getattr(fn, "type_params", ())
                or args.defaults or args.kwonlyargs or args.posonlyargs or args.vararg or args.kwarg
                or not args.args or args.args[0].arg != "ctx" or any(a.annotation for a in args.args)
                or _sensitive(ast.Module(fn.body, type_ignores=[]))):
            raise ValueError("Use unannotated @staticmethod tensor methods with ctx first and no imports or defaults")


def _check_helper(node):
    if isinstance(node, ast.ClassDef):
        return _autograd_helper(node)
    # Function decorators, defaults and annotations run at module import time.
    args = node.args
    defaults = [*args.defaults, *args.kw_defaults]
    annotations = [node.returns] + [a.annotation for a in ast.walk(args) if isinstance(a, ast.arg)]
    if (node.decorator_list or getattr(node, "type_params", ())
            or any(v is not None and not isinstance(v, ast.Constant) for v in defaults)
            or any(not isinstance(v, (ast.Name, ast.Constant)) and ast.unparse(v) != "torch.Tensor"
                   for v in annotations if v is not None)
            or _sensitive(node)):
        raise ValueError("Expected a plain computation helper without executable defaults or imports")


def _surface(tree, original=None):
    """Keep existing APIs and import-time behavior. Allow new literal keyword options."""
    bodies, keyword_counts = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("__"):
            args = node.args
            if original is not None and len(bodies) < len(original):
                start = original[len(bodies)]
                for arg, default in zip(args.kwonlyargs[start:], args.kw_defaults[start:], strict=True):
                    if not isinstance(default, ast.Constant) or not (
                            arg.annotation is None or isinstance(arg.annotation, (ast.Name, ast.Constant))):
                        raise ValueError("New keyword options must be optional with literal defaults and simple annotations")
                del args.kwonlyargs[start:]
                del args.kw_defaults[start:]
            keyword_counts.append(len(args.kwonlyargs))
            bodies.append(ast.Module(node.body, type_ignores=[]))
            node.body = []
    return ast.dump(tree), bodies, keyword_counts


def _sensitive(body):
    from collections import Counter
    def blocked(node):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef)):
            return True
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
        return name.startswith("__") or name in _BLOCKED
    return Counter(ast.dump(node) for node in ast.walk(body) if blocked(node))


def _match_tensor_fields(original, candidate):
    """Ignore widening an internal tensor field to an already used optional type.

    Only normalize the trees for comparison. Never evaluate annotations, alter
    defaults or accept new type expressions in the module namespace.
    """
    for old, new in zip(original.body, candidate.body):
        if not (isinstance(old, ast.ClassDef) and isinstance(new, ast.ClassDef)
                and old.name == new.name and old.name.startswith("_")
                and any(ast.unparse(d) == "dataclass(frozen=True)" for d in old.decorator_list)):
            continue
        optional = "Optional[torch.Tensor]"
        if not any(isinstance(n, ast.AnnAssign) and ast.unparse(n.annotation) == optional for n in old.body):
            continue
        for a, b in zip(old.body, new.body):
            if (isinstance(a, ast.AnnAssign) and isinstance(b, ast.AnnAssign)
                    and a.value is None and b.value is None and isinstance(a.target, ast.Name)
                    and ast.unparse(a.annotation) == "torch.Tensor" and ast.unparse(b.annotation) == optional):
                b.annotation = a.annotation


def _check_change(old, new):
    original, candidate = ast.parse(old), ast.parse(new)
    compile(candidate, "<hp_patch>", "exec", dont_inherit=True)
    declarations = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    existing = {n.name for n in original.body if isinstance(n, declarations)}
    reserved = set(vars(builtins)) | _BLOCKED
    for n in ast.walk(original):
        if isinstance(n, ast.Name):
            reserved.add(n.id)
        elif isinstance(n, ast.alias):
            reserved.add(n.asname or n.name.split(".")[0])
    # Remove only validated, fresh module definitions before comparing the original API.
    for n in list(candidate.body):
        if not isinstance(n, (ast.FunctionDef, ast.ClassDef)) or n.name in existing:
            continue
        if n.name in reserved or n.name.startswith("__"):
            raise ValueError("Computation helpers cannot shadow existing names")
        _check_helper(n)
        reserved.add(n.name)
        candidate.body.remove(n)
    _match_tensor_fields(original, candidate)
    surface, before, keywords = _surface(original)
    updated, after, _ = _surface(candidate, keywords)
    if surface != updated:
        raise ValueError("Preserve module setup and existing computation signatures")
    changed = False
    for previous, current in zip(before, after, strict=True):
        if ast.dump(previous) == ast.dump(current):
            continue
        changed = True
        if _sensitive(current) - _sensitive(previous):
            raise ValueError("Unsupported dependency or operation in HyperParallel edit")
    if not changed:
        raise ValueError("no_effect")


def prepare(root, layers, *, prior=None):
    """Resolve all layers in chain order. The launcher already checks the clean HP revision."""
    from graph_rsi.backends.npu.experiment import REVISION
    from graph_rsi.tools.hp_reader import _inventory, _sources

    groups = [parse(layer) for layer in layers]
    edits = [item for group in groups for item in group]
    if not edits:
        return {}
    root = Path(root).resolve(strict=True)
    inventory = _inventory(root, REVISION)
    paths = dict.fromkeys(path for path, _, _ in edits)
    if not paths.keys() <= inventory.keys():
        raise ValueError("HyperParallel patch targets must be tracked Python files")
    originals = dict(_sources(root, {path: inventory[path] for path in paths}))
    sources = {k: v.decode("utf-8-sig") for k, v in originals.items()}
    for i, group in enumerate(groups):
        if prior is not None and i and i == len(groups) - 1:
            # Preserve the exact source before the appended layer, including previous HP edits.
            prior.update({p[:-3].replace("/", "."): sources[p] for p, _, _ in group})
        for path, old, new in group:
            if sources[path].count(old) != 1:
                raise ValueError(f"Expected exactly one matching source span in {path}")
            sources[path] = sources[path].replace(old, new, 1)
    modules = {}
    for path, text in sources.items():
        file = root / path
        if file.resolve(strict=True) != file or file.read_bytes() != originals[path]:
            raise ValueError("Unexpected HyperParallel source identity")
        _check_change(originals[path].decode("utf-8-sig"), text)
        modules[path[:-3].replace("/", ".")] = file, text
    return modules


class _Overlay:
    """In-memory rank-local source with normal module identities and no pyc reads or writes."""
    def __init__(self, modules):
        self.modules = modules
        self.loaded = {}
        self.compiled = {}
        self.previous = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.modules:
            return None
        expected, _ = self.modules[fullname]
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or not spec.origin or Path(spec.origin).resolve() != expected:
            raise ImportError("Unexpected HyperParallel import location")
        spec.loader = self
        return spec

    def create_module(self, spec):
        return None

    def get_source(self, fullname):
        return self.modules[fullname][1]

    def exec_module(self, module):
        path, text = self.modules[module.__name__]
        # Traceback/inspect (including graph-tracer source lookup) must see the
        # exact compiled text, without touching the checkout or its pyc files.
        name = str(path)
        self.previous.setdefault(name, linecache.cache.get(name))
        linecache.cache[name] = (len(text), None, text.splitlines(keepends=True), name)
        code = compile(text, name, "exec", dont_inherit=True)
        self.compiled[module.__name__] = code
        exec(code, module.__dict__)
        self.loaded[module.__name__] = sha(text.encode())

    @contextmanager
    def record_execution(self, audit, *, prior=None):
        """Only the second warmup step. A module import does not prove execution."""
        from difflib import SequenceMatcher
        from types import CodeType

        hp = audit.get("python", audit.get("comparison", {})).get("hp")
        incremental = hp and hp["original"] != hp["traced"]
        if not hp or (incremental and (not prior or not hasattr(sys, "monitoring"))):
            yield
            return
        if not hasattr(sys, "monitoring"):
            raise ValueError("Runtime-only changes require Python 3.12 for execution evidence")
        monitor = sys.monitoring
        targets, hits = {}, {}

        def visit(code, name, lines):
            if any(line in lines for _, _, line in code.co_lines()):
                targets[code] = name, lines
            for child in code.co_consts:
                if isinstance(child, CodeType):
                    visit(child, name, lines)

        for name, (file, source) in self.modules.items():
            if incremental and name not in prior:
                continue
            before = (prior[name] if incremental else file.read_text(encoding="utf-8-sig")).splitlines()
            diff = SequenceMatcher(None, before, source.splitlines(), autojunk=False)
            lines = {n for op, _, _, start, stop in diff.get_opcodes() if op != "equal"
                     for n in range(start + 1, stop + 1)}
            visit(self.compiled[name], name, lines)
            hits[name] = set()

        def line_hit(code, line):
            name, lines = targets[code]
            if line in lines:
                hits[name].add(line)
            return monitor.DISABLE

        tool = next(i for i in range(6) if monitor.get_tool(i) is None)
        monitor.use_tool_id(tool, "HyperParallel warmup")
        try:
            monitor.register_callback(tool, monitor.events.LINE, line_hit)
            for code in targets:
                monitor.set_local_events(tool, code, monitor.events.LINE)
            yield
        finally:
            for code in targets:
                monitor.set_local_events(tool, code, 0)
            monitor.register_callback(tool, monitor.events.LINE, None)
            monitor.free_tool_id(tool)
        if not hits or not all(hits.values()):
            if incremental:
                return  # The new layer may instead have changed the captured graph.
            raise ValueError("no_effect: no executed change in warmup")
        lines = {name: sorted(values) for name, values in hits.items()}
        if incremental:
            hp["runtime_delta"] = dict(before={n: sha(prior[n].encode()) for n in hits}, lines=lines)
        else:
            hp["executed_lines"] = lines

    def receipt(self):
        if self.loaded.keys() != self.modules.keys():
            raise ValueError("Not every patched module was imported before graph capture")
        return dict(self.loaded)


@contextmanager
def overlay(modules):
    if modules.keys() & sys.modules.keys():
        raise ValueError("HyperParallel source already imported before binding the candidate")
    finder = _Overlay(modules)
    sys.meta_path.insert(0, finder)
    try:
        yield finder
    finally:
        sys.meta_path.remove(finder)
        for name, cached in finder.previous.items():
            if cached is None:
                linecache.cache.pop(name, None)
            else:
                linecache.cache[name] = cached
        # Every training leg has its own process. Drop any overlay modules on unwind as well.
        for name in finder.loaded:
            module = sys.modules.get(name)
            if getattr(module, "__loader__", None) is finder:
                del sys.modules[name]
                parent, _, child = name.rpartition(".")
                scope = sys.modules.get(parent)
                if scope and vars(scope).get(child) is module:
                    delattr(scope, child)
