"""Conservative preflight for trusted FX source. This is not a Python sandbox."""
import ast
import builtins
import json
import math
import re
import textwrap
from io import BytesIO
from tokenize import detect_encoding

from graph_rsi.tools.graph import hp_patch

_MARKER = "# graph-rsi-chain-v1\n"
_IMPORTS = {"torch", "math", "operator"}
_FROM = {"torch._subclasses.fake_tensor": "FakeTensor",
         "torch.fx.passes.shape_prop": "_extract_tensor_metadata"}
_BUILTINS = set("""
abs all any bool dict enumerate float frozenset int isinstance iter len list max min next
range reversed round set slice sorted str sum tuple type zip RuntimeError ValueError
""".split())
_TORCH = set("""
Tensor SymInt SymBool SymFloat Size dtype device layout strided contiguous_format channels_last
float float16 float32 float64 bfloat16 bool int int8 int16 int32 int64 uint8 long half
empty empty_like empty_strided zeros_like ones_like
""".split())
_MEMBERS = set("""
graph nodes args kwargs target name op users meta next prev all_input_nodes
call_function inserting_before inserting_after erase_node lint recompile eliminate_dead_code
replace_input_with replace_all_uses_with update_arg update_kwarg prepend append is_impure
startswith endswith removesuffix get setdefault update copy keys values items add discard remove count index pop extend
shape ndim dim size dtype layout stride device type storage_offset numel is_contiguous
is_conj is_neg is_nested requires_grad fake_mode float to new_empty new_empty_strided
_schema arguments returns alias_info is_mutable is_write default_value
""".split())
_LAYOUT = {"view", "reshape", "transpose", "permute", "movedim", "flatten", "unflatten", "squeeze", "unsqueeze"}
_OTHER = {"operator": {"getitem", "add", "sub", "mul", "truediv", "floordiv", "neg"},
          "math": {"prod", "ceil", "floor", "sqrt", "isfinite", "isclose", "log2", "inf", "pi"}}
# Out-of-place compute schemas in the pinned torch-npu environment.
_NPU_COMPUTE = {"npu_add_rms_norm", "npu_rms_norm", "npu_fast_gelu", "npu_rotary_mul", "npu_swiglu"}
_PRIVATE_ATEN = {"_to_copy", "_softmax", "_log_softmax", "_softmax_backward_data",
                 "_log_softmax_backward_data", "_unsafe_view", "_reshape_alias"}
_RESERVED = (set(vars(builtins)) - _BUILTINS) | _IMPORTS | set(_FROM.values())


def python_api():
    """Expose the static source checks without importing or running candidate code."""
    return dict(rewrite="rewrite(gm) 原地改图，连续调用两次结果须相同。使用 torch 时显式 import torch。"
                        "仅返回 None 或 gm，勿返回修改数。回放检查 gm.graph，gm.recompile() 仅在真机实际编译。",
                members=sorted(_MEMBERS), metadata_layout=sorted(_LAYOUT), builtins=sorted(_BUILTINS),
                torch=sorted(_TORCH | {"ops", "fx", "_ops"}), allowed_from=dict(_FROM),
                modules={name: sorted(items) for name, items in _OTHER.items()},
                fx=["Node", "GraphModule", "map_arg"], private_aten=sorted(_PRIVATE_ATEN),
                npu_compute=[f"torch.ops.npu.{op}.default" for op in sorted(_NPU_COMPUTE)],
                hp_patch=hp_patch.api(),
                runtime="targets = ('fx_name', ...) and def kernel(...) matching each pure non-aliasing "
                        "ATen call. Return equivalent outputs without RNG, mutations, out= or FX access.")


def _fail(node, message):
    raise ValueError(f"第 {getattr(node, 'lineno', 1)} 行，{message}")


def _metadata_layout(node):
    """Allow out-of-place layout propagation on an FX value, not arbitrary receivers."""
    if node.attr not in _LAYOUT or not isinstance(node.ctx, ast.Load):
        return False
    value = node.value
    while isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr in _LAYOUT:
        value = value.func.value
    return (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Attribute)
            and value.value.attr == "meta" and isinstance(value.slice, ast.Constant)
            and value.slice.value == "val")


def _attribute(node, aliases):
    parts, base = [], node
    while isinstance(base, ast.Attribute):
        parts.insert(0, base.attr)
        base = base.value
    root = base.id if isinstance(base, ast.Name) else None
    if isinstance(node.ctx, ast.Store):
        if root in _IMPORTS | aliases or node.attr not in {"args", "kwargs", "target", "meta"}:
            _fail(node, "只能设置 FX 节点的参数、目标或元数据")
    if root in _OTHER:
        ok = len(parts) == 1 and parts[0] in _OTHER[root]
    elif root in aliases or (root == "torch" and parts[:2] == ["ops", "aten"]):
        path = parts if root in aliases else parts[2:]
        ok = (len(path) <= 2 and all((k.isascii() and not k.startswith("_")) or k in _PRIVATE_ATEN for k in path)
              and not (path and path[0] in {"save", "load", "from_file"}))
    elif root == "torch" and parts[:2] == ["ops", "npu"]:
        ok = len(parts) == 2 or (parts[2] in _NPU_COMPUTE and parts[3:] in ([], ["default"]))
    elif root == "torch":
        ok = ((len(parts) == 1 and parts[0] in _TORCH | {"ops", "fx", "_ops"})
              or parts in (["fx", "Node"], ["fx", "GraphModule"], ["fx", "map_arg"],
                           ["_ops", "OpOverload"], ["_ops", "OpOverloadPacket"]))
    else:
        ok = node.attr in _MEMBERS or _metadata_layout(node)
    if not ok:
        _fail(node, f"不支持的属性 {node.attr}，请使用 python_api 中的接口")


def _aten_names(nodes):
    for stmt in nodes:
        if not isinstance(stmt, ast.Assign):
            continue
        for target in stmt.targets:
            pairs = [(target, stmt.value)]
            if isinstance(target, ast.Tuple) and isinstance(stmt.value, ast.Tuple):
                pairs = zip(target.elts, stmt.value.elts)
            for name, value in pairs:
                if (isinstance(name, ast.Name) and isinstance(value, ast.Attribute)
                        and value.attr == "aten" and ast.unparse(value) == "torch.ops.aten"):
                    yield name.id, name


def hp_request(tree: ast.Module) -> dict | None:
    """Recognize only an entire literal upstream request. Never import the target."""
    if not any(isinstance(n, (ast.Import, ast.ImportFrom)) and (
            isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "hyper_parallel"
            or isinstance(n, ast.Import) and any(a.name.split(".")[0] == "hyper_parallel" for a in n.names))
            for n in ast.walk(tree)):
        return None
    invalid = ValueError("上游调用只允许直接导入一个公开 Pass 类和 PassConfig，并在 rewrite(gm) 中使用标量字面量配置")
    if len(tree.body) != 3:
        raise invalid
    imports, fn = tree.body[:2], tree.body[2]
    module = name = None
    for stmt in imports:
        if (not isinstance(stmt, ast.ImportFrom) or stmt.level or len(stmt.names) != 1
                or stmt.names[0].asname or not stmt.module):
            raise invalid
        symbol = stmt.names[0].name
        if stmt.module == "hyper_parallel.compile.pass_config" and symbol == "PassConfig":
            continue
        if (module or not re.fullmatch(r"hyper_parallel\.compile\.passes(?:\.[A-Za-z][A-Za-z0-9_]*)+", stmt.module)
                or not re.fullmatch(r"[A-Z][A-Za-z0-9_]*Pass", symbol)):
            raise invalid
        module, name = stmt.module, symbol
    if not module or not isinstance(fn, ast.FunctionDef) or len(fn.body) != 1:
        raise invalid
    body = fn.body[0]
    if not isinstance(body, (ast.Expr, ast.Return)) or not isinstance(body.value, ast.Call):
        raise invalid
    call = body.value
    if len(call.args) != 2 or not isinstance(call.args[1], ast.Call):
        raise invalid
    config = {}
    for kw in call.args[1].keywords:
        if not kw.arg or kw.arg.startswith("_") or kw.arg in config:
            raise invalid
        value = kw.value
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.USub, ast.UAdd)):
            if not isinstance(value.operand, ast.Constant) or type(value.operand.value) not in (int, float):
                raise invalid
        elif not isinstance(value, ast.Constant) or type(value.value) not in (bool, int, float, str, type(None)):
            raise invalid
        scalar = ast.literal_eval(value)
        if type(scalar) is float and not math.isfinite(scalar):
            raise invalid
        config[kw.arg] = scalar
    # Compare the whole function, including signature, annotations, decorators,
    # both constructors and call order. Only validated keyword nodes can vary.
    prefix = "return " if isinstance(body, ast.Return) else ""
    expected = ast.parse(f"def rewrite(gm): {prefix}{name}().run(gm, PassConfig())").body[0]
    expected.body[0].value.args[1].keywords = call.args[1].keywords
    if ast.dump(fn) != ast.dump(expected):
        raise invalid
    return dict(module=module, name=name, config=config)


def _runtime(tree):
    """Distinguish a runtime implementation from a graph rewrite without importing it."""
    declarations = [n for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "targets" for t in n.targets)]
    if not declarations:
        return ()
    declaration = declarations[0]
    if (len(declarations) != 1 or len(declaration.targets) != 1
            or not isinstance(declaration.value, ast.Tuple) or not declaration.value.elts
            or not all(isinstance(item, ast.Constant) and isinstance(item.value, str)
                       and item.value.isidentifier() for item in declaration.value.elts)):
        _fail(declaration, "targets 需要一个非空的 FX 节点名字符串元组")
    names = tuple(item.value for item in declaration.value.elts)
    if len(set(names)) != len(names):
        _fail(declaration, "targets 不能包含重复节点名")
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    kernels = [n for n in functions if n.name == "kernel"]
    if len(kernels) != 1 or any(n.name in ("rewrite", "targets") for n in functions):
        _fail(declaration, "运行时实现需要一个 kernel 函数，不能同时提交 rewrite")
    if not any(isinstance(n, ast.Return) and n.value and not (
            isinstance(n.value, ast.Constant) and n.value.value is None) for n in _body(kernels[0])):
        _fail(kernels[0], "kernel 需要返回替换算子的计算结果")
    return names


def runtime_targets(raw: bytes) -> tuple[str, ...]:
    """Return declared FX names for one runtime layer, or () for a graph pass."""
    return _runtime(ast.parse(raw.decode("utf-8-sig")))


def _check_kernel(node):
    # This is an additional guard for trusted code, not a sandbox. The kernel
    # receives the FX call's actual arguments on every execution, never the graph.
    if (isinstance(node, (ast.AugAssign, ast.ImportFrom))
            or isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.ctx, ast.Store)
            or isinstance(node, ast.keyword) and node.arg in ("out", "generator")):
        _fail(node, "kernel 只能执行无副作用计算，不能修改输入或使用 out 参数")
    if isinstance(node, ast.Attribute):
        from graph_rsi.tools.profiler.fx import _RANDOM
        if (node.attr.endswith("_") or _RANDOM.search(node.attr + ".")
                or node.attr in {"graph", "fx", "_ops", "target", "meta", "out", "setdefault",
                                 "update", "discard", "remove", "pop", "append", "extend"}):
            _fail(node, "kernel 不能使用随机、原地或图修改操作")


def _constant(node):
    """Static data only. No calls, unpacking, mutable containers or shared state."""
    if isinstance(node, ast.Tuple):
        return all(_constant(item) for item in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)
                and _constant(node.operand))
    return isinstance(node, ast.Constant) and (
        type(node.value) in (str, int, bool, type(None)) or type(node.value) is float and math.isfinite(node.value))


def review(raw: bytes) -> None:
    """Reject unsupported source without importing torch or running the proposed code."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 256 * 1024:
        raise ValueError("Pass 需要 256 KiB 以内的 UTF-8 源码字节")
    if raw.startswith(_MARKER.encode()):
        unpack(raw)  # Validate each independent source and the exact generated wrapper.
        return
    try:
        if detect_encoding(BytesIO(raw).readline)[0] not in ("utf-8", "utf-8-sig"):
            raise ValueError("Pass 只支持 UTF-8 编码")
        source = raw.decode("utf-8-sig")
        tree = ast.parse(source)
        compile(tree, "<npu-pass>", "exec", dont_inherit=True)
    except (SyntaxError, UnicodeError, RecursionError, OverflowError) as exc:
        raise ValueError("Pass 源码编码、语法或嵌套层数无效") from exc

    # Source edits are literal data. The rank worker checks the exact changed
    # functions against the pinned training checkout before importing them.
    if hp_patch.source_only(raw):
        return

    # A native communication layer must be a single literal, audited request.
    # Never grant the native import to arbitrary generated Python.
    from graph_rsi.comm_pass import request
    if hp_request(tree) is not None or request(tree) is not None:
        return

    runtime = _runtime(tree)
    entry = "kernel" if runtime else "rewrite"
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if not runtime:
        if len(functions) != 1:
            raise ValueError("需要一个接收单个图模块的 rewrite(gm) 函数")
        args = functions[0].args
        if len(args.posonlyargs + args.args) != 1 or args.vararg or args.kwarg or args.kwonlyargs:
            raise ValueError("需要一个接收单个图模块的 rewrite(gm) 函数")
    occupied = _BUILTINS | {"_graph_arg"} | {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for n in tree.body:
        if (not runtime and isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id not in occupied
                and _constant(n.value)):
            occupied.add(n.targets[0].id)
            continue
        if (runtime and isinstance(n, ast.Assign) and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "targets"):
            continue
        if not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) and not (
                isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)):
            _fail(n, "请检查顶层声明，改图代码可用标量或元组常量、受限导入及函数定义")

    nodes = list(ast.walk(tree))
    names = _BUILTINS | _IMPORTS | set(_FROM.values())
    # ATen names are open-ended, but only the actual ATen namespace can use
    # them. Do not allow an alias to be rebound to torch or another module.
    bindings = dict(_aten_names(nodes))
    aliases = set(bindings)
    for n in nodes:
        if runtime:
            _check_kernel(n)
        if isinstance(n, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal, ast.Lambda,
                          ast.Delete, ast.While, ast.Try, ast.Yield, ast.YieldFrom, ast.NamedExpr,
                          ast.Match, ast.ExceptHandler)):
            _fail(n, "不支持这种控制结构，请使用普通函数和有限图遍历")
        if isinstance(n, ast.Import):
            if any(a.name not in _IMPORTS or a.asname for a in n.names):
                _fail(n, "只允许直接导入 torch、operator 或 math")
        if isinstance(n, ast.ImportFrom):
            if n.level or len(n.names) != 1 or n.names[0].asname or _FROM.get(n.module) != n.names[0].name:
                _fail(n, "仅支持从指定 Torch 模块导入 FakeTensor 和 _extract_tensor_metadata")
        if isinstance(n, (ast.FunctionDef, ast.arg)) or (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)):
            name = n.name if isinstance(n, ast.FunctionDef) else n.arg if isinstance(n, ast.arg) else n.id
            if (name.startswith("__") or name in _RESERVED or (name in aliases and bindings[name] is not n)
                    or (name == entry and n is not functions[0])):
                if name in aliases:
                    _fail(n, f"不能重复绑定 torch.ops.aten 的别名 {name}，可在辅助函数中直接用 torch.ops.aten")
                _fail(n, f"不允许覆盖保留名称 {name}")
            names.add(name)
        if isinstance(n, ast.FunctionDef):
            defaults = [*n.args.defaults, *filter(None, n.args.kw_defaults)]
            if (n.decorator_list or getattr(n, "type_params", None)
                    or any(not isinstance(d, ast.Constant) for d in defaults)):
                _fail(n, "请移除装饰器、非常量默认参数及类型参数")

    for n in nodes:
        if isinstance(n, ast.Name) and (n.id not in names or n.id.startswith("__")):
            _fail(n, f"不支持的名称 {n.id}")
        if isinstance(n, ast.Attribute):
            _attribute(n, aliases)
        if isinstance(n, ast.Call):
            if not isinstance(n.func, (ast.Name, ast.Attribute)):
                _fail(n, "不允许调用动态解析的对象")
            if isinstance(n.func, ast.Name) and n.func.id == "type" and (len(n.args) != 1 or n.keywords):
                _fail(n, "仅支持 type(x) 类型检查")
        if isinstance(n, (ast.FunctionDef, ast.arg, ast.AnnAssign)):
            annotation = n.returns if isinstance(n, ast.FunctionDef) else n.annotation
            if (annotation and not isinstance(annotation, (ast.Name, ast.Constant))
                    and not (isinstance(annotation, ast.Attribute) and ast.unparse(annotation) in
                             {"torch.fx.GraphModule", "torch.fx.Node", "torch.Tensor", "torch.dtype"})):
                _fail(n, "不支持可执行的注解")


_FX_EDITS = frozenset({
    "call_function", "erase_node", "replace_input_with", "replace_all_uses_with",
    "update_arg", "update_kwarg", "prepend", "append",
})


def _body(function):
    """Ignore unused helper bodies, literal dead branches and text after an exit."""
    todo = [function.body]
    while todo:
        block = todo.pop()
        for node in block:
            if not isinstance(node, ast.AST):
                continue
            if isinstance(node, ast.FunctionDef):
                continue
            if isinstance(node, (ast.If, ast.IfExp)) and isinstance(node.test, ast.Constant):
                kept = node.body if node.test.value else node.orelse
                todo.append(kept if isinstance(kept, list) else [kept])
                continue
            yield node
            todo.extend([child] if isinstance(child, ast.AST) else child
                        for _, child in ast.iter_fields(node) if isinstance(child, (ast.AST, list)))
            if isinstance(node, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                break


def _direct_torch_reads(node):
    """Skip helpers, annotations and expressions whose execution depends on data."""
    if isinstance(node, (ast.FunctionDef, ast.If, ast.For, ast.IfExp, ast.BoolOp, ast.Compare,
                         ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.AnnAssign)):
        return
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "torch":
        yield node.lineno
    for child in ast.iter_child_nodes(node):
        yield from _direct_torch_reads(child)


def check_rewrite_contract(raw: bytes, *, schedule=False) -> None:
    """Give early feedback on new submissions only. Preserve archived source checks."""
    tree = ast.parse(raw.decode("utf-8-sig"))
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rewrite"), None)
    if fn is None or not (fn.args.posonlyargs or fn.args.args):
        return
    # Ignore helper bodies. A helper's local import cannot bind torch in rewrite.
    check_torch = not any(isinstance(n, ast.Import) and any(a.name == "torch" for a in n.names)
                          for n in [*tree.body, *_body(fn)])

    # Only flag direct statements with known bindings. Leave conditional paths,
    # helper returns and ambiguous aliases to replay and the live worker.
    bound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    bound.update(n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef))
    gm = (fn.args.posonlyargs or fn.args.args)[0].arg
    issues = []
    for stmt in fn.body:
        if check_torch and (line := next(_direct_torch_reads(stmt), None)):
            issues.append(f"第 {line} 行使用 torch，源码须显式 import torch。")
            check_torch = False
        if isinstance(stmt, ast.Raise):
            break
        if isinstance(stmt, ast.Return):
            value = stmt.value
            if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)):
                value = value.operand
            if (isinstance(value, ast.Constant) and isinstance(value.value, (int, float, complex))
                    or isinstance(value, ast.Call) and ast.unparse(value.func) == "len"
                    and "len" not in bound and gm != "len"):
                issues.append(f"第 {stmt.lineno} 行 rewrite 仅可返回 None 或原图模块，勿返回修改数。")
            break
    if issues:
        raise ValueError("".join(issues))


def _writes_graph(nodes):
    # FX Node.append and Python list.append share a name. Bookkeeping in
    # an otherwise read-only traversal is not evidence of an authored edit.
    containers = (ast.List, ast.ListComp, ast.Dict, ast.DictComp, ast.Set, ast.SetComp)
    local = {t.id for n in nodes if isinstance(n, ast.Assign)
             and (isinstance(n.value, containers)
                  or (isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                      and n.value.func.id in {"list", "sorted", "set", "dict"}))
             for t in n.targets if isinstance(t, ast.Name)}
    for n in nodes:
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for target in targets:
                if n.value is None or (not isinstance(n, ast.AugAssign)
                                       and ast.unparse(n.value) == ast.unparse(target)):
                    continue
                if any(isinstance(t, ast.Attribute) and isinstance(t.ctx, ast.Store)
                       and t.attr in {"args", "kwargs", "target"} for t in ast.walk(target)):
                    return True
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute) or n.func.attr not in _FX_EDITS:
            continue
        obj = n.func.value
        if n.func.attr == "append" and (isinstance(obj, containers)
                                       or (isinstance(obj, ast.Name) and obj.id in local)):
            continue
        if n.func.attr in ("prepend", "append", "replace_all_uses_with") and n.args:
            other = n.args[0]
            if ast.unparse(obj) == ast.unparse(other):
                continue
            if (isinstance(other, ast.Attribute) and ast.unparse(obj) == ast.unparse(other.value)
                    and (n.func.attr, other.attr) in {("append", "next"), ("prepend", "prev")}):
                continue
        if n.func.attr == "replace_input_with" and len(n.args) == 2:
            if ast.unparse(n.args[0]) == ast.unparse(n.args[1]):
                continue
        return True
    return False


def review_authored(raw: bytes) -> None:
    """Require an authored change or a literal request to a trusted HP class.

    Graph rewrites require reachable FX edits. Runtime targets are bound by
    the worker. Replay or live preflight checks actual effect and idempotence.
    """
    if isinstance(raw, bytes) and raw.startswith(_MARKER.encode()):
        raise ValueError("自主候选只接受一层独立源码")
    review(raw)
    if hp_patch.source_only(raw):
        return
    tree = ast.parse(raw.decode("utf-8-sig"))
    if _runtime(tree) or hp_request(tree) is not None:
        return
    functions = {}
    for node in ast.walk(tree):
        # Autonomous layers must not call the built-in communication pass.
        if isinstance(node, ast.ImportFrom) and node.module not in _FROM:
            _fail(node, "自主候选不能导入现成优化实现")
        if isinstance(node, ast.FunctionDef):
            functions.setdefault(node.name, []).append(node)
    pending = [next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rewrite")]
    seen = set()
    reads_graph = writes_graph = False
    while pending:
        fn = pending.pop()
        if fn in seen:
            continue
        seen.add(fn)
        nodes = list(_body(fn))
        reads_graph |= any(isinstance(n, ast.Attribute) and n.attr == "graph" for n in nodes)
        writes_graph |= _writes_graph(nodes)
        for n in nodes:
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                pending.extend(functions.get(n.func.id, ()))
    if not reads_graph or not writes_graph:
        raise ValueError("自主候选须由 rewrite 或其调用的本地函数实际编写 FX 图修改逻辑")


def pack(chain: list[str]) -> bytes:
    if not chain or not all(isinstance(s, str) for s in chain):
        raise ValueError("Expected a nonempty Pass chain")
    for text in chain:
        if text.startswith(_MARKER):
            raise ValueError("Submit a single layer, not a packed chain")
        review(text.encode())
    if len(chain) == 1:
        return chain[0].encode()
    # Keep each layer's imports/helpers local. The workers audit and execute
    # the original bytes individually, including idempotence for every layer.
    lines = [_MARKER + repr(json.dumps(chain, ensure_ascii=True)), "def rewrite(gm):"]
    if any(hp_patch.parse(text.encode()) for text in chain):
        # Source edits must precede tracing. Never partially apply a mixed chain to an existing graph.
        lines.append('    raise RuntimeError("HyperParallel source edits require the RSI training worker")')
    else:
        for i, text in enumerate(chain):
            if runtime_targets(text.encode()):
                # Keep the exact source identity and the same binding checks as the rank workers.
                lines.extend(["    from graph_rsi.tools.graph.codepass import apply_source",
                              f"    apply_source(gm, {text.encode()!r})"])
                continue
            body = ast.unparse(ast.parse(text.removeprefix("\ufeff")))
            lines.extend([f"    def _stage_{i}(_graph_arg):", textwrap.indent(body, "        "),
                          "        rewrite(_graph_arg)", f"    _stage_{i}(gm)"])
    raw = ("\n".join(lines) + "\n").encode()
    if len(raw) > 256 * 1024:
        raise ValueError("Combined Pass exceeds 256 KiB")
    compile(raw, "<packed>", "exec", dont_inherit=True)
    return raw


def unpack(raw: bytes) -> list[bytes]:
    if not raw.startswith(_MARKER.encode()):
        review(raw)
        return [raw]
    if len(raw) > 256 * 1024:
        raise ValueError("Combined Pass exceeds 256 KiB")
    doc = ast.get_docstring(ast.parse(raw), clean=False)
    parts = json.loads(doc or "null")
    if not isinstance(parts, list) or pack(parts) != raw:
        raise ValueError("Pass chain mismatch")
    return [text.encode() for text in parts]
