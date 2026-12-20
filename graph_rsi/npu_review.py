"""Conservative preflight for trusted FX source. This is not a Python sandbox."""
import ast
import builtins
from io import BytesIO
from tokenize import detect_encoding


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
_OTHER = {"operator": {"getitem", "add", "sub", "mul", "truediv", "floordiv", "neg"},
          "math": {"prod", "ceil", "floor", "sqrt", "isfinite", "isclose", "log2", "inf", "pi"}}
_PRIVATE_ATEN = {"_to_copy", "_softmax", "_log_softmax", "_softmax_backward_data",
                 "_log_softmax_backward_data", "_unsafe_view", "_reshape_alias"}
_RESERVED = (set(vars(builtins)) - _BUILTINS) | _IMPORTS | set(_FROM.values())


def _fail(node, message):
    raise ValueError(f"第 {getattr(node, 'lineno', 1)} 行，{message}")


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
    elif root == "torch":
        ok = ((len(parts) == 1 and parts[0] in _TORCH | {"ops", "fx", "_ops"})
              or parts in (["fx", "Node"], ["fx", "GraphModule"], ["fx", "map_arg"],
                           ["_ops", "OpOverload"], ["_ops", "OpOverloadPacket"]))
    else:
        ok = node.attr in _MEMBERS
    if not ok:
        _fail(node, f"不支持的属性 {node.attr}，请仅使用 FX、ATen 和张量元数据接口")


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


def review(raw: bytes) -> None:
    """Reject unsupported source without importing torch or running the proposed code."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 256 * 1024:
        raise ValueError("Pass 需要 256 KiB 以内的 UTF-8 源码字节")
    from .npu_chain import _MARKER, unpack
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

    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "rewrite"]
    if len(functions) != 1:
        raise ValueError("需要一个接收单个图模块的 rewrite(gm) 函数")
    args = functions[0].args
    if len(args.posonlyargs + args.args) != 1 or args.vararg or args.kwarg or args.kwonlyargs:
        raise ValueError("需要一个接收单个图模块的 rewrite(gm) 函数")
    for n in tree.body:
        if not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) and not (
                isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)):
            _fail(n, "顶层只能有文档字符串、受限导入和函数定义")

    nodes = list(ast.walk(tree))
    names = _BUILTINS | _IMPORTS | set(_FROM.values())
    # ATen names are open-ended, but only the actual ATen namespace can use
    # them. Do not allow an alias to be rebound to torch or another module.
    bindings = dict(_aten_names(nodes))
    aliases = set(bindings)
    for n in nodes:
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
                    or (name == "rewrite" and n is not functions[0])):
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
