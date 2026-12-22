"""Interpret a bounded, numeric subset of Python. Never execute submitted code."""
import ast
import json
import math
import operator
import sys


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.Gt: operator.gt, ast.LtE: operator.le, ast.GtE: operator.ge}
_FUNCTIONS = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "log1p": math.log1p}
_FIELDS = {"us", "count", "share", "fx_count", "duplicates", "chains", "rank_count",
           "max_rank_us", "min_rank_us", "kernel_count", "peak_us", "step_count"}
_EVENT = {"rank", "us", "start_us", "step", "stage_us", "exposed_us"}
_ACCURACY = {"delta", "tolerance", "structural", "order", "rank", "step", "backward",
             "changed", "fanout", "elements"}
_ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.If,
            ast.For, ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.BinOp, ast.Call,
            ast.Compare, ast.IfExp, ast.USub, ast.UnaryOp, *_BINARY, *_COMPARE)


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or abs(value) > 1e30:
        raise ValueError("expected a finite number within ±1e30")
    return value


class Program:
    def __init__(self, source, domain="profiler"):
        if domain not in ("profiler", "accuracy"):
            raise ValueError("unknown script domain")
        if len(source.encode("utf8")) > 4096:
            raise ValueError("script too long")
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
        if len(nodes) > 256 or any(type(n) not in _ALLOWED for n in nodes):
            raise ValueError("unsupported syntax or >256 AST nodes")
        func, = tree.body
        if (not isinstance(func, ast.FunctionDef) or func.name != "score"
                or ast.unparse(func.args) != "row, events" or func.decorator_list
                or func.returns or getattr(func, "type_params", ())):
            raise ValueError("define only def score(row, events)")
        self.body = func.body
        self.budget = 4_000_000
        for n in nodes:
            if isinstance(n, ast.For):
                if (not isinstance(n.iter, ast.Name) or n.iter.id != "events" or n.orelse
                        or not isinstance(n.target, ast.Name) or n.target.id != "event"
                        or any(isinstance(x, ast.For) for st in n.body for x in ast.walk(st))):
                    raise ValueError("use one level of for event in events")
            if isinstance(n, ast.Assign):
                target, = n.targets
                if not isinstance(target, ast.Name) or target.id in ("event", "row", "events"):
                    raise ValueError("only assign local numeric variables")
            if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name)
                                             or n.func.id not in _FUNCTIONS or n.keywords):
                raise ValueError("only min/max/abs/sqrt/log1p")
            if isinstance(n, ast.Subscript):
                data = ({"row": _ACCURACY} if domain == "accuracy" else {"row": _FIELDS, "event": _EVENT})
                if (not isinstance(n.value, ast.Name) or not isinstance(n.slice, ast.Constant)
                        or n.slice.value not in data.get(n.value.id, ())):
                    raise ValueError("unknown column, inspect schema")
            if isinstance(n, ast.Compare) and len(n.ops) != 1:
                raise ValueError("use a single comparison")

    def tick(self):
        self.budget -= 1
        if self.budget < 0:
            raise ValueError("operation budget exhausted")

    def expr(self, n):
        self.tick()
        if isinstance(n, ast.Constant):
            return number(n.value)
        if isinstance(n, ast.Name):
            return self.env[n.id]
        if isinstance(n, ast.Subscript):
            return number(self.env[n.value.id][n.slice.value])
        if isinstance(n, ast.BinOp):
            return number(_BINARY[type(n.op)](self.expr(n.left), self.expr(n.right)))
        if isinstance(n, ast.UnaryOp):
            return number(-self.expr(n.operand))
        if isinstance(n, ast.Compare):
            return int(_COMPARE[type(n.ops[0])](self.expr(n.left), self.expr(n.comparators[0])))
        if isinstance(n, ast.IfExp):
            return self.expr(n.body if self.expr(n.test) else n.orelse)
        if isinstance(n, ast.Call):
            return number(_FUNCTIONS[n.func.id](*(self.expr(a) for a in n.args)))
        raise ValueError("unsupported expression")

    def block(self, statements):
        for st in statements:
            self.tick()
            if isinstance(st, ast.Assign):
                self.env[st.targets[0].id] = number(self.expr(st.value))
            elif isinstance(st, ast.Return):
                return number(self.expr(st.value))
            elif isinstance(st, ast.If):
                result = self.block(st.body if self.expr(st.test) else st.orelse)
                if result is not None:
                    return result
            elif isinstance(st, ast.For):
                for event in self.events:
                    self.env["event"] = event
                    result = self.block(st.body)
                    if result is not None:
                        return result
                self.env.pop("event", None)
            else:
                raise ValueError("unsupported statement")
        return None

    def score(self, row, events):
        self.env = {"row": row}
        self.events = events
        result = number(self.block(self.body))
        if result < 0:
            raise ValueError("scores must be non-negative")
        return result


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin.buffer)
        program = Program(request["source"], request.get("domain", "profiler"))
        scores = [program.score(*entry) for entry in request["samples"]]
        print(json.dumps(dict(scores=scores), allow_nan=False))
    except (ValueError, KeyError, TypeError, SyntaxError, ArithmeticError, RecursionError) as exc:
        print(json.dumps(dict(error=f"{type(exc).__name__} {str(exc)[:140]}")))
