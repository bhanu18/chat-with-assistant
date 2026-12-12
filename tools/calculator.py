"""Interpret a small calculation language; never execute submitted Python.

Only primitive values, arithmetic, collections, assignments, comprehensions,
and explicitly named calculation functions are supported. Attribute traversal,
dynamic calls, arbitrary imports, and Python bytecode execution are absent.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import statistics
import sys

LIMIT = 10_000
FUNCTIONS = {
    name: fn for name, fn in {
        "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
        "float": float, "int": int, "len": len, "list": list, "max": max,
        "min": min, "round": round, "set": set, "sorted": sorted,
        "str": str, "sum": sum, "tuple": tuple,
    }.items()
}
MODULES = {
    "math": {name: getattr(math, name) for name in (
        "sqrt", "ceil", "floor", "trunc", "sin", "cos", "tan", "asin",
        "acos", "atan", "atan2", "hypot", "log", "log2", "log10", "exp",
        "degrees", "radians", "isfinite", "isinf", "isnan", "fabs", "fsum",
    )},
    "statistics": {name: getattr(statistics, name) for name in (
        "mean", "fmean", "median", "median_low", "median_high", "mode",
        "multimode", "pstdev", "pvariance", "stdev", "variance",
    )},
    "json": {"loads": json.loads, "dumps": json.dumps},
}
CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
       ast.Mod: operator.mod, ast.Pow: operator.pow}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
           ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
           ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


def bounded(value):
    if type(value) not in (type(None), bool, int, float, str, list, tuple, dict, set):
        raise ValueError("Only primitive calculation values are allowed.")
    if isinstance(value, int) and value.bit_length() > 4096:
        raise ValueError("Integer is too large.")
    if isinstance(value, (str, list, tuple, dict, set)):
        if len(value) > LIMIT:
            raise ValueError("Collection or text is too large.")
        if not isinstance(value, str):
            for item in value:
                bounded(item)
            if isinstance(value, dict):
                for item in value.values():
                    bounded(item)
    return value


class Calculator:
    def __init__(self):
        self.values = {}
        self.imports = {}
        self.output = []
        self.steps = 0

    def name(self, name):
        if name.startswith("_") or name in FUNCTIONS or name in {"print", "range"}:
            raise ValueError("Reserved name.")
        return name

    def expression(self, node):
        self.steps += 1
        if self.steps > 100_000:
            raise ValueError("Calculation exceeded the step limit.")
        return bounded(self._expression(node))

    def _expression(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.values[self.name(node.id)]
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            values = [self.expression(item) for item in node.elts]
            return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](values)
        if isinstance(node, ast.Dict):
            return {self.expression(k): self.expression(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = self.expression(node.left), self.expression(node.right)
            if isinstance(node.op, ast.Mod) and isinstance(left, str):
                raise ValueError("String formatting is unsupported.")
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent is too large.")
            if isinstance(node.op, ast.Mult):
                for sequence, count in ((left, right), (right, left)):
                    if isinstance(sequence, (str, list, tuple)) and isinstance(count, int):
                        if len(sequence) * count > LIMIT:
                            raise ValueError("Repeated value is too large.")
            return OPS[type(node.op)](left, right)
        if isinstance(node, ast.BinOp):
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        if isinstance(node, ast.UnaryOp):
            fn = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}.get(type(node.op))
            if fn:
                return fn(self.expression(node.operand))
        if isinstance(node, ast.Compare):
            left = self.expression(node.left)
            for op, item in zip(node.ops, node.comparators):
                right = self.expression(item)
                if not COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self.expression(node.body if self.expression(node.test) else node.orelse)
        if isinstance(node, ast.Subscript):
            value = self.expression(node.value)
            if isinstance(node.slice, ast.Slice):
                index = slice(*(self.expression(x) if x is not None else None
                                for x in (node.slice.lower, node.slice.upper, node.slice.step)))
            else:
                index = self.expression(node.slice)
            return value[index]
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            if len(node.generators) != 1:
                raise ValueError("Use one comprehension loop at a time.")
            gen = node.generators[0]
            if gen.is_async or not isinstance(gen.target, ast.Name):
                raise ValueError("Unsupported comprehension target.")
            name = self.name(gen.target.id)
            values = self.expression(gen.iter)
            saved = self.values.copy()
            result = []
            try:
                for value in values:
                    self.values[name] = value
                    if all(self.expression(test) for test in gen.ifs):
                        result.append(self.expression(node.elt))
                return result
            finally:
                self.values = saved
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if self.imports.get(node.value.id) == "math" and node.attr in CONSTANTS:
                return CONSTANTS[node.attr]
        if isinstance(node, ast.Call):
            fn = None
            if isinstance(node.func, ast.Name):
                name = node.func.id
                fn = FUNCTIONS.get(name)
                if name == "range":
                    fn = self.range
                elif name == "print":
                    fn = self.print
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                module = self.imports.get(node.func.value.id)
                fn = MODULES.get(module, {}).get(node.func.attr)
            if fn is None or any(k.arg is None or k.arg.startswith("_") for k in node.keywords):
                raise ValueError("Only named calculation functions may be called.")
            args = [self.expression(a) for a in node.args]
            kwargs = {k.arg: self.expression(k.value) for k in node.keywords}
            if fn is json.dumps and kwargs.get("indent") is not None:
                indent = kwargs["indent"]
                if not isinstance(indent, (int, str)) or (
                    len(indent) if isinstance(indent, str) else indent
                ) not in range(17):
                    raise ValueError("JSON indentation must be at most 16 characters.")
            return fn(*args, **kwargs)
        raise ValueError(f"Unsupported calculation syntax: {type(node).__name__}")

    @staticmethod
    def range(*args):
        values = range(*args)
        if len(values) > LIMIT:
            raise ValueError("Range is too large.")
        return list(values)

    def print(self, *args, sep=" ", end="\n"):
        text = sep.join(str(arg) for arg in args) + end
        if sum(map(len, self.output)) + len(text) > 8000:
            raise ValueError("Output is too large.")
        self.output.append(text)

    def run(self, source):
        tree = ast.parse(source, mode="exec")
        result = None
        for statement in tree.body:
            if isinstance(statement, ast.Import):
                for alias in statement.names:
                    if alias.name not in MODULES:
                        raise ValueError("Only math, statistics, and json imports are supported.")
                    self.imports[self.name(alias.asname or alias.name)] = alias.name
            elif isinstance(statement, ast.Assign) and all(isinstance(t, ast.Name) for t in statement.targets):
                value = self.expression(statement.value)
                for target in statement.targets:
                    self.values[self.name(target.id)] = value
            elif isinstance(statement, ast.Expr):
                result = self.expression(statement.value)
            else:
                raise ValueError(f"Unsupported calculation statement: {type(statement).__name__}")
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr) and result is not None:
            self.print(repr(result), end="")
        return "".join(self.output)


def classify(exc):
    message = str(exc)
    if isinstance(exc, ValueError):
        for prefix, category, hint in (
            ("Unsupported operator:", "unsupported_operator", "Use only + - * / // % **. Bitwise operators are unavailable."),
            ("Unsupported calculation statement: ImportFrom", "unsupported_import", "Use import math, statistics or json and qualify the function."),
            ("Only math,", "unsupported_import", "Only import math, statistics or json."),
            ("Only named", "unsupported_call", "Use allowed named functions such as sum(values), without methods."),
            ("Reserved name", "reserved_name", "Choose a variable such as total_value without a leading underscore."),
            ("Use one comprehension", "multiple_loops", "Split into separate single-loop comprehensions."),
            ("Unsupported comprehension", "invalid_target", "Use one loop variable and index each item."),
            ("Unsupported calculation", "unsupported_syntax", "Use assignments, arithmetic and single-loop comprehensions."),
        ):
            if message.startswith(prefix):
                return category, hint
    if isinstance(exc, SyntaxError):
        return "syntax", "Check syntax and indentation."
    if isinstance(exc, (TypeError, LookupError)):
        return "invalid_operand", "Check variable names, value types and indices."
    if isinstance(exc, ArithmeticError):
        return "arithmetic", "Check the inputs and numeric range."
    return "calculation_error", "Simplify the expression and reduce the input size."


if __name__ == "__main__":
    try:
        result = {"ok": True, "stdout": Calculator().run(sys.stdin.read(8001)), "stderr": ""}
    except Exception as exc:
        category, hint = classify(exc)
        result = {"ok": False, "category": category, "hint": hint, "error": f"{type(exc).__name__}: {exc}"[:2000], "stdout": ""}
    sys.stdout.write(json.dumps(result))
