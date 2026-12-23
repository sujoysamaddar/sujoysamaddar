"""Behavioural (equation-defined) sources, written from the SPICE B-source specification.

    B1 out 0 V=2*V(in)+0.1*V(in)**3            ; voltage source, any function of node voltages / branch currents / time
    B2 a b I=limit(V(c,d)/1k, -5m, 5m)         ; current source from a to b
    E3 y 0 value={V(x)*V(z)}                   ; LTspice-style form on E / G lines

Expressions use  V(node)  V(a,b)  I(element)  time  pi  and the functions abs sqrt exp ln log log10 sin cos tan asin acos
atan atan2 sinh cosh tanh min max pow pwr sgn floor ceil int limit(x,lo,hi) u(x) uramp(x) if(c,a,b); the operators + - * / ^ **,
comparisons, && || ! and SPICE number suffixes (1k, 4.7u, 2meg).  They are parsed into a restricted syntax tree, so no Python
beyond arithmetic can run.  ``.param`` names and ``.func name(args) = expression`` definitions are available.  The element is
linearised by Newton iteration with numerically differentiated partial derivatives.

Nothing here comes from, or depends on, any vendor's code or model files.
"""
import ast
import math
import re

from ..core.elements import Element, _v
from ..core.units import parse_value

_SUFFIX_RE = re.compile(r"(?<![\w.])(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)(meg|mil|[tgkmunpfa])(?![A-Za-z0-9_])", re.I)


def _limit(x, lo, hi):
    return min(max(x, lo), hi)


def _safe_div(a, b):
    return a / b if b != 0 else math.copysign(1e30, a or 1.0)


FUNCS = {
    "abs": abs, "sqrt": lambda x: math.sqrt(max(x, 0.0)), "exp": lambda x: math.exp(min(x, 700.0)),
    "ln": lambda x: math.log(max(x, 1e-300)), "log": lambda x: math.log(max(x, 1e-300)),
    "log10": lambda x: math.log10(max(x, 1e-300)), "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2, "sinh": math.sinh, "cosh": math.cosh,
    "tanh": math.tanh, "min": min, "max": max, "pow": lambda a, b: abs(a) ** b if a < 0 and b != int(b) else a ** b,
    "pwr": lambda a, b: math.copysign(abs(a) ** b, a), "sgn": lambda x: (x > 0) - (x < 0), "floor": math.floor,
    "ceil": math.ceil, "int": lambda x: float(int(x)), "limit": _limit, "u": lambda x: 1.0 if x > 0 else 0.0,
    "uramp": lambda x: max(x, 0.0), "if_": lambda c, a, b: a if c else b, "hypot": math.hypot,
}
_ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant, ast.Compare, ast.BoolOp,
                  ast.IfExp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
                  ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _translate(expr, names):
    s = expr.strip().strip("{}'\"")
    s = _SUFFIX_RE.sub(lambda m: repr(parse_value(m.group(0))), s)
    s = re.sub(r"\b([VvIi])\(\s*([^()\s,]+)\s*(?:,\s*([^()\s]+)\s*)?\)",
               lambda m: f"{m.group(1).upper()}_({m.group(2)!r}" + (f", {m.group(3)!r}" if m.group(3) else "") + ")", s)
    s = re.sub(r"\bif\s*\(", "if_(", s)
    s = s.replace("^", "**").replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    s = re.sub(r"(?<![<>=!])=(?!=)", "==", s)
    return s


class Expression:
    """A compiled behavioural expression."""

    def __init__(self, text, params=None, funcs=None):
        self.text = text
        self.params = dict(params or {})
        self.user_funcs = dict(funcs or {})
        src = _translate(text, self.params)
        try:
            tree = ast.parse(src, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"cannot parse expression {text!r}: {exc.msg}") from exc
        self.nodes, self.currents = [], []
        allowed_names = set(FUNCS) | set(self.params) | set(self.user_funcs) | {"time", "pi", "temp", "V_", "I_", "e"}
        for n in ast.walk(tree):
            if not isinstance(n, _ALLOWED_NODES):
                raise ValueError(f"expression {text!r}: construct '{type(n).__name__}' is not allowed")
            if isinstance(n, ast.Name) and n.id not in allowed_names:
                raise ValueError(f"expression {text!r}: unknown name {n.id!r}")
            if isinstance(n, ast.Call):
                if not isinstance(n.func, ast.Name):
                    raise ValueError(f"expression {text!r}: only plain function calls are allowed")
                if n.func.id == "V_":
                    for a in n.args:
                        if a.value not in self.nodes:
                            self.nodes.append(a.value)
                elif n.func.id == "I_":
                    if n.args[0].value not in self.currents:
                        self.currents.append(n.args[0].value)
        self.code = compile(tree, "<expr>", "eval")

    def evaluate(self, vget, iget, t):
        env = {"__builtins__": {}, "time": t, "pi": math.pi, "e": math.e, "temp": 27.0,
               "V_": lambda a, b=None: vget(a) - (vget(b) if b else 0.0), "I_": iget}
        env.update(FUNCS)
        env.update(self.params)
        env.update(self.user_funcs)
        return float(eval(self.code, env))          # noqa: S307  (restricted syntax tree, no builtins)


def make_function(spec, params, funcs):
    """``.func name(a,b) = expr`` -> python callable."""
    m = re.match(r"\s*(\w+)\s*\(([^)]*)\)\s*=?\s*(.*)$", spec)
    if not m:
        raise ValueError(f".func needs 'name(args) expression', got {spec!r}")
    name, args, body = m.group(1), [a.strip() for a in m.group(2).split(",") if a.strip()], m.group(3)
    src = _translate(body, params)
    tree = ast.parse(src, mode="eval")
    for n in ast.walk(tree):
        if not isinstance(n, _ALLOWED_NODES):
            raise ValueError(f".func {name}: construct '{type(n).__name__}' is not allowed")
    code = compile(tree, f"<func {name}>", "eval")

    def fn(*vals):
        env = {"__builtins__": {}, "pi": math.pi, "e": math.e}
        env.update(FUNCS)
        env.update(params)
        env.update(funcs)
        env.update(dict(zip(args, vals)))
        return float(eval(code, env))               # noqa: S307
    return name, fn


class BehavioralSource(Element):
    """B-source: ``kind`` 'I' (current a -> b = f) or 'V' (V(a) - V(b) = f)."""
    is_nonlinear = True

    def __init__(self, name, a, b, expr, kind="V", params=None, funcs=None):
        super().__init__(name, a, b)
        if kind not in ("V", "I"):
            raise ValueError("behavioural source kind must be 'V' or 'I'")
        self.kind = kind
        self.expr = expr if isinstance(expr, Expression) else Expression(expr, params, funcs)
        self.n_branch = 1 if kind == "V" else 0
        self._f = 0.0
        self._cols = []

    def resolve(self, lookup):
        nodes = getattr(self, "_sim_nodes", {})
        self._cols = []                                       # (kind, key, matrix index)
        for n in self.expr.nodes:
            if n in ("0", "gnd", "GND", "ground"):
                continue
            if n not in nodes:
                raise ValueError(f"{self.name}: expression refers to unknown node {n!r}")
            self._cols.append(("v", n, nodes[n]))
        for en in self.expr.currents:
            el = lookup(en)
            if not el.br:
                raise ValueError(f"{self.name}: I({en}) refers to an element without a branch current")
            self._cols.append(("i", en, el.br[0]))

    def _eval(self, x, t, bump=None):
        vals = {key: (x[k] if k >= 0 else 0.0) for kind, key, k in self._cols}
        if bump:
            vals[bump[0]] += bump[1]
        return self.expr.evaluate(lambda n: vals.get(n, 0.0), lambda n: vals.get(n, 0.0), t)

    def stamp_A(self, A, ctx):
        if self.kind == "V":
            a, b = self.idx
            k = self.br[0]
            if a >= 0:
                A[a, k] += 1
                A[k, a] += 1
            if b >= 0:
                A[b, k] -= 1
                A[k, b] -= 1

    def stamp_nl(self, A, rhs, x, ctx):
        t = ctx.t
        f0 = self._eval(x, t)
        self._f = f0
        a, b = self.idx
        grads = []
        for kind, key, k in self._cols:
            base = x[k] if k >= 0 else 0.0
            h = 1e-6 * max(1.0, abs(base))
            g = (self._eval(x, t, (key, h)) - self._eval(x, t, (key, -h))) / (2 * h)
            grads.append((k, g, base))
        const = f0 - sum(g * base for _, g, base in grads)
        if self.kind == "I":                                   # current a -> b through the source
            for k, g, _ in grads:
                if k >= 0:
                    if a >= 0:
                        A[a, k] += g
                    if b >= 0:
                        A[b, k] -= g
            if a >= 0:
                rhs[a] -= const
            if b >= 0:
                rhs[b] += const
        else:                                                  # V(a) - V(b) - f(x) = 0
            kk = self.br[0]
            for k, g, _ in grads:
                if k >= 0:
                    A[kk, k] -= g
            rhs[kk] += const

    def update(self, x, ctx):
        self._f = self._eval(x, ctx.t)
        self._x = x.copy() if hasattr(x, "copy") else x

    def current(self, x):
        return float(x[self.br[0]]) if self.kind == "V" else self._f

    def voltage(self, x):
        return _v(x, self.idx[0]) - _v(x, self.idx[1])
