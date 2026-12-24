"""Gate-level logic simulation with a structural Verilog subset.

    nl = parse_verilog(text, top="adder4")                # or build with Netlist.add_gate / add_dff
    sim = LogicSim(nl, delays="unit")                     # "zero", "unit", or per-gate delays annotated by openpe.vlsi.sta
    sim.set("a[0]", 1, t=0); sim.clock("clk", period=1000, until=20000)
    sim.run(until=20000)
    sim.value("sum[3]"), sim.trace["sum[3]"], sim.toggles["sum[3]"]; sim.write_vcd("out.vcd")

Values are 0, 1 and ``X`` (2).  The event queue orders (time, sequence), gates re-evaluate when an input changes and schedule their output after their delay (inertial: a pending
change is cancelled when a newer evaluation arrives), and flip-flops sample ``d`` on the rising clock edge with the values from *before* the other changes at that instant, so
there are no simulation races between data and clock.

Verilog subset: ``module`` with ANSI-less port lists, ``input`` / ``output`` / ``wire`` with optional ``[msb:lsb]``, primitives ``and or nand nor xor xnor not buf`` (with or without an instance
name, several inputs), continuous ``assign`` with ``~ & | ^ ~& ~| ~^`` and parentheses, bit selects, constants ``1'b0 / 1'b1 / 1'bx``, ``always @(posedge clk)`` blocks of non-blocking
assignments (``q <= expr;``, optionally inside ``begin ... end``), and hierarchical instantiation by named or positional ports (flattened).  Not supported: behavioural ``if`` / ``case`` /
arithmetic operators, ``generate``, parameters, tri-state, delays in the source, multiple clock domains' skew (separate clocks work), and ``initial`` blocks.
"""
import heapq
import re
from collections import defaultdict
from dataclasses import dataclass

X = 2
_PRIM = {"and", "or", "nand", "nor", "xor", "xnor", "not", "buf"}


@dataclass
class Gate:
    kind: str                  # and, or, nand, nor, xor, xnor, not, buf
    inputs: list
    output: str
    name: str = ""
    size: float = 1.0
    delay: float | None = None        # ps; None = use the simulator's default


@dataclass
class Dff:
    d: str
    q: str
    clk: str
    name: str = ""
    size: float = 1.0
    clk_to_q: float | None = None


class Netlist:
    def __init__(self, name="top"):
        self.name = name
        self.inputs, self.outputs, self.nets = [], [], set()
        self.gates, self.dffs = [], []
        self._tmp = 0

    def add_net(self, n):
        self.nets.add(n)
        return n

    def tmp(self):
        self._tmp += 1
        return self.add_net(f"_n{self._tmp}")

    def add_gate(self, kind, inputs, output, name="", size=1.0, delay=None):
        if kind not in _PRIM:
            raise ValueError(f"unknown gate type {kind!r}")
        if kind in ("not", "buf") and len(inputs) != 1:
            raise ValueError(f"{kind} has exactly one input")
        if kind not in ("not", "buf") and len(inputs) < 2:
            raise ValueError(f"{kind} needs at least two inputs")
        for n in list(inputs) + [output]:
            self.add_net(n)
        if any(g.output == output for g in self.gates) or any(d.q == output for d in self.dffs):
            raise ValueError(f"net {output} has more than one driver")
        self.gates.append(Gate(kind, list(inputs), output, name or f"g{len(self.gates)}", size, delay))
        return output

    def add_dff(self, d, q, clk, name="", size=1.0):
        for n in (d, q, clk):
            self.add_net(n)
        if any(g.output == q for g in self.gates) or any(x.q == q for x in self.dffs):
            raise ValueError(f"net {q} has more than one driver")
        self.dffs.append(Dff(d, q, clk, name or f"ff{len(self.dffs)}", size))
        return q

    def fanout(self):
        fo = defaultdict(list)
        for g in self.gates:
            for n in g.inputs:
                fo[n].append(g)
        for d in self.dffs:
            fo[d.d].append(d)
            fo[d.clk].append(d)
        return fo

    @property
    def gate_count(self):
        return len(self.gates) + len(self.dffs)


def _eval(kind, vals):
    if kind in ("not", "buf"):
        v = vals[0]
        return X if v == X else (1 - v if kind == "not" else v)
    if kind in ("and", "nand"):
        r = 0 if 0 in vals else (X if X in vals else 1)
    elif kind in ("or", "nor"):
        r = 1 if 1 in vals else (X if X in vals else 0)
    else:
        if X in vals:
            r = X
        else:
            r = sum(vals) & 1
        if kind == "xnor" and r != X:
            r = 1 - r
        return r
    if kind in ("nand", "nor") and r != X:
        r = 1 - r
    return r


class LogicSim:
    def __init__(self, netlist, delays="unit", unit_ps=100.0, record=None):
        if delays not in ("zero", "unit"):
            raise ValueError("delays must be 'zero' or 'unit' (per-gate delays come from Gate.delay)")
        self.nl, self.unit = netlist, (0.0 if delays == "zero" else float(unit_ps))
        self.val = {n: X for n in netlist.nets}
        for n, v in getattr(netlist, "consts", {}).items():
            self.val[n] = v
        self.fanout = netlist.fanout()
        self.queue, self.seq, self.t = [], 0, 0.0
        self.pending = {}
        self.trace = defaultdict(list)
        self.toggles = defaultdict(int)
        self.record = set(record) if record else None
        self.events = 0
        self._driver = {g.output: g for g in netlist.gates}
        self._started = False

    def _schedule(self, t, net, v):
        self.seq += 1
        heapq.heappush(self.queue, (t, self.seq, net, v))
        self.pending[net] = (self.seq, v)

    def set(self, net, v, t=0.0):
        if net not in self.val:
            raise KeyError(f"unknown net {net!r}")
        self.seq += 1
        heapq.heappush(self.queue, (float(t), self.seq, net, v))

    def clock(self, net, period, duty=0.5, until=None, start=0.0, first=0):
        until = until if until is not None else 100 * period
        t, level = start, first
        while t < until:
            self.set(net, level, t)
            t += period * (duty if level else 1 - duty)
            level = 1 - level
        return self

    def set_bus(self, name, value, width, t=0.0):
        for k in range(width):
            self.set(f"{name}[{k}]", (value >> k) & 1, t)

    def value(self, net):
        return self.val[net]

    def bus(self, name, width):
        bits = [self.val[f"{name}[{k}]"] for k in range(width)]
        return None if X in bits else sum(b << k for k, b in enumerate(bits))

    def run(self, until):
        if not self._started:
            self._started = True
            for g in self.nl.gates:                               # evaluate every gate once so constants and tied inputs propagate
                self._eval_gate(g, 0.0)
        while self.queue and self.queue[0][0] <= until:
            t = self.queue[0][0]
            batch = []
            while self.queue and self.queue[0][0] == t:
                batch.append(heapq.heappop(self.queue))
            snapshot = {}
            changed = []
            for _, sq, net, v in batch:
                if net in self._driver or net in self._dff_q():
                    pend = self.pending.get(net)
                    if pend and pend[0] != sq:
                        continue                                   # cancelled by a newer evaluation (inertial delay)
                    self.pending.pop(net, None)
                if self.val[net] != v:
                    changed.append((net, self.val[net], v))
            for net, old, new in changed:
                snapshot[net] = old
            before = dict(snapshot)
            for net, old, new in changed:
                self.val[net] = new
                self.events += 1
                self.toggles[net] += 1
                if self.record is None or net in self.record:
                    self.trace[net].append((t, new))
            self.t = t
            for net, old, new in changed:
                for load in self.fanout.get(net, ()):
                    if isinstance(load, Dff):
                        if net == load.clk and old == 0 and new == 1:
                            d = before.get(load.d, self.val[load.d]) if load.d in before else self.val[load.d]
                            self._set_q(load, d, t)
                    else:
                        self._eval_gate(load, t)
        self.t = until
        return self

    def _dff_q(self):
        if not hasattr(self, "_qs"):
            self._qs = {d.q for d in self.nl.dffs}
        return self._qs

    def _set_q(self, ff, v, t):
        dly = ff.clk_to_q if ff.clk_to_q is not None else self.unit
        self._schedule(t + dly, ff.q, v)

    def _eval_gate(self, g, t):
        v = _eval(g.kind, [self.val[n] for n in g.inputs])
        dly = g.delay if g.delay is not None else self.unit
        cur = self.pending.get(g.output)
        if (cur is None and v == self.val[g.output]) or (cur is not None and cur[1] == v):
            return
        self._schedule(t + dly, g.output, v)

    def write_vcd(self, path, nets=None, timescale="1ps"):
        nets = list(nets or sorted(self.trace))
        ids = {n: chr(33 + i) if i < 90 else f"n{i}" for i, n in enumerate(nets)}
        with open(path, "w") as f:
            f.write(f"$timescale {timescale} $end\n$scope module {self.nl.name} $end\n")
            for n in nets:
                f.write(f"$var wire 1 {ids[n]} {n.replace('[', '_').replace(']', '')} $end\n")
            f.write("$upscope $end\n$enddefinitions $end\n")
            ev = sorted((t, ids[n], v) for n in nets for t, v in self.trace[n])
            last = None
            for t, i, v in ev:
                if t != last:
                    f.write(f"#{int(t)}\n")
                    last = t
                f.write(f"{'x' if v == X else v}{i}\n")
        return path


# ------------------------------------------------------------------------------------------------ Verilog subset
_TOK = re.compile(r"\s*(1'b[01xX]|[A-Za-z_][\w$]*(?:\[\d+\])?|\d+|~&|~\||~\^|\^~|[~&|^()=,;:.@#\[\]<>{}]|<=)")


def _strip(text):
    text = re.sub(r"//.*", "", text)
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


def _tokens(s):
    pos, out = 0, []
    s = s.strip()
    while pos < len(s):
        m = _TOK.match(s, pos)
        if not m:
            raise ValueError(f"cannot parse Verilog near: {s[pos:pos + 30]!r}")
        out.append(m.group(1))
        pos = m.end()
        while pos < len(s) and s[pos].isspace():
            pos += 1
    return out


class _Expr:
    """Recursive-descent parser for  ~ & | ^ ~& ~| ~^  with C-like precedence (~ > & > ^ > |)."""

    def __init__(self, toks, nl, resolve):
        self.t, self.i, self.nl, self.resolve = toks, 0, nl, resolve

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def eat(self):
        self.i += 1
        return self.t[self.i - 1]

    def parse(self):
        v = self.or_()
        if self.peek() is not None:
            raise ValueError(f"unexpected token {self.peek()!r} in expression")
        return v

    def _bin(self, ops, sub, kinds):
        a = sub()
        while self.peek() in ops:
            op = self.eat()
            b = sub()
            y = self.nl.tmp()
            self.nl.add_gate(kinds[op], [a, b], y)
            a = y
        return a

    def or_(self):
        return self._bin({"|", "~|"}, self.xor_, {"|": "or", "~|": "nor"})

    def xor_(self):
        return self._bin({"^", "~^", "^~"}, self.and_, {"^": "xor", "~^": "xnor", "^~": "xnor"})

    def and_(self):
        return self._bin({"&", "~&"}, self.unary, {"&": "and", "~&": "nand"})

    def unary(self):
        if self.peek() == "~":
            self.eat()
            a = self.unary()
            y = self.nl.tmp()
            self.nl.add_gate("not", [a], y)
            return y
        if self.peek() == "(":
            self.eat()
            v = self.or_()
            if self.eat() != ")":
                raise ValueError("missing ')'")
            return v
        tok = self.eat()
        if tok.startswith("1'b"):
            n = self.nl.tmp()
            bit = tok[3].lower()
            self.nl.add_gate("buf", [f"_const{bit}"], n)
            return n
        return self.resolve(tok)


def parse_verilog(text, top=None):
    """Parse the structural subset into a flat :class:`Netlist` of the module ``top`` (default: the last module in the file)."""
    text = _strip(text)
    mods = {}
    for m in re.finditer(r"\bmodule\s+(\w+)\s*\((.*?)\)\s*;(.*?)\bendmodule", text, flags=re.S):
        mods[m.group(1)] = (m.group(2), m.group(3))
    if not mods:
        raise ValueError("no module found")
    top = top or list(mods)[-1]
    if top not in mods:
        raise ValueError(f"module {top!r} not found; available: {', '.join(mods)}")
    nl = Netlist(top)
    ports, body = mods[top]
    consts = {"_const0": 0, "_const1": 1, "_constx": X}
    for n in consts:
        nl.add_net(n)
    _elaborate(nl, mods, top, "", {}, consts)
    nl.consts = consts
    return nl


def _bus_names(name, rng):
    if rng is None:
        return [name]
    msb, lsb = rng
    step = -1 if msb >= lsb else 1
    return [f"{name}[{i}]" for i in range(msb, lsb + step, step)]


def _elaborate(nl, mods, modname, prefix, portmap, consts):
    ports_txt, body = mods[modname]
    scope = {}                                              # local name -> flat net
    def net(local):
        return scope.get(local, prefix + local)
    decl = re.compile(r"\b(input|output|wire)\s*(?:\[(\d+)\s*:\s*(\d+)\])?\s*([\w\s,]+?)\s*;")
    for m in decl.finditer(body):
        kind, msb, lsb, names = m.group(1), m.group(2), m.group(3), m.group(4)
        rng = (int(msb), int(lsb)) if msb is not None else None
        for nm in (x.strip() for x in names.split(",") if x.strip()):
            for bit in _bus_names(nm, rng):
                flat = portmap.get(bit, prefix + bit) if kind != "wire" else prefix + bit
                scope[bit] = flat
                nl.add_net(flat)
                if prefix == "" and kind == "input":
                    nl.inputs.append(flat)
                if prefix == "" and kind == "output":
                    nl.outputs.append(flat)
    body_nodecl = decl.sub("", body)

    def resolve(tok):
        if tok.startswith("1'b"):
            return "_const" + tok[3].lower()
        if tok in consts:
            return tok
        if tok in scope:
            return scope[tok]
        flat = prefix + tok
        if flat not in nl.nets:
            raise ValueError(f"undeclared net {tok!r} in module {modname}")
        return flat

    flat = re.sub(r"\balways\s*@\s*\(\s*posedge\s+(\w+)\s*\)\s*begin(.*?)\bend\b",
                  lambda m: "\n".join(f"__ff {m.group(1)} {x.strip()};" for x in m.group(2).split(";") if x.strip()), body_nodecl, flags=re.S)
    flat = re.sub(r"\balways\s*@\s*\(\s*posedge\s+(\w+)\s*\)\s*([^;_][^;]*);", r"__ff \1 \2;", flat)
    stmts = [x.strip() for x in re.split(r";", flat) if x.strip()]
    for st in stmts:
        st = st.strip()
        if st.startswith("__ff"):
            _, clk, rest = st.split(None, 2)
            m = re.match(r"([\w\[\]]+)\s*<=\s*(.*)$", rest.strip(), flags=re.S)
            if not m:
                raise ValueError(f"cannot parse register assignment: {rest!r}")
            d = _Expr(_tokens(m.group(2)), nl, resolve).parse()
            nl.add_dff(d, resolve(m.group(1)), resolve(clk), name=prefix + "ff_" + m.group(1))
        elif st.startswith("assign"):
            m = re.match(r"assign\s+([\w\[\]]+)\s*=\s*(.*)$", st, flags=re.S)
            src = _Expr(_tokens(m.group(2)), nl, resolve).parse()
            nl.add_gate("buf", [src], resolve(m.group(1)))
        else:
            first = st.split(None, 1)[0]
            if first in _PRIM:
                m = re.match(r"(\w+)\s+(?:(\w+)\s*)?\((.*)\)$", st, flags=re.S)
                args = [a.strip() for a in m.group(3).split(",")]
                nl.add_gate(first, [resolve(a) for a in args[1:]], resolve(args[0]), name=prefix + (m.group(2) or f"g{len(nl.gates)}"))
            elif first in mods:
                m = re.match(r"(\w+)\s+(\w+)\s*\((.*)\)$", st, flags=re.S)
                sub_ports, _ = mods[first][0], None
                sub_names = [p.strip() for p in sub_ports.split(",") if p.strip()]
                conns = {}
                if "." in m.group(3):
                    for pm in re.finditer(r"\.\s*(\w+)\s*\(\s*([^)]*?)\s*\)", m.group(3)):
                        conns[pm.group(1)] = pm.group(2)
                else:
                    for pn, a in zip(sub_names, [x.strip() for x in m.group(3).split(",")]):
                        conns[pn] = a
                sub_body = mods[first][1]
                pmap = {}
                for pm in re.finditer(r"\b(input|output)\s*(?:\[(\d+)\s*:\s*(\d+)\])?\s*([\w\s,]+?)\s*;", sub_body):
                    rng = (int(pm.group(2)), int(pm.group(3))) if pm.group(2) is not None else None
                    for nm in (x.strip() for x in pm.group(4).split(",") if x.strip()):
                        if nm not in conns:
                            continue
                        outer = conns[nm]
                        inner_bits = _bus_names(nm, rng)
                        outer_bits = _bus_names(outer, rng) if rng and "[" not in outer else [outer]
                        if rng and "[" not in outer:
                            outer_bits = [resolve_bit(o, resolve) for o in _bus_names(outer, rng)]
                        else:
                            outer_bits = [resolve(outer)]
                        for ib, ob in zip(inner_bits, outer_bits):
                            pmap[ib] = ob
                _elaborate(nl, mods, first, prefix + m.group(2) + ".", pmap, consts)
            elif first in ("input", "output", "wire", "endmodule", "module"):
                continue
            else:
                raise ValueError(f"unsupported Verilog statement: {st[:60]!r}")


def resolve_bit(name, resolve):
    return resolve(name)
