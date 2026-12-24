"""Static timing analysis on a gate-level :class:`openpe.vlsi.logic.Netlist`.

    from openpe.vlsi import sta, cells, tech
    lib = cells.CellLib(tech.get("65nm"))
    rep = sta.analyze(netlist, lib, clock_period=500e-12, input_delay=0.0, output_delay=0.0, skew=0.0, wire_cap_per_fanout=1e-15)
    rep.worst_slack, rep.fmax, rep.critical_path, rep.endpoints, rep.hold_violations
    sta.annotate(netlist, lib)            # writes load-dependent gate delays (ps) into the netlist for the logic simulator

Model: every gate delay is the logical-effort delay for the load it actually drives (sum of the fan-out gates' input capacitances plus ``wire_cap_per_fanout`` per sink); arrival
times are propagated in topological order from the primary inputs (``input_delay``) and flip-flop outputs (clock-to-Q); endpoints are flip-flop D pins (required time
``period - setup - skew``) and primary outputs (``period - output_delay``).  The slowest and fastest paths are tracked separately for setup and hold.  Gates are taken at their
nominal ``size``; wires are lumped per fan-out (no extracted RC).  Combinational loops are reported, not silently cut.  One clock, ideal clock tree, single corner.
"""
from dataclasses import dataclass, field

from . import cells as cl
from .logic import Dff


@dataclass
class TimingReport:
    clock_period: float
    worst_slack: float
    fmax: float
    critical_path: list                       # [(net, arrival_ps)]
    endpoints: dict = field(default_factory=dict)       # endpoint -> (arrival, required, slack) in seconds
    hold_violations: list = field(default_factory=list)  # [(endpoint, slack)]
    arrival: dict = field(default_factory=dict)
    gate_delay: dict = field(default_factory=dict)

    @property
    def met(self):
        return self.worst_slack >= 0 and not self.hold_violations

    def to_text(self):
        lines = [f"clock {1e12 * self.clock_period:.1f} ps: worst setup slack {1e12 * self.worst_slack:+.1f} ps, fmax {self.fmax / 1e9:.3f} GHz, "
                 f"{'MET' if self.met else 'VIOLATED'}", "critical path:"]
        lines += [f"  {n:<24}{1e12 * t:9.1f} ps" for n, t in self.critical_path]
        if self.hold_violations:
            lines.append("hold violations: " + ", ".join(f"{e} ({1e12 * s:+.1f} ps)" for e, s in self.hold_violations))
        return "\n".join(lines)


def _loads(nl, lib, wire_cap):
    fo = nl.fanout()
    cap = {}
    for net in nl.nets:
        c = 0.0
        for ld in fo.get(net, ()):
            if isinstance(ld, Dff):
                c += lib.input_cap("DFF", ld.size) if net == ld.d else 0.5 * lib.input_cap("DFF", ld.size)
            else:
                c += lib.input_cap(_cell_name(ld), ld.size)
            c += wire_cap
        cap[net] = c
    return cap


def _cell_name(g):
    return cl.cell_for(g.kind, len(g.inputs)).name


def gate_delays(nl, lib, wire_cap_per_fanout=1e-15, output_load=0.0):
    """{gate name: delay (s)} for the load each gate drives (``output_load`` is added on primary outputs)."""
    cap = _loads(nl, lib, wire_cap_per_fanout)
    out = set(nl.outputs)
    return {g.name: lib.delay(_cell_name(g), g.size, cap[g.output] + (output_load if g.output in out else 0.0)) for g in nl.gates}, cap


def annotate(nl, lib, wire_cap_per_fanout=1e-15, output_load=0.0):
    """Store load-dependent delays (in ps) on the gates and flip-flops so ``LogicSim`` runs with realistic timing."""
    d, cap = gate_delays(nl, lib, wire_cap_per_fanout, output_load)
    for g in nl.gates:
        g.delay = 1e12 * d[g.name]
    for f in nl.dffs:
        f.clk_to_q = 1e12 * lib.clk_to_q(f.size, cap[f.q])
    return d


def analyze(nl, lib, clock_period, input_delay=0.0, output_delay=0.0, skew=0.0, wire_cap_per_fanout=1e-15, output_load=0.0):
    delays, cap = gate_delays(nl, lib, wire_cap_per_fanout, output_load)
    drivers = {g.output: g for g in nl.gates}
    consts = set(getattr(nl, "consts", {}))
    arr_max, arr_min, pred = {}, {}, {}
    for n in nl.inputs:
        arr_max[n] = arr_min[n] = input_delay
    for n in consts:
        arr_max[n] = arr_min[n] = 0.0
    for f in nl.dffs:
        t = lib.clk_to_q(f.size, cap[f.q])
        arr_max[f.q] = arr_min[f.q] = t
    state, order = {}, []

    def visit(net, path):
        if net in arr_max or net not in drivers:
            return
        st = state.get(net)
        if st == 1:
            raise ValueError("combinational loop through " + " -> ".join(path + [net]))
        if st == 2:
            return
        state[net] = 1
        g = drivers[net]
        for i in g.inputs:
            visit(i, path + [net])
        state[net] = 2
        order.append(g)
    for g in nl.gates:
        visit(g.output, [])
    for g in order:
        ins = [i for i in g.inputs]
        for i in ins:
            arr_max.setdefault(i, 0.0)
            arr_min.setdefault(i, 0.0)
        worst = max(ins, key=lambda i: arr_max[i])
        arr_max[g.output] = arr_max[worst] + delays[g.name]
        pred[g.output] = worst
        arr_min[g.output] = min(arr_min[i] for i in ins) + delays[g.name] * 0.8          # the 0.8 derates the fastest edge for hold
    endpoints, hold = {}, []
    for f in nl.dffs:
        a = arr_max.get(f.d, 0.0)
        req = clock_period - lib.setup() - skew
        endpoints[f.d + "->" + f.name] = (a, req, req - a)
        if arr_min.get(f.d, 0.0) - skew < lib.hold():
            hold.append((f.name, arr_min.get(f.d, 0.0) - skew - lib.hold()))
    for o in nl.outputs:
        a = arr_max.get(o, 0.0)
        req = clock_period - output_delay
        endpoints[o] = (a, req, req - a)
    if not endpoints:
        raise ValueError("no timing endpoints (no outputs and no flip-flops)")
    worst_ep = min(endpoints, key=lambda e: endpoints[e][2])
    net = worst_ep.split("->")[0]
    path = []
    while True:
        path.append((net, arr_max.get(net, 0.0)))
        if net not in pred:
            break
        net = pred[net]
    path.reverse()
    crit = max(a - 0.0 for a, _, _ in endpoints.values())
    setup_part = lib.setup() + skew
    fmax = 1.0 / (crit + (setup_part if any("->" in e for e in endpoints) else 0.0)) if crit > 0 else float("inf")
    return TimingReport(clock_period, endpoints[worst_ep][2], fmax, path, endpoints, hold, arr_max, delays)
