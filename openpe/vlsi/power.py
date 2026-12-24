"""Power estimation for a gate-level design: dynamic (switching activity x capacitance x V^2 x f), short-circuit allowance, and leakage.

    act = power.activity_from_sim(sim, cycles)            # toggles per clock cycle from a LogicSim run, or
    act = power.activity_probabilistic(netlist, input_prob=0.5, input_activity=0.5)
    rep = power.estimate(netlist, lib, activity=act, f_clk=1e9)
    rep.dynamic_w, rep.leakage_w, rep.clock_w, rep.total_w, rep.per_net

Dynamic power of a net is ``0.5 * alpha * C * Vdd^2 * f`` with ``alpha`` the transitions per cycle and ``C`` the capacitance it charges (driver output diffusion, the fan-out
gates' inputs and a lumped wire per fan-out); ``short_circuit`` adds a fraction (default 10 %) of it.  The clock network is modelled as ``clock_cap_per_ff`` per flip-flop
switching twice per cycle.  Leakage sums the library's relative leakage per cell times the unit-inverter leakage derived from the alpha-power model at Vgs = 0.
The probabilistic activity assumes independent signals (correct for tree logic, an approximation with reconvergent fan-out and registers).
"""
from dataclasses import dataclass, field

from . import cells as cl
from .logic import Dff


def unit_leakage_a(tech):
    """Leakage current of a unit inverter (A) from the node's ``ioff_na_um`` (the device models' sub-threshold tail is for waveforms, not for leakage budgets)."""
    return tech.unit_inverter_leakage_a


def activity_from_sim(sim, cycles):
    """Transitions per clock cycle for every net, from the toggle counts of a finished ``LogicSim`` run lasting ``cycles`` clock cycles."""
    return {n: c / cycles for n, c in sim.toggles.items()}


def activity_probabilistic(nl, input_prob=0.5, input_activity=0.5, mode="independent"):
    """(probability of 1, transitions per cycle) for every net, propagated through the gates assuming spatially independent signals.  Flip-flop outputs inherit the D statistics.

    ``mode="independent"`` (default): a new random vector every cycle, so a net with probability p toggles with probability 2 p (1 - p) per cycle (exact for tree logic);
    ``mode="density"``: Najm's transition density, ``sum_k P(dy/dx_k) * a_k`` with the input activities you give: use it for inputs that toggle less often than a random vector,
    at the price of over-estimating when several inputs change together."""
    if mode not in ("independent", "density"):
        raise ValueError("mode must be 'independent' or 'density'")
    p, a = {}, {}
    for n in nl.inputs:
        p[n], a[n] = input_prob, input_activity
    for n, v in getattr(nl, "consts", {}).items():
        p[n], a[n] = (1.0 if v == 1 else 0.0), 0.0
    drivers = {g.output: g for g in nl.gates}
    for f in nl.dffs:
        p[f.q], a[f.q] = 0.5, 0.5                      # initial guess, refined below
    done, order, stack = set(), [], set()

    def visit(net):
        if net in done or net not in drivers:
            return
        if net in stack:
            raise ValueError("combinational loop")
        stack.add(net)
        for i in drivers[net].inputs:
            visit(i)
        stack.discard(net)
        done.add(net)
        order.append(drivers[net])
    for g in nl.gates:
        visit(g.output)
    for _ in range(3 if nl.dffs else 1):
        for g in order:
            ps = [p.get(i, 0.5) for i in g.inputs]
            acts = [a.get(i, 0.5) for i in g.inputs]
            pr = _prob(g.kind, ps)
            p[g.output] = pr
            # transition density (Najm): sum over inputs of P(boolean difference) * input density
            act = 0.0
            for k in range(len(ps)):
                act += _bool_diff_prob(g.kind, ps, k) * acts[k]
            a[g.output] = act if mode == "density" else 2.0 * pr * (1.0 - pr)
        for f in nl.dffs:
            p[f.q] = p.get(f.d, 0.5)
            a[f.q] = min(a.get(f.d, 0.5), 1.0)           # a register output toggles at most once per cycle
    return {n: (p[n], a[n]) for n in p}


def _prob(kind, ps):
    if kind in ("and", "nand"):
        r = 1.0
        for x in ps:
            r *= x
    elif kind in ("or", "nor"):
        r = 1.0
        for x in ps:
            r *= 1 - x
        r = 1 - r
    elif kind in ("xor", "xnor"):
        r = 0.0
        for x in ps:
            r = r * (1 - x) + (1 - r) * x
    else:
        r = ps[0]
    return 1 - r if kind in ("nand", "nor", "xnor", "not") else r


def _bool_diff_prob(kind, ps, k):
    """Probability that the output depends on input k (the Boolean difference) given independent inputs."""
    others = [x for i, x in enumerate(ps) if i != k]
    if kind in ("and", "nand"):
        r = 1.0
        for x in others:
            r *= x
        return r
    if kind in ("or", "nor"):
        r = 1.0
        for x in others:
            r *= 1 - x
        return r
    return 1.0


@dataclass
class PowerReport:
    dynamic_w: float
    leakage_w: float
    clock_w: float
    short_circuit_w: float
    per_net: dict = field(default_factory=dict)
    f_clk: float = 0.0

    @property
    def total_w(self):
        return self.dynamic_w + self.leakage_w + self.clock_w + self.short_circuit_w

    def to_text(self):
        t = self.total_w
        return (f"{t * 1e3:.4g} mW at {self.f_clk / 1e6:.0f} MHz: dynamic {100 * self.dynamic_w / t:.0f} %, clock {100 * self.clock_w / t:.0f} %, "
                f"short-circuit {100 * self.short_circuit_w / t:.0f} %, leakage {100 * self.leakage_w / t:.0f} %")


def estimate(nl, lib, activity, f_clk, wire_cap_per_fanout=1e-15, short_circuit=0.10, clock_cap_per_ff=None):
    """``activity``: {net: transitions per cycle} or {net: (probability, transitions per cycle)}."""
    tech = lib.tech
    v2 = tech.vdd ** 2
    fo = nl.fanout()
    dyn, per = 0.0, {}
    for g in nl.gates:
        a = activity.get(g.output, 0.0)
        a = a[1] if isinstance(a, tuple) else a
        c = 0.5 * lib.input_cap(cl.cell_for(g.kind, len(g.inputs)).name, g.size)            # own diffusion
        for ld in fo.get(g.output, ()):
            c += (lib.input_cap("DFF", ld.size) if isinstance(ld, Dff) else lib.input_cap(cl.cell_for(ld.kind, len(ld.inputs)).name, ld.size)) + wire_cap_per_fanout
        e = 0.5 * a * c * v2 * f_clk
        per[g.output] = e
        dyn += e
    for f in nl.dffs:
        a = activity.get(f.q, 0.0)
        a = a[1] if isinstance(a, tuple) else a
        c = 1.0 * lib.c_unit * f.size
        for ld in fo.get(f.q, ()):
            c += (lib.input_cap(cl.cell_for(ld.kind, len(ld.inputs)).name, ld.size) if not isinstance(ld, Dff) else lib.input_cap("DFF", ld.size)) + wire_cap_per_fanout
        e = 0.5 * a * c * v2 * f_clk
        per[f.q] = e
        dyn += e
    c_clk = clock_cap_per_ff if clock_cap_per_ff is not None else 1.5 * lib.c_unit
    clock = len(nl.dffs) * c_clk * v2 * f_clk                                              # two transitions per cycle: C V^2 f
    i_leak = unit_leakage_a(tech)
    leak = sum(cl.cell_for(g.kind, len(g.inputs)).leak * g.size for g in nl.gates) * i_leak * tech.vdd
    leak += sum(cl.CELLS["DFF"].leak * f.size for f in nl.dffs) * i_leak * tech.vdd
    return PowerReport(dyn, leak, clock, short_circuit * dyn, per, f_clk)
