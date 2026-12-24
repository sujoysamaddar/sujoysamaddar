"""On-chip interconnect: Elmore delay, distributed RC lines, optimal repeater insertion.

    elmore_delay(tree, "sink")                   # tree = {node: (parent, R_to_parent, C_at_node)}, root = None parent
    wire_delay(t, length_um)                     # 0.38 R C of a distributed line (50 % point)
    best = repeaters(t, length_um, driver_size=1)   # Bakoglu optimum: count, size, delay; compare with the unrepeated line
    ladder_circuit(t, length_um, sections)       # an RC ladder for the circuit solver (checks the closed forms)

For a distributed RC line the 50 % delay is 0.38 R C (R, C total), against 0.69 R C for a lumped one; wire delay grows with the square of the length, which is why
beyond :meth:`Technology.wire_critical_length_um` repeaters (or wider / upper-level wires) are needed.  The repeater formulas are the classical ones (Bakoglu), with the
driver resistance ``R0`` and input capacitance ``C0`` of the unit inverter taken from the technology.
"""
import math
from dataclasses import dataclass

from ..core.circuit import Circuit


def elmore_delay(tree, sink):
    """Elmore delay (s) from the root to ``sink``.  ``tree`` maps node -> (parent or None, resistance to parent in ohm, capacitance at the node in F)."""
    kids = {}
    for n, (par, _, _) in tree.items():
        kids.setdefault(par, []).append(n)

    def downstream(n):
        return tree[n][2] + sum(downstream(k) for k in kids.get(n, ()))
    path, n = [], sink
    while tree[n][0] is not None:
        path.append(n)
        n = tree[n][0]
    return sum(tree[n][1] * downstream(n) for n in path)


def wire_rc(tech, length_um):
    """Total resistance (ohm) and capacitance (F) of a local wire."""
    return tech.wire_r * length_um, tech.wire_c * 1e-15 * length_um


def wire_delay(tech, length_um, r_driver=0.0, c_load=0.0):
    """50 % delay (s) of a distributed RC wire driven by ``r_driver`` into ``c_load``: 0.38 Rw Cw + 0.69 (Rd Cw + Rd CL + Rw CL)."""
    rw, cw = wire_rc(tech, length_um)
    return 0.38 * rw * cw + 0.69 * (r_driver * (cw + c_load) + rw * c_load)


@dataclass
class RepeaterPlan:
    count: int
    size: float
    delay_s: float
    unrepeated_delay_s: float

    @property
    def speedup(self):
        return self.unrepeated_delay_s / self.delay_s


def repeaters(tech, length_um, driver_size=None):
    """Bakoglu repeater insertion for a wire of ``length_um``: k = sqrt(0.4 Rw Cw / (0.7 R0 C0)), h = sqrt(R0 Cw / (Rw C0)).  The baseline (``unrepeated_delay_s``) is a single driver of
    the same optimal size ``h`` (or ``driver_size``) so the speed-up measures repeater insertion itself, not just a bigger driver; wires too short to benefit get ``count = 1``."""
    rw, cw = wire_rc(tech, length_um)
    r0, c0 = tech.r_on_n, tech.c_gate_unit
    h_opt = max(math.sqrt(r0 * cw / (rw * c0)), 1.0) if rw > 0 else 1.0
    h = driver_size or h_opt
    unrep = wire_delay(tech, length_um, r_driver=r0 / h, c_load=c0 * h)
    k = math.sqrt(0.4 * rw * cw / (0.7 * r0 * c0))
    n = max(1, round(k))
    if n == 1:
        return RepeaterPlan(1, h, unrep, unrep)
    d = n * (0.7 * (r0 / h_opt) * (cw / n + c0 * h_opt) + 0.38 * (rw / n) * (cw / n) + 0.7 * (rw / n) * c0 * h_opt)
    return RepeaterPlan(n, h_opt, min(d, unrep), unrep)


def ladder_circuit(tech, length_um, sections=100, r_driver=0.0, c_load=0.0):
    """RC-ladder model of the wire for :class:`openpe.Circuit` (input node ``in``, output node ``out``; drive it with a step source and measure the 50 % crossing)."""
    rw, cw = wire_rc(tech, length_um)
    c = Circuit("wire")
    c.R("Rd", "in", "n0", max(r_driver, 1e-3))
    for k in range(sections):
        c.R(f"R{k}", f"n{k}", f"n{k + 1}", rw / sections)
        c.C(f"C{k}", f"n{k + 1}", "0", cw / sections)
    c.R("Rload", f"n{sections}", "out", 1e-3)
    if c_load:
        c.C("Cl", "out", "0", c_load)
    else:
        c.R("Rsink", "out", "0", 1e12)
    return c
