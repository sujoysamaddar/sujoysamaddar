"""SRAM cell analysis: static noise margin from the butterfly curves.

    from openpe.vlsi import memory, tech
    memory.snm(tech.get("65nm"), mode="hold")      # volts
    memory.snm(tech.get("65nm"), mode="read", beta=1.5)   # access transistor on, bit-line at Vdd: read disturb

The two cross-coupled inverters of a 6T cell are characterised by the DC transfer curves of one half-cell (an inverter, plus the access NMOS to the precharged bit line in read mode, with
the word line at Vdd).  The butterfly is the pair of curves ``y = f(x)`` and ``x = g(y)``; the static noise margin is the side of the largest square that fits in the smaller eye, found by
rotating the plot 45 degrees and measuring the largest separation (square diagonal = separation).  ``beta`` is the cell ratio (pull-down NMOS width over access NMOS width), ``dvth``
shifts one inverter's thresholds to study mismatch.  Hold SNM is about Vdd / 2 scaled by the inverter gain; read SNM is much smaller and shrinks with scaling and with a low beta.
"""
import numpy as np

from ..core.circuit import Circuit
from .cmos import AlphaMOS


def half_cell_vtc(tech, mode="hold", beta=2.0, size=1.0, dvth=0.0, points=241, vdd=None):
    vdd = tech.vdd if vdd is None else vdd
    c = Circuit("half cell")
    c.V("Vdd", "vdd", "0", vdd)
    c.V("Vin", "a", "0", 0.0)
    wn = size * beta * tech.w_unit if mode == "read" else size * tech.w_unit
    c.add(AlphaMOS("Mn", "q", "a", "0", tech, "nmos", w=wn, vth_shift=dvth), AlphaMOS("Mp", "q", "a", "vdd", tech, "pmos", w=size * tech.w_unit, vth_shift=dvth))
    if mode == "read":
        c.add(AlphaMOS("Ma", "vdd", "vdd", "q", tech, "nmos", w=size * tech.w_unit))          # access device: bit line and word line at Vdd
    elif mode != "hold":
        raise ValueError("mode must be 'hold' or 'read'")
    vin = np.linspace(0.0, vdd, points)
    return vin, np.array(c.dc("Vin", vin)["V(q)"])


def snm_from_curves(vin, f1, f2):
    """SNM (V) of the butterfly formed by ``y = f1(x)`` and ``x = f2(y)``, via the 45-degree rotation."""
    # curve A: points (x, f1(x));  curve B: points (f2(y), y)
    ax, ay = vin, f1
    bx, by = f2, vin
    ua, va = (ax - ay) / np.sqrt(2), (ax + ay) / np.sqrt(2)
    ub, vb = (bx - by) / np.sqrt(2), (bx + by) / np.sqrt(2)
    oa, ob = np.argsort(ua), np.argsort(ub)
    u = np.linspace(max(ua.min(), ub.min()), min(ua.max(), ub.max()), 4000)
    d = np.interp(u, ua[oa], va[oa]) - np.interp(u, ub[ob], vb[ob])
    pos, neg = d[d > 0], d[d < 0]
    if not len(pos) or not len(neg):
        return 0.0                                                # the curves do not cross: the cell has a single stable state (no hold)
    return float(min(pos.max(), -neg.min()) / np.sqrt(2))


def snm(tech, mode="hold", beta=2.0, size=1.0, dvth_a=0.0, dvth_b=0.0, vdd=None):
    """Static noise margin (V) of a 6T cell whose two inverters may differ by threshold shifts ``dvth_a`` / ``dvth_b`` (mismatch)."""
    vin, fa = half_cell_vtc(tech, mode, beta, size, dvth_a, vdd=vdd)
    _, fb = half_cell_vtc(tech, mode, beta, size, dvth_b, vdd=vdd)
    return snm_from_curves(vin, fa, fb)
