"""Vectorised "banks" of identical linear passives (resistors, capacitors, inductors).

For circuits with many such parts the per-element Python calls (right-hand-side stamping, state updates, probes) dominate the run time.
A bank holds the parameters and the integration states of all elements of one type in numpy arrays and does the same work in a few
vectorised operations, with arithmetic identical to :class:`openpe.elements.Resistor` / ``Capacitor`` / ``Inductor``.  The simulator
builds banks automatically for a type with at least ``MIN_BANK`` elements (smaller circuits keep the plain per-element path), and the
matrices are still assembled from the elements, so only the per-step work changes.  Results agree with the per-element path to rounding error.
"""
import numpy as np

from . import elements as el

MIN_BANK = 8


class _Bank:
    kind = ""

    def __init__(self, elems, size):
        self.elems = elems
        self.size = size
        self.n = len(elems)
        self.i0 = np.array([e.idx[0] for e in elems], int)
        self.i1 = np.array([e.idx[1] for e in elems], int)
        self.pnames = [f"I({e.name})" for e in elems]
        self.i0m = np.where(self.i0 < 0, size, self.i0)           # ground goes to a dummy slot
        self.i1m = np.where(self.i1 < 0, size, self.i1)

    def refresh(self):
        """Re-read parameters after a value change (``.change`` events)."""

    def init(self, ctx):
        pass

    def stamp_b(self, rhs, ctx):
        pass

    def update(self, x, ctx):
        pass

    def snapshot(self):
        return None

    def restore(self, snap):
        pass

    def sync(self):
        """Copy the integration states back to the elements (for code that inspects them after a run)."""

    def _volt(self, x):
        xp = np.append(x, 0.0)
        return xp[self.i0] - xp[self.i1]


class ResistorBank(_Bank):
    kind = "R"

    def __init__(self, elems, size):
        super().__init__(elems, size)
        self.refresh()

    def refresh(self):
        self.r = np.array([e.r for e in self.elems], float)

    def probe(self, x):
        return self._volt(x) / self.r


class CapacitorBank(_Bank):
    kind = "C"

    def __init__(self, elems, size):
        super().__init__(elems, size)
        self.refresh()

    def refresh(self):
        self.c = np.array([e.c for e in self.elems], float)

    def init(self, ctx):
        self.v_prev = np.array([e.v_prev for e in self.elems], float)
        self.i_prev = np.array([e.i_prev for e in self.elems], float)

    def _geq_ieq(self, ctx):
        if ctx.method == "dc":
            g = np.zeros(self.n)
        else:
            g = (2.0 if ctx.method == "trap" else 1.0) * self.c / ctx.dt
        ieq = g * self.v_prev + (self.i_prev if ctx.method == "trap" else 0.0)
        return g, ieq

    def stamp_b(self, rhs, ctx):
        _, ieq = self._geq_ieq(ctx)
        m = self.size + 1
        rhs += (np.bincount(self.i0m, ieq, m) - np.bincount(self.i1m, ieq, m))[:self.size]

    def update(self, x, ctx):
        g, ieq = self._geq_ieq(ctx)
        v = self._volt(x)
        self.i_prev = g * v - ieq
        self.v_prev = v

    def probe(self, x):
        return self.i_prev

    def snapshot(self):
        return self.v_prev.copy(), self.i_prev.copy()

    def restore(self, snap):
        self.v_prev, self.i_prev = snap[0].copy(), snap[1].copy()

    def sync(self):
        for e, v, i in zip(self.elems, self.v_prev, self.i_prev):
            e.v_prev, e.i_prev = float(v), float(i)


class InductorBank(_Bank):
    kind = "L"

    def __init__(self, elems, size):
        super().__init__(elems, size)
        self.br = np.array([e.br[0] for e in elems], int)
        self.refresh()

    def refresh(self):
        self.l = np.array([e.l for e in self.elems], float)

    def init(self, ctx):
        self.v_prev = np.array([e.v_prev for e in self.elems], float)
        self.i_prev = np.array([e.i_prev for e in self.elems], float)

    def stamp_b(self, rhs, ctx):
        if ctx.method == "dc":
            r = np.zeros(self.n)
        else:
            r = (2.0 if ctx.method == "trap" else 1.0) * self.l / ctx.dt
        rhs[self.br] += -r * self.i_prev - (self.v_prev if ctx.method == "trap" else 0.0)

    def update(self, x, ctx):
        self.i_prev = x[self.br].copy()
        self.v_prev = self._volt(x)

    def probe(self, x):
        return self.i_prev

    def snapshot(self):
        return self.v_prev.copy(), self.i_prev.copy()

    def restore(self, snap):
        self.v_prev, self.i_prev = snap[0].copy(), snap[1].copy()

    def sync(self):
        for e, v, i in zip(self.elems, self.v_prev, self.i_prev):
            e.v_prev, e.i_prev = float(v), float(i)


_BANK_TYPES = ((el.Resistor, ResistorBank), (el.Capacitor, CapacitorBank), (el.Inductor, InductorBank))


def build_banks(elements, size, minimum=MIN_BANK):
    """Split ``elements`` into (loose elements, banks); only exact types are banked (subclasses keep their own behaviour)."""
    banks, taken = [], set()
    for cls, bank_cls in _BANK_TYPES:
        group = [e for e in elements if type(e) is cls]
        if len(group) >= minimum:
            banks.append(bank_cls(group, size))
            taken.update(id(e) for e in group)
    loose = [e for e in elements if id(e) not in taken]
    return loose, banks
