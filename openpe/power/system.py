"""Power-system data model (the 'one-line diagram'): buses, lines, transformers,
generators, utilities, loads, motors, shunts, filters and harmonic sources.

Everything is stored in per unit on the system base (``base_mva``); the
``add_*`` methods accept engineering units and convert.  The studies in the
sibling modules (load flow, short circuit, arc flash, ...) read this model.

    ps = PowerSystem("plant", base_mva=100)
    ps.add_bus("GRID", kv=13.8)
    ps.add_bus("MV", kv=13.8)
    ps.add_bus("LV", kv=0.48)
    ps.add_utility("U1", "GRID", mva_sc=500, xr=10)
    ps.add_line("L1", "GRID", "MV", r=0.1, x=0.3, unit="ohm")
    ps.add_transformer("T1", "MV", "LV", mva=2.5, z_pct=5.75, xr=6)
    ps.add_load("L", "LV", mw=1.8, mvar=1.1)
"""
import math
from dataclasses import dataclass, field


SQRT3 = math.sqrt(3.0)


class PowerSystemError(ValueError):
    """Invalid power-system data or a study that cannot be carried out."""


@dataclass
class Bus:
    name: str
    kv: float
    kind: str = "pq"                 # "pq", "pv" or "slack"
    vm: float = 1.0                  # voltage magnitude set-point / initial value (pu)
    va: float = 0.0                  # angle (deg)
    x: float | None = None                  # optional diagram coordinates
    y: float | None = None


@dataclass
class Branch:
    name: str
    kind: str                        # "line" | "transformer"
    frm: str
    to: str
    r: float                         # pu on system base
    x: float
    b: float = 0.0                   # total line charging susceptance (pu)
    tap: float = 1.0                 # off-nominal tap ratio on the "from" side
    shift: float = 0.0               # phase shift (deg)
    rating_mva: float | None = None
    r0: float | None = None                 # zero-sequence series impedance (pu)
    x0: float | None = None
    conn_from: str = "YG"            # transformer winding connection: "YG", "Y" or "D"
    conn_to: str = "YG"
    zn_from: float = 0.0             # neutral grounding impedance (pu) on each side
    zn_to: float = 0.0
    in_service: bool = True


@dataclass
class Generator:
    name: str
    bus: str
    p_mw: float
    q_mvar: float = 0.0
    vset: float | None = None
    mva: float = 10.0
    xd2: float = 0.2                 # subtransient reactance (pu on own MVA)
    xd1: float = 0.3                 # transient reactance (pu on own MVA), used by stability
    x2: float | None = None
    x0: float = 0.05
    ra: float = 0.0
    H: float = 3.0                   # inertia constant (s on own MVA)
    D: float = 0.0                   # damping (pu)
    qmin: float | None = None
    qmax: float | None = None
    zn: float = 0.0                  # neutral grounding impedance (pu on own MVA); None = ungrounded
    grounded: bool = True
    in_service: bool = True
    inverter_based: bool = False     # PV or battery inverter: current-limited source, no inertia, no zero-sequence path


@dataclass
class Utility:
    name: str
    bus: str
    mva_sc: float
    xr: float = 10.0
    x0_ratio: float = 1.0            # Z0 / Z1
    vset: float = 1.0
    in_service: bool = True


@dataclass
class Load:
    name: str
    bus: str
    p_mw: float
    q_mvar: float = 0.0
    zfrac: float = 0.0               # fraction modelled as constant impedance (rest constant power)
    in_service: bool = True
    phases: tuple | None = None             # share of the load on phases a, b, c (sums to 1); None = balanced.  Used by the unbalanced load flow


@dataclass
class Motor:
    name: str
    bus: str
    kw: float
    pf: float = 0.88
    eff: float = 0.94
    lrc: float = 6.0                 # locked-rotor current (multiple of rated)
    pf_start: float = 0.2
    H: float = 0.5                   # motor inertia (s)
    load_H: float = 0.5              # load inertia (s)
    in_service: bool = True

    @property
    def mva(self):
        return self.kw / 1000.0 / self.eff / self.pf

    @property
    def p_mw(self):
        return self.kw / 1000.0 / self.eff

    @property
    def q_mvar(self):
        return self.p_mw * math.tan(math.acos(self.pf))


@dataclass
class Shunt:
    name: str
    bus: str
    mvar: float                      # capacitive > 0, inductive < 0 (at 1 pu voltage)
    in_service: bool = True


@dataclass
class Filter:
    name: str
    bus: str
    mvar: float                      # net fundamental Mvar delivered
    tuned_h: float                   # series-resonant harmonic order
    q_factor: float | None = None           # R = X_L(h_tuned) / Q; None: lossless
    in_service: bool = True


@dataclass
class HarmonicSource:
    name: str
    bus: str
    mva: float                       # rated apparent power of the non-linear load
    spectrum: dict = field(default_factory=dict)   # {harmonic order: % of rated fundamental current}


class PowerSystem:
    def __init__(self, name="system", base_mva=100.0, freq=60.0):
        if base_mva <= 0:
            raise PowerSystemError("base_mva must be > 0")
        self.name, self.base_mva, self.freq = name, float(base_mva), float(freq)
        self.buses, self.branches = {}, {}
        self.generators, self.utilities, self.loads = {}, {}, {}
        self.motors, self.shunts, self.filters, self.harmonic_sources = {}, {}, {}, {}

    # ------------------------------------------------------------------ adding elements
    def _new(self, table, name, what):
        if name in table:
            raise PowerSystemError(f"duplicate {what} name {name!r}")

    def _bus(self, name):
        if name not in self.buses:
            raise PowerSystemError(f"unknown bus {name!r}; buses: {', '.join(self.buses) or '-'}")
        return self.buses[name]

    def add_bus(self, name, kv, kind="pq", vm=1.0, va=0.0, x=None, y=None):
        self._new(self.buses, name, "bus")
        if kv <= 0:
            raise PowerSystemError(f"bus {name}: kv must be > 0")
        if kind not in ("pq", "pv", "slack"):
            raise PowerSystemError(f"bus {name}: kind must be 'pq', 'pv' or 'slack'")
        self.buses[name] = Bus(name, float(kv), kind, float(vm), float(va), x, y)
        return self.buses[name]

    def zbase(self, kv):
        """Base impedance (ohm) at ``kv`` kV on the system base."""
        return kv * kv / self.base_mva

    def ibase_ka(self, kv):
        return self.base_mva / (SQRT3 * kv)

    def add_line(self, name, frm, to, r, x, b=0.0, unit="pu", length=1.0, r0=None, x0=None,
                 rating_a=None, rating_mva=None):
        """Line / cable.  unit: 'pu' (r, x, b on the system base), 'ohm' (total ohms, b in siemens)
        or 'ohm_km' (per km, multiplied by ``length``).  Zero sequence defaults to 3x positive."""
        self._new(self.branches, name, "branch")
        f, t = self._bus(frm), self._bus(to)
        if f.kv != t.kv:
            raise PowerSystemError(f"line {name}: buses {frm} ({f.kv} kV) and {to} ({t.kv} kV) differ - use a transformer")
        if unit not in ("pu", "ohm", "ohm_km"):
            raise PowerSystemError("unit must be 'pu', 'ohm' or 'ohm_km'")
        k = length if unit == "ohm_km" else 1.0
        zb = self.zbase(f.kv)
        if unit == "pu":
            rp, xp, bp = float(r), float(x), float(b)
            r0p = None if r0 is None else float(r0)
            x0p = None if x0 is None else float(x0)
        else:
            rp, xp, bp = r * k / zb, x * k / zb, b * k * zb
            r0p = None if r0 is None else r0 * k / zb
            x0p = None if x0 is None else x0 * k / zb
        if rating_mva is None and rating_a is not None:
            rating_mva = SQRT3 * f.kv * rating_a / 1000.0
        br = Branch(name, "line", frm, to, rp, xp, bp, 1.0, 0.0, rating_mva,
                    3 * rp if r0p is None else r0p, 3 * xp if x0p is None else x0p)
        self.branches[name] = br
        return br

    def add_transformer(self, name, frm, to, mva, z_pct, xr=10.0, kv_from=None, kv_to=None, tap=1.0,
                        shift=0.0, conn=("D", "YG"), zn_from=0.0, zn_to=0.0, rating_mva=None):
        """Two-winding transformer.  ``z_pct`` is the impedance on its own ``mva`` rating, ``xr`` its X/R.
        ``kv_from`` / ``kv_to`` are the rated winding voltages (default: the bus voltages); ``tap`` is the
        off-nominal tap position (pu).  ``conn`` = (from winding, to winding), each 'YG' (grounded wye),
        'Y' (ungrounded wye) or 'D' (delta); ``zn_*`` are neutral impedances in ohms."""
        self._new(self.branches, name, "branch")
        f, t = self._bus(frm), self._bus(to)
        if mva <= 0 or z_pct <= 0:
            raise PowerSystemError(f"transformer {name}: mva and z_pct must be > 0")
        kvf, kvt = kv_from or f.kv, kv_to or t.kv
        for c in conn:
            if c not in ("YG", "Y", "D"):
                raise PowerSystemError("transformer connections must be 'YG', 'Y' or 'D'")
        z = z_pct / 100.0 * self.base_mva / mva * (kvf / f.kv) ** 2
        r = z / math.sqrt(1.0 + xr * xr)
        x = r * xr
        tap_eff = tap * (kvf / f.kv) / (kvt / t.kv)
        br = Branch(name, "transformer", frm, to, r, x, 0.0, tap_eff, shift, rating_mva or mva, r, x,
                    conn[0], conn[1], zn_from / self.zbase(f.kv), zn_to / self.zbase(t.kv))
        self.branches[name] = br
        return br

    def add_generator(self, name, bus, mw, mvar=0.0, vset=None, mva=None, xd2=0.2, xd1=None, x2=None, x0=0.05,
                      ra=0.0, H=3.0, D=0.0, qmin=None, qmax=None, zn_ohm=0.0, grounded=True, slack=False):
        self._new(self.generators, name, "generator")
        b = self._bus(bus)
        mva = mva or max(1.0, abs(mw) / 0.85)
        zn_pu = 0.0 if not zn_ohm else zn_ohm / (b.kv ** 2 / mva)         # on own MVA
        g = Generator(name, bus, float(mw), float(mvar), vset, float(mva), xd2, xd1 if xd1 is not None else 1.5 * xd2,
                      x2, x0, ra, H, D, qmin, qmax, zn_pu, grounded)
        self.generators[name] = g
        if slack:
            b.kind, b.vm = "slack", vset or b.vm
        elif vset is not None and b.kind == "pq":
            b.kind, b.vm = "pv", vset
        return g

    def add_pv(self, name, bus, mw, mvar=0.0, pf=None, mva=None, fault_pu=1.2, harmonics=False, spectrum=None):
        """A PV plant behind inverters, connected at ``bus``: a fixed P and Q injection in the load flow (``pf`` sets Q from P; a positive
        ``mvar`` is delivered), a current-limited source in the short-circuit study (it feeds ``fault_pu`` x its rated current into a
        close-in fault, 1.1 - 1.3 is typical) and, with ``harmonics=True``, a current source with the usual inverter spectrum (IEEE 1547 limits:
        about 3-4 % total harmonic current).  No inertia, no zero-sequence current."""
        if pf is not None:
            mvar = mw * math.tan(math.acos(min(max(pf, 0.01), 1.0)))
        mva = mva or max(math.hypot(mw, mvar), 1e-3)
        x = 1.0 / float(fault_pu)
        g = self.add_generator(name, bus, mw, mvar, None, mva, xd2=x, xd1=x, x2=x, x0=1000.0, ra=0.0, H=0.05, D=0.0, grounded=False)
        g.inverter_based = True
        if harmonics:
            sp = spectrum or {5: 2.0, 7: 1.5, 11: 0.8, 13: 0.6, 17: 0.4, 19: 0.3, 23: 0.2, 25: 0.2}
            self.add_harmonic_source(name + "_h", bus, mva, sp)
        return g

    def add_utility(self, name, bus, mva_sc, xr=10.0, x0_ratio=1.0, vset=1.0):
        self._new(self.utilities, name, "utility")
        b = self._bus(bus)
        if mva_sc <= 0:
            raise PowerSystemError(f"utility {name}: mva_sc must be > 0")
        u = Utility(name, bus, float(mva_sc), float(xr), float(x0_ratio), float(vset))
        self.utilities[name] = u
        b.kind, b.vm = "slack", vset
        return u

    def add_load(self, name, bus, mw, mvar=None, pf=None, zfrac=0.0, phases=None):
        self._new(self.loads, name, "load")
        self._bus(bus)
        if mvar is None:
            mvar = mw * math.tan(math.acos(pf)) if pf else 0.0
        if phases is not None:
            phases = tuple(float(x) for x in phases)
            if len(phases) != 3 or min(phases) < 0 or abs(sum(phases) - 1.0) > 1e-6:
                raise PowerSystemError(f"load {name}: phases must be three non-negative shares summing to 1")
        self.loads[name] = Load(name, bus, float(mw), float(mvar), float(zfrac), phases=phases)
        return self.loads[name]

    def add_motor(self, name, bus, kw=None, hp=None, pf=0.88, eff=0.94, lrc=6.0, pf_start=0.2, H=0.5, load_H=0.5):
        self._new(self.motors, name, "motor")
        self._bus(bus)
        if kw is None:
            if hp is None:
                raise PowerSystemError("give the motor rating as kw= or hp=")
            kw = hp * 0.7457
        self.motors[name] = Motor(name, bus, float(kw), pf, eff, lrc, pf_start, H, load_H)
        return self.motors[name]

    def add_shunt(self, name, bus, mvar):
        self._new(self.shunts, name, "shunt")
        self._bus(bus)
        self.shunts[name] = Shunt(name, bus, float(mvar))
        return self.shunts[name]

    def add_filter(self, name, bus, mvar, tuned_h, q_factor=None):
        self._new(self.filters, name, "filter")
        self._bus(bus)
        if tuned_h <= 1:
            raise PowerSystemError("a filter must be tuned above the fundamental (tuned_h > 1)")
        self.filters[name] = Filter(name, bus, float(mvar), float(tuned_h), q_factor)
        return self.filters[name]

    def add_harmonic_source(self, name, bus, mva, spectrum):
        self._new(self.harmonic_sources, name, "harmonic source")
        self._bus(bus)
        self.harmonic_sources[name] = HarmonicSource(name, bus, float(mva), {int(k): float(v) for k, v in spectrum.items()})
        return self.harmonic_sources[name]

    # ------------------------------------------------------------------ helpers
    @property
    def bus_names(self):
        return list(self.buses)

    def index(self):
        return {n: i for i, n in enumerate(self.buses)}

    def validate(self):
        """Raise PowerSystemError for a model that cannot be studied (no source, islands...)."""
        if not self.buses:
            raise PowerSystemError("the system has no buses")
        if not any(b.kind == "slack" for b in self.buses.values()):
            raise PowerSystemError("no slack bus: add a utility, or a generator with slack=True")
        idx = self.index()
        n = len(idx)
        seen, stack = {0}, [0]
        adj = {i: set() for i in range(n)}
        for br in self.branches.values():
            if br.in_service:
                a, b = idx[br.frm], idx[br.to]
                adj[a].add(b)
                adj[b].add(a)
        while stack:
            for j in adj[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        if len(seen) != n:
            lost = [name for name, i in idx.items() if i not in seen]
            raise PowerSystemError(f"buses not connected to the rest of the system: {', '.join(lost)}")
        return True

    def bus_injection(self, bus):
        """(P, Q) in MW / Mvar of generation minus load at a bus (constant-power part)."""
        p = q = 0.0
        for g in self.generators.values():
            if g.bus == bus and g.in_service:
                p, q = p + g.p_mw, q + g.q_mvar
        for l in self.loads.values():
            if l.bus == bus and l.in_service:
                p, q = p - l.p_mw * (1 - l.zfrac), q - l.q_mvar * (1 - l.zfrac)
        for m in self.motors.values():
            if m.bus == bus and m.in_service:
                p, q = p - m.p_mw, q - m.q_mvar
        return p, q

    def copy(self):
        import copy
        return copy.deepcopy(self)
