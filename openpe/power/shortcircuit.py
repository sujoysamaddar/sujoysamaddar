"""Short-circuit analysis by the impedance-matrix method (symmetrical components).

    sc = ShortCircuit(ps)                  # builds the positive, negative and zero sequence networks
    f = sc.fault("MV", "lg")               # FaultResult: I (kA), MVA, X/R, peak, phase currents
    print(sc.report())                     # 3-phase / LG / LL / LLG at every bus

Sources are modelled by their sub-transient impedances: utilities from the short-circuit
MVA and X/R, generators by Xd'' (X2, X0 optional), motors by 1/LRC.  Loads, line charging and
taps are neglected.  The pre-fault voltage is ``v_prefault`` (1.0 pu by default; use 1.05 / 1.1
for the IEC 60909 'maximum' voltage factor c).  Zero-sequence paths follow the transformer
winding connections ('YG' grounded wye, 'Y' ungrounded wye, 'D' delta) and neutral impedances.
This is a steady-state phasor study: it gives the initial symmetrical current I''k and the IEC 60909
peak ip = kappa * sqrt(2) * I''k, not decaying or breaking currents.
"""
import cmath
import math
from dataclasses import dataclass

import numpy as np

from .system import SQRT3, PowerSystemError

_A = cmath.exp(2j * math.pi / 3)


@dataclass
class FaultResult:
    bus: str
    kv: float
    kind: str                 # "3ph", "lg", "ll", "llg"
    i_ka: float               # fault current magnitude (kA): phase current, or ground current for LG/LLG
    mva: float                # equivalent fault MVA (sqrt(3) * kV * I)
    phase_ka: tuple           # |Ia|, |Ib|, |Ic| in kA
    ground_ka: float          # 3*I0 (kA)
    i1: complex               # sequence currents (pu)
    i2: complex
    i0: complex
    xr: float                 # X/R seen at the bus (from Z1)
    peak_ka: float            # IEC 60909 peak current kappa*sqrt(2)*I''k (3-phase value)
    z1: complex = 0j          # Thevenin impedances at the bus (pu)
    z2: complex = 0j
    z0: complex = 0j


@dataclass
class FaultDetail:
    bus: str
    bus_voltages: dict        # post-fault voltage (pu) of every bus
    branch_ka: dict           # branch -> fault current magnitude (kA at its 'from' side)
    source_ka: dict           # source name -> contribution (kA at its own bus voltage)


class ShortCircuit:
    def __init__(self, ps, v_prefault=1.0):
        ps.validate()
        self.ps = ps
        self.v_pre = float(v_prefault)
        self.idx = ps.index()
        self.names = list(self.idx)
        self.sources = self._sources()
        self.y1, self.y2, self.y0 = (self._ybus(s) for s in (1, 2, 0))
        self.z1 = np.linalg.inv(self.y1)
        self.z2 = np.linalg.inv(self.y2)
        self.z0 = np.linalg.inv(self.y0)

    # ------------------------------------------------------------------ model
    def _sources(self):
        """(name, bus, z1, z2, z0) per source on the system base; z0 None = no zero-sequence path."""
        ps, base = self.ps, self.ps.base_mva
        out = []
        for u in ps.utilities.values():
            if not u.in_service:
                continue
            zmag = base / u.mva_sc
            r = zmag / math.sqrt(1 + u.xr ** 2)
            z1 = complex(r, r * u.xr)
            out.append((u.name, u.bus, z1, z1, z1 * u.x0_ratio))
        for g in ps.generators.values():
            if not g.in_service:
                continue
            k = base / g.mva
            z1 = complex(g.ra, g.xd2) * k
            z2 = complex(g.ra, g.x2 if g.x2 is not None else g.xd2) * k
            z0 = (complex(g.ra, g.x0) + 3 * g.zn) * k if g.grounded else None
            out.append((g.name, g.bus, z1, z2, z0))
        for m in ps.motors.values():
            if not m.in_service:
                continue
            zmag = (1.0 / m.lrc) * base / m.mva
            ang = math.acos(m.pf_start)
            z = complex(zmag * math.cos(ang), zmag * math.sin(ang))
            out.append((m.name, m.bus, z, z, None))
        return out

    def _ybus(self, seq):
        ps, idx = self.ps, self.idx
        n = len(idx)
        Y = np.zeros((n, n), complex)

        def series(f, t, z):
            y = 1.0 / z
            Y[f, f] += y
            Y[t, t] += y
            Y[f, t] -= y
            Y[t, f] -= y

        for br in ps.branches.values():
            if not br.in_service:
                continue
            f, t = idx[br.frm], idx[br.to]
            if seq in (1, 2):
                series(f, t, complex(br.r, br.x))
                continue
            z0 = complex(br.r0 if br.r0 is not None else 3 * br.r, br.x0 if br.x0 is not None else 3 * br.x)
            if br.kind == "line":
                series(f, t, z0)
                continue
            cf, ct = br.conn_from, br.conn_to
            zf = 3 * br.zn_from if cf == "YG" else 0.0
            zt = 3 * br.zn_to if ct == "YG" else 0.0
            if cf == "YG" and ct == "YG":
                series(f, t, z0 + zf + zt)
            elif cf == "YG" and ct == "D":
                Y[f, f] += 1.0 / (z0 + zf)
            elif cf == "D" and ct == "YG":
                Y[t, t] += 1.0 / (z0 + zt)
            # all other combinations: no zero-sequence path
        for name, bus, z1, z2, z0 in self.sources:
            z = {1: z1, 2: z2, 0: z0}[seq]
            if z is not None:
                Y[idx[bus], idx[bus]] += 1.0 / z
        if seq == 0:
            Y += np.eye(n) * 1e-9                       # keeps floating zero-sequence islands invertible
        return Y

    # ------------------------------------------------------------------ faults
    def fault(self, bus, kind="3ph", zf=0.0):
        """Fault at ``bus``: kind '3ph', 'lg' (A-G), 'll' (B-C) or 'llg' (B-C-G); ``zf`` fault impedance (pu)."""
        if bus not in self.idx:
            raise PowerSystemError(f"unknown bus {bus!r}")
        kind = kind.lower()
        k = self.idx[bus]
        v = self.v_pre
        z1, z2, z0 = self.z1[k, k], self.z2[k, k], self.z0[k, k]
        zf = complex(zf)
        if kind == "3ph":
            i1 = v / (z1 + zf)
            i2 = i0 = 0j
        elif kind == "lg":
            i1 = i2 = i0 = v / (z1 + z2 + z0 + 3 * zf)
        elif kind == "ll":
            i1 = v / (z1 + z2 + zf)
            i2, i0 = -i1, 0j
        elif kind == "llg":
            zg = z0 + 3 * zf
            i1 = v / (z1 + z2 * zg / (z2 + zg))
            i2 = -i1 * zg / (z2 + zg)
            i0 = -i1 * z2 / (z2 + zg)
        else:
            raise PowerSystemError("kind must be '3ph', 'lg', 'll' or 'llg'")
        ia = i1 + i2 + i0
        ib = _A ** 2 * i1 + _A * i2 + i0
        ic = _A * i1 + _A ** 2 * i2 + i0
        kv = self.ps.buses[bus].kv
        ib_ka = self.ps.ibase_ka(kv)
        phase = (abs(ia) * ib_ka, abs(ib) * ib_ka, abs(ic) * ib_ka)
        ground = abs(3 * i0) * ib_ka
        i_pu = {"3ph": abs(i1), "lg": abs(ia), "ll": abs(ib), "llg": abs(3 * i0)}[kind]
        i_ka = i_pu * ib_ka
        r, x = z1.real, z1.imag
        kappa = 1.02 + 0.98 * math.exp(-3.0 * r / x) if x > 0 else 1.0
        peak = kappa * math.sqrt(2) * abs(v / (z1 + zf)) * ib_ka          # peak of the three-phase fault current
        return FaultResult(bus, kv, kind, i_ka, SQRT3 * kv * i_ka, phase, ground, i1, i2, i0,
                           (x / r if r > 0 else math.inf), peak, z1, z2, z0)

    def three_phase_ka(self, bus):
        return self.fault(bus, "3ph").i_ka

    def detail(self, bus):
        """Fault-current distribution for a bolted three-phase fault at ``bus`` (branch and source contributions)."""
        ps, idx = self.ps, self.idx
        k = idx[bus]
        vpre = self.v_pre
        vf = vpre * (1.0 - self.z1[:, k] / self.z1[k, k])          # post-fault bus voltages
        res = FaultDetail(bus, {nm: complex(vf[i]) for nm, i in idx.items()}, {}, {})
        for br in ps.branches.values():
            if br.in_service:
                f, t = idx[br.frm], idx[br.to]
                i_pu = abs((vf[f] - vf[t]) / complex(br.r, br.x))
                res.branch_ka[br.name] = i_pu * ps.ibase_ka(ps.buses[br.frm].kv)
        for name, sbus, z1, _, _ in self.sources:
            i_pu = abs((vpre - vf[idx[sbus]]) / z1)
            res.source_ka[name] = i_pu * ps.ibase_ka(ps.buses[sbus].kv)
        return res

    def all_buses(self, kinds=("3ph", "lg", "ll", "llg")):
        """{bus: {kind: FaultResult}} for every bus."""
        return {nm: {k: self.fault(nm, k) for k in kinds} for nm in self.names}

    def report(self):
        rows = [f"Short circuit (pre-fault {self.v_pre:.3f} pu); currents in kA",
                f"{'bus':<10}{'kV':>8}{'3-phase':>10}{'MVA':>10}{'X/R':>7}{'peak':>9}{'L-G':>9}{'L-L':>9}{'L-L-G':>9}"]
        for nm in self.names:
            f3, lg, ll, lgg = (self.fault(nm, k) for k in ("3ph", "lg", "ll", "llg"))
            rows.append(f"{nm:<10}{f3.kv:8.3f}{f3.i_ka:10.3f}{f3.mva:10.1f}{f3.xr:7.1f}{f3.peak_ka:9.3f}"
                        f"{lg.i_ka:9.3f}{ll.i_ka:9.3f}{lgg.i_ka:9.3f}")
        return "\n".join(rows)
