"""Motor-starting studies.

Static  (``motor_start_static``): the motor is replaced by its locked-rotor impedance (constant
impedance, ``lrc`` x rated current at ``pf_start``) and a load flow gives the voltage dip at every bus.

Dynamic (``motor_start_dynamic``): an induction motor (single-cage equivalent circuit) accelerates a
load behind the Thevenin equivalent of the system at its bus.  At every time step the electrical
network is solved as a phasor circuit and the speed follows the swing equation

    2 (H_motor + H_load) d(w)/dt = T_electric(slip, V) - T_load(w)

giving the voltage dip, starting current, speed and torque against time, the starting time, and
whether the motor stalls.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .loadflow import load_flow
from .shortcircuit import ShortCircuit
from .system import SQRT3, PowerSystemError


@dataclass
class StaticStartResult:
    motor: str
    bus: str
    v_before: dict
    v_start: dict
    start_current_ka: float
    start_mva: float
    v_min: float
    ok: bool

    @property
    def dips(self):
        return {b: self.v_before[b] - self.v_start[b] for b in self.v_start}

    def to_text(self):
        rows = [f"Static starting of {self.motor} at {self.bus}: {self.start_mva:.2f} MVA, {self.start_current_ka:.3f} kA",
                f"{'bus':<10}{'before':>9}{'starting':>10}{'dip %':>8}"]
        for b in self.v_start:
            rows.append(f"{b:<10}{self.v_before[b]:9.4f}{self.v_start[b]:10.4f}{100 * (self.v_before[b] - self.v_start[b]):8.2f}")
        rows.append(f"motor terminal {self.v_start[self.bus]:.3f} pu vs limit {self.v_min:.2f} pu: {'OK' if self.ok else 'TOO LOW'}")
        return "\n".join(rows)


def motor_start_static(ps, motor, v_min=0.80, method="newton"):
    """Voltage dip when ``motor`` starts across the line (other loads unchanged)."""
    if motor not in ps.motors:
        raise PowerSystemError(f"unknown motor {motor!r}")
    m = ps.motors[motor]
    before = load_flow(ps, method=method, source_impedance=True)
    if not before.converged:
        raise PowerSystemError("the load flow before starting did not converge")
    st = ps.copy()
    mm = st.motors[motor]
    mm.in_service = False
    s_start = mm.lrc * mm.mva
    p = s_start * mm.pf_start
    q = s_start * math.sqrt(1 - mm.pf_start ** 2)
    st.add_load(f"{motor}_start", mm.bus, p, q, zfrac=1.0)
    after = load_flow(st, method=method, source_impedance=True)
    if not after.converged:
        raise PowerSystemError("the load flow during starting did not converge (voltage collapse)")
    vs = {b.name: b.vm for b in after.buses}
    kv = ps.buses[m.bus].kv
    i_ka = m.lrc * m.mva * 1000.0 / (SQRT3 * kv) / 1000.0 * vs[m.bus]
    return StaticStartResult(motor, m.bus, {b.name: b.vm for b in before.buses}, vs, i_ka,
                             s_start * vs[m.bus] ** 2, v_min, vs[m.bus] >= v_min)


@dataclass
class InductionModel:
    """Single-cage equivalent circuit in per unit on the motor rating (1 pu voltage, synchronous speed = 1)."""
    r1: float = 0.012
    x1: float = 0.08
    xm: float = 3.0
    r2: float = 0.02
    x2: float = 0.08

    @classmethod
    def from_locked_rotor(cls, lrc=6.0, pf_start=0.2, xm=3.0, r1_share=0.4):
        """Parameters matching a locked-rotor current (x rated) and power factor: the locked-rotor
        impedance R + jX is split between stator and rotor (X equally)."""
        z = 1.0 / lrc
        r = z * pf_start
        x = z * math.sqrt(1 - pf_start ** 2)
        return cls(r1=r1_share * r, x1=x / 2, xm=xm, r2=(1 - r1_share) * r, x2=x / 2)

    def z_in(self, s):
        s = max(s, 1e-6)
        zr = complex(self.r2 / s, self.x2)
        zm = 1j * self.xm
        return complex(self.r1, self.x1) + zm * zr / (zm + zr)

    def torque(self, i_stator, s):
        s = max(s, 1e-6)
        zr = complex(self.r2 / s, self.x2)
        zm = 1j * self.xm
        i2 = i_stator * zm / (zm + zr)
        return abs(i2) ** 2 * self.r2 / s


@dataclass
class DynamicStartResult:
    motor: str
    t: np.ndarray
    speed: np.ndarray                 # pu of synchronous speed
    slip: np.ndarray
    current_pu: np.ndarray            # on the motor rating
    current_ka: np.ndarray
    v_terminal: np.ndarray            # pu
    torque: np.ndarray
    load_torque: np.ndarray
    start_time: float                 # time to reach 98 % of the final speed (nan if it never does)
    stalled: bool
    final_slip: float
    min_voltage: float
    inrush_ka: float
    log: list = field(default_factory=list)

    def to_text(self):
        state = "STALLED" if self.stalled else f"accelerates in {self.start_time:.2f} s"
        return (f"Dynamic starting of {self.motor}: {state}; inrush {self.inrush_ka:.3f} kA "
                f"({self.current_pu[0]:.2f} pu), minimum terminal voltage {self.min_voltage:.3f} pu, "
                f"final slip {100 * self.final_slip:.2f} %")


def motor_start_dynamic(ps, motor, model=None, load_torque=None, t_max=30.0, dt=0.002, v_source=None):
    """Dynamic starting of ``motor``.  ``model``: InductionModel (default: from the motor's lrc / pf_start);
    ``load_torque``: function of speed (pu) returning torque in pu of rated (default 0.1 + 0.9 w^2, a pump / fan)."""
    if motor not in ps.motors:
        raise PowerSystemError(f"unknown motor {motor!r}")
    m = ps.motors[motor]
    # Thevenin equivalent seen by the motor: utilities and generators only (running motors are ignored: conservative)
    th = ps.copy()
    for other in th.motors.values():
        other.in_service = False
    lf = load_flow(th, source_impedance=True)               # pre-start voltage at the motor bus, source droop included
    sc = ShortCircuit(th)
    k = th.index()[m.bus]
    zth_sys = sc.z1[k, k]
    v_th = complex(v_source) if v_source is not None else complex(lf.bus(m.bus).vm)
    zth = zth_sys * m.mva / ps.base_mva                         # on the motor base
    mdl = model or InductionModel.from_locked_rotor(m.lrc, m.pf_start)
    tl = load_torque or (lambda w: 0.1 + 0.9 * w * w)
    h = m.H + m.load_H
    kv = ps.buses[m.bus].kv
    i_base_ka = m.mva / (SQRT3 * kv)

    def electrical(w):
        s = 1.0 - w
        zin = mdl.z_in(s)
        i = v_th / (zth + zin)
        vt = v_th - i * zth
        return i, vt, mdl.torque(i, s)

    def accel(w):
        _, _, te = electrical(w)
        return (te - tl(w)) / (2.0 * h)

    rows = []
    w, t = 0.0, 0.0
    stalled = False
    n = int(t_max / dt) + 1
    for _ in range(n):
        i, vt, te = electrical(w)
        rows.append((t, w, 1.0 - w, abs(i), abs(vt), te, tl(w)))
        k1 = accel(w)
        k2 = accel(w + 0.5 * dt * k1)
        k3 = accel(w + 0.5 * dt * k2)
        k4 = accel(w + dt * k3)
        wn = w + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        if wn >= 0.9999:
            break
        if abs(wn - w) < 1e-9 * dt and wn < 0.97 and t > 1.0:                 # speed stopped rising short of full speed
            if electrical(wn)[2] <= tl(wn) + 1e-9:
                stalled = True
                w = wn
                break
        if abs(wn - w) < 1e-10 and t > 3.0:                                      # settled at a steady operating point
            w = wn
            break
        w, t = wn, t + dt
    a = np.array(rows)
    wf = a[-1, 1]
    # a motor whose acceleration vanished below ~full speed with Te == TL settles (stall detection above); also catch slow crawl
    if not stalled and wf < 0.9:
        stalled = True
    t98 = float("nan")
    hit = np.nonzero(a[:, 1] >= 0.98 * wf)[0]
    if len(hit) and not stalled:
        t98 = float(a[hit[0], 0])
    return DynamicStartResult(motor, a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 3] * i_base_ka, a[:, 4], a[:, 5], a[:, 6],
                              t98, stalled, float(1.0 - wf), float(a[:, 4].min()), float(a[0, 3] * i_base_ka))
