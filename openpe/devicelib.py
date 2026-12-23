"""Power-semiconductor library and datasheet-table loss / thermal analysis (PLECS / PSIM thermal-module style).

    from openpe import devicelib
    dev = devicelib.get("SiC-1200V-40m")                       # or devicelib.Device(...) from a datasheet
    rep = devicelib.analyse(res, "S1", dev, vdc=800, ta=60, rth_sink=0.25)
    print(rep)                                                 # conduction / switching loss, Tj (iterated), margins
    devicelib.efficiency_map(...)                              # not needed for a single point: see :func:`sweep_current`

A :class:`Device` holds what a datasheet gives:
  * the on-state curve ``v(i)`` at two junction temperatures (or ``rds_on`` + ``tc_rds`` + ``v0``),
  * switching energy tables ``eon(i)``, ``eoff(i)`` (and ``err(i)`` for the diode) measured at ``vref`` and ``tref``,
    scaled with V^kv and a temperature coefficient,
  * the thermal impedance Zth(j-c) as a Foster network ``[(R, tau), ...]``.

:func:`analyse` takes a transient simulation (the switch current waveform), finds the commutations, looks the energy
up in the table at each event's current, and closes the electro-thermal loop (Tj -> rds -> loss -> Tj) with a few
fixed-point iterations.  The built-in entries are *generic* parts typical of each technology class, not a specific
manufacturer's datasheet: enter your own part with :class:`Device` for sign-off numbers.
"""
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Device:
    name: str
    kind: str                       # "mosfet" | "igbt" | "diode"
    vmax: float                     # rated blocking voltage (V)
    imax: float                     # rated current (A)
    rds_on: float = 0.0             # ohm at 25 C (MOSFET)
    v0: float = 0.0                 # on-state threshold voltage (V): IGBT Vce0, diode Vf0, MOSFET 0
    r_dyn: float = 0.0              # on-state slope resistance (IGBT / diode, ohm)
    tc_rds: float = 0.004           # fractional change of resistance per K above 25 C
    tc_v0: float = 0.0              # V0 change per K (diodes are negative)
    eon: tuple = ((), ())           # (currents A, energies J) at vref, tref
    eoff: tuple = ((), ())
    err: tuple = ((), ())           # diode reverse recovery (or MOSFET Qoss/Eoss lump)
    vref: float = 600.0
    tref: float = 125.0
    kv: float = 1.3                 # E ~ (V/vref)^kv
    tc_esw: float = 0.002           # fractional change of switching energy per K from tref
    zth: tuple = ()                 # Foster stages ((R K/W, tau s), ...) junction -> case
    tj_max: float = 175.0
    note: str = ""

    def v_on(self, i, tj):
        """On-state voltage (V) at current i (A) and junction temperature."""
        i = np.abs(np.asarray(i, float))
        r = (self.rds_on + self.r_dyn) * (1 + self.tc_rds * (tj - 25.0))
        return (self.v0 + self.tc_v0 * (tj - 25.0)) + r * i

    def _e(self, table, i, v, tj):
        xs, ys = table
        if len(xs) == 0:
            return 0.0 * np.asarray(i, float)
        e = np.interp(np.abs(i), xs, ys)
        # beyond the table, extrapolate linearly with the last slope
        i_arr = np.abs(np.asarray(i, float))
        if len(xs) > 1:
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            e = np.where(i_arr > xs[-1], ys[-1] + slope * (i_arr - xs[-1]), e)
        return e * (abs(v) / self.vref) ** self.kv * (1 + self.tc_esw * (tj - self.tref))

    def e_on(self, i, v, tj):
        return self._e(self.eon, i, v, tj)

    def e_off(self, i, v, tj):
        return self._e(self.eoff, i, v, tj)

    def e_rr(self, i, v, tj):
        return self._e(self.err, i, v, tj)

    @property
    def rth_jc(self):
        return sum(r for r, _ in self.zth)

    def zth_at(self, t):
        """Thermal impedance Zth(j-c)(t) in K/W for a power step."""
        return sum(r * (1 - math.exp(-t / tau)) for r, tau in self.zth)


def _i(a, b):
    return (tuple(a), tuple(b))


DEVICES = {d.name: d for d in (
    Device("SiC-1200V-40m", "mosfet", 1200, 60, rds_on=0.040, tc_rds=0.0035,
           eon=_i([10, 20, 40, 60], [0.20e-3, 0.45e-3, 1.05e-3, 1.7e-3]),
           eoff=_i([10, 20, 40, 60], [0.06e-3, 0.12e-3, 0.28e-3, 0.45e-3]),
           err=_i([10, 20, 40, 60], [0.02e-3, 0.04e-3, 0.08e-3, 0.12e-3]), vref=800, tref=150, kv=1.3,
           zth=((0.12, 0.002), (0.12, 0.02), (0.12, 0.15)), tj_max=175, note="generic 1.2 kV SiC MOSFET"),
    Device("SiC-650V-30m", "mosfet", 650, 70, rds_on=0.030, tc_rds=0.003,
           eon=_i([10, 30, 60], [0.04e-3, 0.18e-3, 0.5e-3]), eoff=_i([10, 30, 60], [0.02e-3, 0.07e-3, 0.17e-3]),
           err=_i([10, 30, 60], [0.005e-3, 0.02e-3, 0.05e-3]), vref=400, tref=150, kv=1.2,
           zth=((0.10, 0.002), (0.10, 0.02), (0.10, 0.2)), tj_max=175, note="generic 650 V SiC MOSFET"),
    Device("GaN-650V-50m", "mosfet", 650, 30, rds_on=0.050, tc_rds=0.0065,
           eon=_i([5, 15, 30], [0.01e-3, 0.04e-3, 0.11e-3]), eoff=_i([5, 15, 30], [0.005e-3, 0.02e-3, 0.05e-3]),
           err=_i([5, 15, 30], [0.0, 0.0, 0.0]), vref=400, tref=125, kv=1.0,
           zth=((0.25, 0.001), (0.25, 0.01), (0.25, 0.1)), tj_max=150, note="generic 650 V GaN HEMT (no reverse recovery)"),
    Device("Si-MOSFET-100V-5m", "mosfet", 100, 100, rds_on=0.005, tc_rds=0.007,
           eon=_i([10, 50, 100], [0.01e-3, 0.06e-3, 0.15e-3]), eoff=_i([10, 50, 100], [0.01e-3, 0.05e-3, 0.12e-3]),
           err=_i([10, 50, 100], [0.005e-3, 0.03e-3, 0.08e-3]), vref=48, tref=125, kv=1.2,
           zth=((0.2, 0.002), (0.2, 0.02), (0.2, 0.1)), tj_max=175, note="generic 100 V trench MOSFET"),
    Device("IGBT-1200V-50A", "igbt", 1200, 50, v0=0.9, r_dyn=0.030, tc_rds=0.002,
           eon=_i([10, 25, 50, 100], [0.8e-3, 1.7e-3, 3.4e-3, 7.5e-3]),
           eoff=_i([10, 25, 50, 100], [0.7e-3, 1.5e-3, 2.9e-3, 5.8e-3]),
           err=_i([10, 25, 50, 100], [0.4e-3, 0.9e-3, 1.6e-3, 2.6e-3]), vref=600, tref=125, kv=1.35,
           zth=((0.15, 0.002), (0.25, 0.03), (0.20, 0.3)), tj_max=175, note="generic 1.2 kV trench IGBT"),
    Device("Diode-SiC-1200V-20A", "diode", 1200, 20, v0=0.95, r_dyn=0.045, tc_v0=-0.0012, tc_rds=0.002,
           err=_i([5, 10, 20], [0.005e-3, 0.01e-3, 0.02e-3]), vref=800, tref=150, kv=1.0,
           zth=((0.4, 0.002), (0.4, 0.03)), tj_max=175, note="generic SiC Schottky: capacitive charge only"),
    Device("Diode-Si-600V-30A", "diode", 600, 30, v0=0.85, r_dyn=0.015, tc_v0=-0.002, tc_rds=0.003,
           err=_i([10, 20, 30], [0.08e-3, 0.18e-3, 0.3e-3]), vref=400, tref=125, kv=0.6,
           zth=((0.5, 0.003), (0.5, 0.05)), tj_max=150, note="generic fast-recovery silicon diode"),
)}


def get(name):
    try:
        return DEVICES[name]
    except KeyError:
        raise KeyError(f"unknown device {name!r}; library: {', '.join(DEVICES)}") from None


def list_devices(kind=None, vmin=0.0):
    return [d for d in DEVICES.values() if (kind is None or d.kind == kind) and d.vmax >= vmin]


def recommend(vbus, ipeak, kind="mosfet", margin=1.5):
    """Library parts rated for ``margin * vbus`` and ``ipeak`` amps, cheapest-looking (smallest rating) first."""
    ok = [d for d in DEVICES.values() if d.kind == kind and d.vmax >= margin * vbus and d.imax >= ipeak]
    return sorted(ok, key=lambda d: (d.vmax, d.imax))


@dataclass
class DeviceLoss:
    device: str
    p_cond: float
    p_sw: float
    tj_mean: float
    tj_peak: float
    iterations: int
    f_sw_est: float
    events_on: int
    events_off: int
    tj_max: float
    ta: float
    p_total: float = field(init=False)

    def __post_init__(self):
        self.p_total = self.p_cond + self.p_sw

    @property
    def margin_k(self):
        return self.tj_max - self.tj_peak

    def __repr__(self):
        ok = "OK" if self.margin_k > 0 else "OVER LIMIT"
        return (f"{self.device}: conduction {self.p_cond:.2f} W + switching {self.p_sw:.2f} W = {self.p_total:.2f} W "
                f"(~{self.f_sw_est / 1e3:.1f} kHz), Tj mean {self.tj_mean:.1f} C / peak {self.tj_peak:.1f} C "
                f"vs limit {self.tj_max:.0f} C: {ok}")


def _events(i, thr):
    """Indices where |i| rises through / falls through the threshold."""
    on = (np.abs(i[1:]) >= thr) & (np.abs(i[:-1]) < thr)
    off = (np.abs(i[1:]) < thr) & (np.abs(i[:-1]) >= thr)
    return np.where(on)[0] + 1, np.where(off)[0]


def analyse(res, element, device, vdc, ta=40.0, rth_sink=0.0, window=None, thr_frac=0.02, iters=8, diode=False):
    """Loss and junction temperature of ``element`` from the current waveform ``I(element)`` of ``res``.

    vdc        voltage the device commutates (V), used to scale the table energies
    ta         ambient / heatsink reference temperature (C); rth_sink case-to-ambient resistance (K/W) adds
               ``rth_sink * P`` to the case temperature
    window     (t0, t1) to analyse; default: the whole record (use ``res.last(...)`` for a steady window)
    diode      True: devices with ``kind='diode'`` use only reverse-recovery at turn-off
    Returns :class:`DeviceLoss`.
    """
    t = np.asarray(res.t, float)
    i = np.asarray(res[f"I({element})"], float)
    if window:
        m = (t >= window[0]) & (t <= window[1])
        t, i = t[m], i[m]
    if len(t) < 4:
        raise ValueError("not enough samples in the analysis window")
    span = t[-1] - t[0]
    dt = np.median(np.diff(t))
    thr = thr_frac * max(np.max(np.abs(i)), 1e-9)
    on_idx, off_idx = _events(i, thr)
    is_diode = device.kind == "diode"
    tj = ta + 30.0
    n_it = 0
    p_cond = p_sw = 0.0
    for n_it in range(1, iters + 1):
        v = device.v_on(i, tj)
        p_cond = float(np.trapezoid(v * np.abs(i) * (np.abs(i) >= thr), t) / span) if hasattr(np, "trapezoid") \
            else float(np.trapz(v * np.abs(i) * (np.abs(i) >= thr), t) / span)
        e = 0.0
        for k in on_idx:
            ik = abs(i[min(k + 2, len(i) - 1)])
            if not is_diode:
                e += float(device.e_on(ik, vdc, tj))
        for k in off_idx:
            ik = abs(i[max(k - 1, 0)])
            e += float(device.e_rr(ik, vdc, tj)) if is_diode else float(device.e_off(ik, vdc, tj))
            if not is_diode and len(device.err[0]) and diode:
                e += float(device.e_rr(ik, vdc, tj))
        p_sw = e / span
        p = p_cond + p_sw
        tj_new = ta + (rth_sink + device.rth_jc) * p
        if abs(tj_new - tj) < 0.05:
            tj = tj_new
            break
        tj = 0.5 * (tj + tj_new)
    p = p_cond + p_sw
    # thermal ripple: Foster response of the instantaneous loss
    pw = device.v_on(i, tj) * np.abs(i) * (np.abs(i) >= thr)
    tcase = ta + rth_sink * p
    rise = np.zeros_like(pw)
    for r, tau in device.zth:
        x, state = np.empty_like(pw), p * r                       # start from the average (steady periodic state)
        a = math.exp(-dt / tau)
        for k in range(len(pw)):
            state = state * a + pw[k] * r * (1 - a)
            x[k] = state
        rise += x
    tj_peak = float(tcase + np.max(rise)) if len(rise) else tj
    tj_mean = float(tcase + np.mean(rise)) if len(rise) else tj
    f_est = len(on_idx) / span
    return DeviceLoss(device.name, p_cond, p_sw, max(tj_mean, tj), max(tj_peak, tj), n_it, f_est,
                      len(on_idx), len(off_idx), device.tj_max, ta)


def sweep_current(device, vdc, fsw, duty=0.5, currents=None, ta=40.0, rth_sink=0.5):
    """Quick analytic loss vs load current for a hard-switched leg (no simulation): rows of
    (I, P_cond, P_sw, Tj)."""
    currents = np.linspace(device.imax * 0.1, device.imax, 10) if currents is None else currents
    rows = []
    for ic in currents:
        tj = ta + 30.0
        for _ in range(20):
            pc = float(device.v_on(ic, tj) * ic * duty)
            ps = float((device.e_on(ic, vdc, tj) + device.e_off(ic, vdc, tj)) * fsw)
            tn = ta + (rth_sink + device.rth_jc) * (pc + ps)
            if abs(tn - tj) < 0.01:
                break
            tj = 0.5 * (tj + tn)
        rows.append((float(ic), pc, ps, tj))
    return rows
