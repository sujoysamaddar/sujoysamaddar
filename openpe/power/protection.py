"""Protective-device time-current characteristics (TCC) and coordination.

    relay = OvercurrentRelay("R1", pickup=400, tms=0.2, curve="IEC-VI", inst_pickup=4000)
    relay.time(2000)                       # operating time (s) at 2000 A (inf if it does not operate)
    fuse = CurvePoints("F1", [(100, 1000), (300, 10), (1000, 0.1), (5000, 0.01)])   # data-sheet points
    check_coordination(fuse, relay, i_min=300, i_max=8000, cti=0.3)
    plot_tcc([fuse, relay], i_range=(50, 20000), faults={"bolted fault": 8000}, save="tcc.png")

Relay curves follow IEC 60255-151  t = TMS * k / (M^a - 1)  and IEEE C37.112
t = TD * (A / (M^p - 1) + B), with M = I / pickup.  Generic thermal-magnetic breaker curves are
provided for studies, but real protective devices should be entered from the manufacturer's
published curve data (``CurvePoints``).
"""
import math
from dataclasses import dataclass

from ..core.plotstyle import modern
import numpy as np

from .system import PowerSystemError

IEC_CURVES = {"IEC-NI": (0.14, 0.02), "IEC-VI": (13.5, 1.0), "IEC-EI": (80.0, 2.0), "IEC-LTI": (120.0, 1.0)}
IEEE_CURVES = {"IEEE-MI": (0.0515, 0.02, 0.114), "IEEE-VI": (19.61, 2.0, 0.491), "IEEE-EI": (28.2, 2.0, 0.1217)}
CURVE_NAMES = list(IEC_CURVES) + list(IEEE_CURVES) + ["DT"]


class OvercurrentRelay:
    """Inverse-time (IEC / IEEE) or definite-time overcurrent relay with optional instantaneous element.

    pickup / inst_pickup are primary amperes; tms is the time multiplier (IEC) or time dial (IEEE);
    curve 'DT' is a definite-time element that trips after ``delay`` seconds above pickup.
    """

    def __init__(self, name, pickup, tms=1.0, curve="IEC-NI", inst_pickup=None, inst_delay=0.02, delay=0.5):
        curve = curve.upper()
        if curve not in CURVE_NAMES:
            raise PowerSystemError(f"unknown curve {curve!r}; choose from {', '.join(CURVE_NAMES)}")
        if pickup <= 0 or tms <= 0:
            raise PowerSystemError("pickup and tms must be > 0")
        self.name, self.pickup, self.tms, self.curve = name, float(pickup), float(tms), curve
        self.inst_pickup = None if inst_pickup is None else float(inst_pickup)
        self.inst_delay, self.delay = float(inst_delay), float(delay)

    def inverse_time(self, i):
        m = i / self.pickup
        if m <= 1.0:
            return math.inf
        if self.curve == "DT":
            return self.delay
        if self.curve in IEC_CURVES:
            k, a = IEC_CURVES[self.curve]
            return self.tms * k / (m ** a - 1.0)
        a, p, b = IEEE_CURVES[self.curve]
        return self.tms * (a / (m ** p - 1.0) + b)

    def time(self, i):
        t = self.inverse_time(i)
        if self.inst_pickup is not None and i >= self.inst_pickup:
            t = min(t, self.inst_delay)
        return t

    def __repr__(self):
        return f"OvercurrentRelay({self.name!r}, pickup={self.pickup:g}, tms={self.tms:g}, curve={self.curve})"


class CurvePoints:
    """A device curve given by (current A, time s) points (fuse / breaker data-sheet curves).
    Interpolated linearly on log-log axes; no operation below the first current, flat above the last."""

    def __init__(self, name, points):
        pts = sorted((float(i), float(t)) for i, t in points)
        if len(pts) < 2 or any(i <= 0 or t <= 0 for i, t in pts):
            raise PowerSystemError("a curve needs at least two (current, time) points with positive values")
        self.name = name
        self.points = pts
        self._li = np.log([p[0] for p in pts])
        self._lt = np.log([p[1] for p in pts])

    def time(self, i):
        if i < self.points[0][0]:
            return math.inf
        if i >= self.points[-1][0]:
            return self.points[-1][1]
        return float(math.exp(np.interp(math.log(i), self._li, self._lt)))

    def __repr__(self):
        return f"CurvePoints({self.name!r}, {len(self.points)} points)"


class ThermalMagneticBreaker:
    """Generic thermal-magnetic breaker: thermal element t = k / ((I/In)^2 - 1) above 1.05 In,
    magnetic element at ``inst_multiple`` * In clearing in ``inst_time``.  A simplified stand-in for
    studies - use manufacturer data (CurvePoints) for a real design."""

    def __init__(self, name, rating, inst_multiple=10.0, k=100.0, inst_time=0.02):
        self.name, self.rating, self.inst_multiple, self.k, self.inst_time = name, float(rating), float(inst_multiple), float(k), float(inst_time)

    def time(self, i):
        m = i / self.rating
        if m >= self.inst_multiple:
            return self.inst_time
        if m <= 1.05:
            return math.inf
        return min(self.k / (m * m - 1.0), 3600.0)

    def __repr__(self):
        return f"ThermalMagneticBreaker({self.name!r}, {self.rating:g} A)"


@dataclass
class CoordinationResult:
    down: str
    up: str
    ok: bool
    min_margin: float          # smallest (t_up - t_down) found (s)
    at_current: float          # current at which it occurs (A)
    cti: float
    currents: np.ndarray
    margins: np.ndarray

    def __str__(self):
        flag = "OK" if self.ok else "MISCOORDINATED"
        return (f"{self.down} -> {self.up}: {flag}, minimum margin {self.min_margin:.3f} s at {self.at_current:.0f} A "
                f"(required {self.cti:g} s)")


def check_coordination(down, up, i_min, i_max, cti=0.3, n=300):
    """Check that ``up`` (upstream) is slower than ``down`` (downstream) by at least ``cti`` seconds for
    every fault current between ``i_min`` and ``i_max`` at which the downstream device operates."""
    cur = np.geomspace(i_min, i_max, n)
    margins = np.full(n, np.inf)
    for k, i in enumerate(cur):
        td = down.time(i)
        if math.isinf(td):
            continue
        margins[k] = up.time(i) - td
    kmin = int(np.argmin(margins))
    mm = float(margins[kmin])
    ok = bool(np.all(margins >= cti - 1e-12))
    return CoordinationResult(down.name, up.name, ok, mm, float(cur[kmin]), cti, cur, margins)


def suggest_tms(up, down, i_coord, cti=0.3):
    """Time multiplier for the upstream inverse-time relay so that it trips ``cti`` s after the downstream
    device at the current ``i_coord`` (operating time is proportional to TMS)."""
    td = down.time(i_coord)
    if math.isinf(td):
        raise PowerSystemError("the downstream device does not operate at that current")
    probe = OvercurrentRelay(up.name, up.pickup, 1.0, up.curve, None, delay=up.delay)
    t1 = probe.inverse_time(i_coord)
    if math.isinf(t1):
        raise PowerSystemError("the upstream relay does not pick up at that current")
    return (td + cti) / t1


def coordination_study(devices, i_min, i_max, cti=0.3):
    """``devices`` ordered from the load towards the source; checks every adjacent pair."""
    return [check_coordination(d, u, i_min, i_max, cti) for d, u in zip(devices, devices[1:])]


@modern
def plot_tcc(devices, i_range=(10.0, 1e5), faults=None, t_range=(0.01, 1000.0), title="Time-current curves",
             save=None, show=False):
    """Log-log time-current plot of devices, with vertical markers for fault currents ({label: amps})."""
    if show:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(8, 6))
    else:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    cur = np.geomspace(i_range[0], i_range[1], 600)
    for d in devices:
        t = np.array([d.time(i) for i in cur])
        t[~np.isfinite(t)] = np.nan
        ax.loglog(cur, t, label=d.name, lw=1.6)
    for label, amps in (faults or {}).items():
        ax.axvline(amps, color="gray", ls="--", lw=1)
        ax.text(amps, t_range[1] * 0.6, f" {label}\n {amps:,.0f} A", rotation=90, va="top", ha="right", fontsize=8, color="gray")
    ax.set(xlabel="current (A)", ylabel="time (s)", title=title, ylim=t_range, xlim=i_range)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
        plt.close(fig)
    return fig
