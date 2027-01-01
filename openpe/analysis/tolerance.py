"""Tolerance, sensitivity and worst-case analysis (LTspice ``.step`` / ``.mc``, PSpice Monte Carlo and Worst Case).

    from openpe import tolerance as tol
    spec = {"R1": 0.01, "C1": 0.20, "L1": 0.10, "Vin": ("uniform", 0.05), "B3:kp": 0.05}   # name[:attr] -> tolerance
    sim = dict(dt=0.1e-6, t_end=4e-3)
    metric = lambda res: res.last(0.5e-3).mean("V(out)")

    mc = tol.monte_carlo(circuit, spec, metric, sim, n=200, seed=1, workers=4)
    mc.summary()                  # mean, sigma, min, max, percentiles, yield against limits=(lo, hi)
    wc = tol.worst_case(circuit, spec, metric, sim)           # one-at-a-time sensitivities, then the extreme corners
    se = tol.sensitivity(circuit, spec, metric, sim)          # d metric / d parameter, normalised (% metric per % parameter)

``sim`` is the dict of transient arguments, or a function ``f(circuit)`` returning any result (``lambda c: c.op()``, ``lambda c: c.ac(freqs, source="V1")``, ``lambda c: c.loop_gain("VZ", freqs)``)
that ``metric`` then reads: yield of a bias point, of a filter's corner frequency, of a loop's phase margin.

A tolerance is a fraction (``0.05`` = 5 %, Gaussian with sigma = tol/3, truncated at +-tol... see ``dist``) or a tuple
``("uniform", tol)`` / ``("normal", tol)`` / ``("normal", tol, sigma_divisor)``.  Parameters are drawn independently;
use ``groups=[("R1", "R2")]`` to make parts share one draw (matched resistors on one die).  ``workers > 1`` runs the
simulations in forked processes (Linux / macOS).
"""
import math
import multiprocessing as mp
from dataclasses import dataclass, field

import numpy as np

_JOB: dict = {}


def _parse_spec(spec):
    out = {}
    for key, t in spec.items():
        if isinstance(t, (int, float)):
            out[key] = ("normal", float(t), 3.0)
        else:
            kind = t[0]
            if kind not in ("normal", "uniform"):
                raise ValueError(f"{key}: distribution must be 'normal' or 'uniform'")
            out[key] = (kind, float(t[1]), float(t[2]) if len(t) > 2 else 3.0)
        if out[key][1] < 0:
            raise ValueError(f"{key}: tolerance must be >= 0")
    return out


def _split(key):
    return tuple(key.split(":", 1)) if ":" in key else (key, None)


def _apply(circuit, factors, nominal):
    c = circuit.copy()
    for key, f in factors.items():
        tgt, attr = _split(key)
        c.set_value(tgt, **({attr: nominal[key] * f} if attr else {}), **({} if attr else {"value": nominal[key] * f}))
    return c


def _nominals(circuit, spec):
    nom = {}
    for key in spec:
        tgt, attr = _split(key)
        nom[key] = float(circuit.get_value(tgt, attr))
    return nom


def _analyse(circuit, sim):
    """Run one analysis on a circuit: ``sim`` is a dict of ``simulate`` arguments, or any callable ``f(circuit) -> result`` (an operating point, an AC sweep, a noise or loop-gain run ...)."""
    return sim(circuit) if callable(sim) else circuit.simulate(**sim)


def _run_one(factors):
    j = _JOB
    c = _apply(j["circuit"], factors, j["nominal"])
    return float(j["metric"](_analyse(c, j["sim"])))


def _map(circuit, nominal, metric, sim, factor_list, workers):
    _JOB.update(circuit=circuit, nominal=nominal, metric=metric, sim=sim)
    if workers and workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as pool:
            return pool.map(_run_one, factor_list)
    return [_run_one(f) for f in factor_list]


@dataclass
class MonteCarlo:
    values: np.ndarray
    nominal: float
    samples: list = field(default_factory=list)
    limits: tuple | None = None

    @property
    def yield_fraction(self):
        if not self.limits:
            return None
        lo, hi = self.limits
        v = self.values
        return float(np.mean((v >= (-math.inf if lo is None else lo)) & (v <= (math.inf if hi is None else hi))))

    def percentile(self, p):
        return float(np.percentile(self.values, p))

    def summary(self):
        v = self.values
        s = (f"Monte Carlo, {len(v)} runs: nominal {self.nominal:.6g}, mean {v.mean():.6g}, sigma {v.std(ddof=1):.3g}, "
             f"min {v.min():.6g}, max {v.max():.6g}, 1%-99% [{self.percentile(1):.6g}, {self.percentile(99):.6g}]")
        if self.limits:
            s += f", yield {100 * self.yield_fraction:.1f} % within {self.limits}"
        return s

    __repr__ = summary


def monte_carlo(circuit, spec, metric, sim, n=100, seed=None, workers=1, limits=None, groups=()):
    """Draw ``n`` random circuits within ``spec`` and evaluate ``metric(results)`` on each."""
    sp = _parse_spec(spec)
    nominal = _nominals(circuit, sp)
    rng = np.random.default_rng(seed)
    grouped = {k: g for g in groups for k in g}
    draws = []
    for _ in range(n):
        shared, f = {}, {}
        for key, (kind, t, div) in sp.items():
            gid = tuple(grouped[key]) if key in grouped else None
            if gid in shared:
                f[key] = shared[gid]
                continue
            if kind == "uniform":
                x = rng.uniform(-t, t)
            else:
                x = float(np.clip(rng.normal(0.0, t / div), -t, t)) if t else 0.0
            f[key] = 1.0 + x
            if gid is not None:
                shared[gid] = f[key]
        draws.append(f)
    vals = np.array(_map(circuit, nominal, metric, sim, draws, workers))
    nom = float(metric(_analyse(circuit.copy(), sim)))
    return MonteCarlo(vals, nom, draws, limits)


@dataclass
class Sensitivity:
    nominal: float
    rows: list                     # (key, d metric for +tol, d metric for -tol, normalised sensitivity)

    def ranked(self):
        return sorted(self.rows, key=lambda r: -abs(r[3]))

    def __repr__(self):
        lines = [f"nominal metric {self.nominal:.6g}", "parameter           +tol effect    -tol effect    %metric/%param"]
        for k, up, dn, s in self.ranked():
            lines.append(f"{k:<18} {up:+13.4g} {dn:+13.4g} {s:+14.3f}")
        return "\n".join(lines)


def sensitivity(circuit, spec, metric, sim, workers=1, step=None):
    """One-at-a-time response of the metric to +-tolerance (or +-``step``) on every parameter."""
    sp = _parse_spec(spec)
    nominal = _nominals(circuit, sp)
    keys = list(sp)
    jobs = [{}]
    for k in keys:
        d = step if step is not None else sp[k][1]
        jobs += [{k: 1.0 + d}, {k: 1.0 - d}]
    out = _map(circuit, nominal, metric, sim, jobs, workers)
    base = out[0]
    rows = []
    for i, k in enumerate(keys):
        up, dn = out[1 + 2 * i] - base, out[2 + 2 * i] - base
        d = step if step is not None else sp[k][1]
        norm = (out[1 + 2 * i] - out[2 + 2 * i]) / (2 * d * base) if base and d else 0.0
        rows.append((k, up, dn, norm))
    return Sensitivity(base, rows)


@dataclass
class WorstCase:
    nominal: float
    low: float
    high: float
    low_corner: dict
    high_corner: dict
    sens: Sensitivity

    def __repr__(self):
        return (f"worst case: nominal {self.nominal:.6g}, min {self.low:.6g} ({100 * (self.low / self.nominal - 1):+.1f} %), "
                f"max {self.high:.6g} ({100 * (self.high / self.nominal - 1):+.1f} %)")


def worst_case(circuit, spec, metric, sim, workers=1):
    """Extreme metric values assuming the metric is monotonic in each parameter: every part is set to the end of
    its tolerance that pushes the metric the same way (sign taken from the one-at-a-time sensitivities), then the
    corner is simulated.  Non-monotonic metrics are not covered: use :func:`monte_carlo` to check."""
    sp = _parse_spec(spec)
    nominal = _nominals(circuit, sp)
    sens = sensitivity(circuit, spec, metric, sim, workers)
    hi, lo = {}, {}
    for k, up, dn, _ in sens.rows:
        t = sp[k][1]
        pos_good = up >= dn
        hi[k] = 1.0 + t if pos_good else 1.0 - t
        lo[k] = 1.0 - t if pos_good else 1.0 + t
    vh, vl = _map(circuit, nominal, metric, sim, [hi, lo], workers)
    return WorstCase(sens.nominal, min(vl, vh), max(vl, vh), lo, hi, sens)
