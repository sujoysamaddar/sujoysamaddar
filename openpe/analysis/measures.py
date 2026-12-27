"""Named measurements of a simulation result, shared by ``.measure`` lines,
the command line, the GUIs and the parameter solver.

A measurement is a list such as ``["max", "V(out)"]`` or the same text,
``"overshoot V(b) 0"``.  Available kinds:

    mean rms min max pp final        statistics of a signal
    thd SIG F0 [CYCLES]              total harmonic distortion (ratio)
    rise SIG [T_STEP]                10-90 % rise time of a step response
    delay SIG [T_STEP]               time to reach 50 % of the step
    overshoot SIG [T_STEP]           overshoot in percent of the step size
    peaktime SIG [T_STEP]            time of the first peak after the step
    settle SIG [T_STEP]              2 % settling time
    power ELEMENT                    mean power absorbed by an element (W)
    eff OUT_ELEMENT IN_SOURCE        circuit efficiency P_out / P_in
    freq SIG [LEVEL]                 repetition frequency from rising crossings of LEVEL (default: mid-level between min and max)
    period SIG [LEVEL]               its inverse
    duty SIG [LEVEL]                 fraction of the time the signal is above LEVEL
    integ SIG                        time integral of the signal (trapezoidal)
    cross SIG LEVEL [rise|fall] [N]  time of the N-th crossing (default 1st, either direction), linear interpolation
    at SIG TIME                      value of the signal at a time
    maxat SIG / minat SIG            time at which the maximum / minimum occurs
"""
import numpy as np

from ..core.units import parse_value

KINDS = ("mean", "rms", "min", "max", "pp", "final", "thd", "rise", "delay", "overshoot", "peaktime",
         "settle", "power", "eff", "freq", "period", "duty", "integ", "cross", "at", "maxat", "minat")
_STEP = {"rise": "rise_time", "delay": "delay_time", "overshoot": "overshoot_pct",
         "peaktime": "peak_time", "settle": "settling_time"}


def split_spec(spec):
    return spec.split() if isinstance(spec, str) else list(spec)


def measure(res, spec):
    """Evaluate one measurement on a :class:`Results`."""
    spec = split_spec(spec)
    if len(spec) < 2:
        raise ValueError(f"measurement {' '.join(spec)!r} needs a signal, e.g. 'max V(out)'")
    kind, sig = spec[0].lower(), spec[1]
    if kind not in KINDS:
        raise ValueError(f"unknown measurement {kind!r}; choose from {', '.join(KINDS)}")
    if kind == "mean":
        return res.mean(sig)
    if kind == "rms":
        return res.rms(sig)
    if kind == "max":
        return res.max(sig)
    if kind == "min":
        return res.min(sig)
    if kind == "pp":
        return res.ripple(sig)
    if kind == "final":
        return res.final(sig)
    if kind == "thd":
        if len(spec) < 3:
            raise ValueError("thd needs the fundamental frequency: 'thd V(out) 50 [cycles]'")
        return res.thd(sig, parse_value(spec[2]), cycles=int(spec[3]) if len(spec) > 3 else 1)
    if kind == "power":
        return res.power(sig)
    if kind == "eff":
        if len(spec) < 3:
            raise ValueError("eff needs an output element and an input source: 'eff Rload Vin'")
        return res.efficiency(sig, spec[2])
    if kind in ("freq", "period", "duty", "integ", "cross", "at", "maxat", "minat"):
        return _waveform_measure(res, kind, sig, spec[2:])
    t_step = parse_value(spec[2]) if len(spec) > 2 else None
    return res.step_info(sig, t_step=t_step)[_STEP[kind]]


def _crossings(t, y, level, direction=None):
    """Times at which ``y`` crosses ``level`` (linear interpolation); direction 'rise', 'fall' or None for both."""
    d = y - level
    idx = np.nonzero(d[:-1] * d[1:] < 0)[0]
    zero = np.nonzero(d[1:] == 0)[0]
    idx = np.unique(np.concatenate([idx, zero[zero < len(d) - 1]])) if len(zero) else idx
    out = []
    for i in idx:
        rising = y[i + 1] > y[i]
        if direction == "rise" and not rising or direction == "fall" and rising:
            continue
        f = (level - y[i]) / (y[i + 1] - y[i]) if y[i + 1] != y[i] else 0.0
        out.append(float(t[i] + f * (t[i + 1] - t[i])))
    return out


def _waveform_measure(res, kind, sig, args):
    t, y = np.asarray(res.t, float), np.asarray(res[sig], float)
    if kind == "integ":
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))
    if kind == "at":
        if not args:
            raise ValueError("at needs a time: 'at V(out) 1m'")
        return float(np.interp(parse_value(args[0]), t, y))
    if kind == "maxat":
        return float(t[int(np.argmax(y))])
    if kind == "minat":
        return float(t[int(np.argmin(y))])
    if kind == "cross":
        if not args:
            raise ValueError("cross needs a level: 'cross V(out) 2.5 [rise|fall] [n]'")
        level = parse_value(args[0])
        direction = next((a.lower() for a in args[1:] if a.lower() in ("rise", "fall")), None)
        n = next((int(a) for a in args[1:] if a.isdigit()), 1)
        xs = _crossings(t, y, level, direction)
        if len(xs) < n:
            raise ValueError(f"{sig} crosses {level:g} only {len(xs)} time(s)")
        return xs[n - 1]
    level = parse_value(args[0]) if args else 0.5 * (float(y.max()) + float(y.min()))
    if kind == "duty":
        high = y > level
        dt = np.diff(t)
        return float(np.sum(dt * (high[:-1] | high[1:]) * 0.5 + dt * (high[:-1] & high[1:]) * 0.5) / (t[-1] - t[0]))
    rises = _crossings(t, y, level, "rise")
    if len(rises) < 2:
        raise ValueError(f"{sig} needs at least two rising crossings of {level:g} to define a period")
    period = (rises[-1] - rises[0]) / (len(rises) - 1)
    return period if kind == "period" else 1.0 / period
