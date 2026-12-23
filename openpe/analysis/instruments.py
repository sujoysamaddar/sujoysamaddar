"""Virtual measurement instruments and output devices, read from a simulation :class:`Results`.

Instruments are declared in a netlist with ``.meter`` (or built from Python with :func:`make`) and read
after the run, over the measurement window (``.window``).  Every reading is a dict of named values plus a
text block for the console.

    .meter voltmeter  VM   V(out) [ac]                 true RMS (ac = AC component only), mean, peak
    .meter ammeter    AM   I(L1)  [ac]                 same for a current
    .meter wattmeter  WM   V(out) I(R1)                P, Q, S, power factor (V and I are two signals)
    .meter analyzer   PA   V(out) I(R1) f0=50          power analyzer: Vrms, Irms, P, Q, S, PF, crest, THD,
                                                       frequency
    .meter scope      SC   V(out) [trigger=0 slope=rise]  Vpp, mean, frequency (zero crossings), period
    .meter spectrum   SA   V(out) f0=50 [h=25]         harmonic table, THD, dominant harmonic
    .meter energy     EN   Rload                       energy absorbed by an element (J and Wh)
    .meter indicator  LED  V(out) threshold=3 [hyst=0.1]  ON/OFF state, duty cycle, transitions
    .meter gauge      G1   V(out) min=0 max=12         final value and percentage of the scale
    .meter logger     LG   V(out) I(L1) file=out.csv [decimate=10]   write the samples to CSV

Signals are any recorded name: ``V(node)``, ``V(a,b)``, ``I(element)``, ``speed(M1)``, ...
"""
import csv
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.units import parse_value


class MeterError(ValueError):
    pass


@dataclass
class Reading:
    name: str
    kind: str
    values: dict = field(default_factory=dict)
    text: str = ""

    def __getitem__(self, key):
        return self.values[key]


# ----------------------------------------------------------------------------------- helpers
def _split(tokens):
    """Signals and bare words in order, key=value pairs separately (keys are lower-cased)."""
    pos, kw = [], {}
    for t in tokens:
        key = t.split("=", 1)[0]
        if "=" in t and "(" not in key:
            kw[key.lower()] = t.split("=", 1)[1]
        else:
            pos.append(t)
    return pos, kw


def _num(kw, key, default=None):
    if key not in kw:
        return default
    try:
        return parse_value(kw[key])
    except ValueError:
        raise MeterError(f"{key}={kw[key]!r} is not a number") from None


def _sig(res, name):
    try:
        return np.asarray(res[name], dtype=float)
    except KeyError as exc:
        raise MeterError(str(exc).strip("'\"")) from None


def _rms(y):
    return float(np.sqrt(np.mean(y * y)))


def _crossings(t, y, level, rising=True):
    """Times at which y crosses ``level`` (linear interpolation) in the given direction."""
    a, b = y[:-1] - level, y[1:] - level
    idx = np.where((a < 0) & (b >= 0) if rising else (a > 0) & (b <= 0))[0]
    frac = a[idx] / (a[idx] - b[idx])
    return t[idx] + frac * (t[idx + 1] - t[idx])


def _frequency(t, y):
    """Mean frequency (Hz) from rising zero crossings about the mean; nan if fewer than two periods."""
    tc = _crossings(t, y, float(np.mean(y)), rising=True)
    if len(tc) < 2:
        return float("nan"), float("nan")
    period = float(np.mean(np.diff(tc)))
    return 1.0 / period, period


def _thd(res, name, f0, cycles=1, n=40):
    try:
        return res.thd(name, f0, cycles=cycles, n_harmonics=n)
    except (ValueError, IndexError, ZeroDivisionError):
        return float("nan")


def _fmt(v, unit=""):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.6g}{(' ' + unit) if unit else ''}"


def _block(name, kind, rows):
    width = max(len(r[0]) for r in rows) if rows else 10
    lines = [f"{kind} {name}"]
    lines += [f"  {lab:<{width}} = {_fmt(v, u)}" for lab, v, u in rows]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------- instruments
def _meter_v_or_i(res, name, pos, kw, kind):
    flags = {p.lower() for p in pos[1:]} | {k for k, v in kw.items() if v in ("1", "yes", "true")}
    if len(pos) < 1 or not flags <= {"ac"}:
        raise MeterError(f"{kind} needs one signal, e.g. .meter {kind} {'VM V(out)' if kind == 'voltmeter' else 'AM I(L1)'}")
    y = _sig(res, pos[0])
    mean = float(np.mean(y))
    ac_rms = _rms(y - mean)
    total = _rms(y)
    val, lab = (ac_rms, "ac rms") if "ac" in flags else (total, "rms")
    peak = float(np.max(np.abs(y)))
    rows = [(lab, val, ""), ("mean", mean, ""), ("peak", peak, ""),
            ("min", float(y.min()), ""), ("max", float(y.max()), "")]
    return Reading(name, kind, {"rms": val, "mean": mean, "peak": peak}, _block(name, kind, rows))


def _voltmeter(res, name, pos, kw):
    return _meter_v_or_i(res, name, pos, kw, "voltmeter")


def _ammeter(res, name, pos, kw):
    return _meter_v_or_i(res, name, pos, kw, "ammeter")


def _wattmeter(res, name, pos, kw):
    if len(pos) != 2:
        raise MeterError("wattmeter needs a voltage and a current, e.g. .meter wattmeter W1 V(out) I(R1)")
    v, i = _sig(res, pos[0]), _sig(res, pos[1])
    p = float(np.mean(v * i))
    s = _rms(v) * _rms(i)
    q = math.sqrt(max(s * s - p * p, 0.0))
    pf = p / s if s else float("nan")
    rows = [("P", p, "W"), ("Q (magnitude)", q, "var"), ("S", s, "VA"), ("power factor", pf, "")]
    return Reading(name, "wattmeter", {"P": p, "Q": q, "S": s, "pf": pf}, _block(name, "wattmeter", rows))


def _analyzer(res, name, pos, kw):
    if len(pos) != 2:
        raise MeterError("analyzer needs a voltage and a current, e.g. .meter analyzer PA V(out) I(R1) f0=50")
    v, i = _sig(res, pos[0]), _sig(res, pos[1])
    f0 = _num(kw, "f0")
    t = res.t
    vr, ir = _rms(v), _rms(i)
    p = float(np.mean(v * i))
    s = vr * ir
    q = math.sqrt(max(s * s - p * p, 0.0))
    freq, _ = _frequency(t, v)
    vals = {"Vrms": vr, "Irms": ir, "P": p, "Q": q, "S": s, "pf": p / s if s else float("nan"),
            "Vcrest": float(np.max(np.abs(v)) / vr) if vr else float("nan"),
            "Icrest": float(np.max(np.abs(i)) / ir) if ir else float("nan"), "f": freq}
    rows = [("Vrms", vr, "V"), ("Irms", ir, "A"), ("P", p, "W"), ("Q", q, "var"), ("S", s, "VA"),
            ("power factor", vals["pf"], ""), ("crest factor V", vals["Vcrest"], ""), ("crest factor I", vals["Icrest"], ""),
            ("frequency", freq, "Hz")]
    if f0:
        vals["THD_V"] = _thd(res, pos[0], f0, int(_num(kw, "cycles", 1)))
        vals["THD_I"] = _thd(res, pos[1], f0, int(_num(kw, "cycles", 1)))
        rows += [("THD V", 100 * vals["THD_V"], "%"), ("THD I", 100 * vals["THD_I"], "%")]
    return Reading(name, "analyzer", vals, _block(name, "power analyzer", rows))


def _scope(res, name, pos, kw):
    if len(pos) != 1:
        raise MeterError("scope needs one signal, e.g. .meter scope SC V(out)")
    y, t = _sig(res, pos[0]), res.t
    vals = {"pp": float(y.max() - y.min()), "mean": float(y.mean()), "min": float(y.min()), "max": float(y.max())}
    level = _num(kw, "trigger", float(y.mean()))
    rising = kw.get("slope", "rise").lower() != "fall"
    tc = _crossings(t, y, level, rising)
    vals["trigger_times"] = [float(x) for x in tc[:20]]
    vals["freq"], vals["period"] = _frequency(t, y)
    rows = [("peak-to-peak", vals["pp"], ""), ("mean", vals["mean"], ""), ("min", vals["min"], ""),
            ("max", vals["max"], ""), ("frequency", vals["freq"], "Hz"), ("period", vals["period"], "s"),
            (f"{'rising' if rising else 'falling'} crossings of {level:g}", len(tc), "")]
    return Reading(name, "scope", vals, _block(name, "scope", rows))


def _spectrum(res, name, pos, kw):
    if len(pos) != 1:
        raise MeterError("spectrum needs one signal, e.g. .meter spectrum SA V(out) f0=50")
    f0 = _num(kw, "f0")
    if not f0:
        raise MeterError("spectrum needs the fundamental, e.g. f0=50")
    hmax = int(_num(kw, "h", 25))
    freqs, amp, _ = res.fft(pos[0], f0, int(_num(kw, "cycles", 1)))
    df = freqs[1] - freqs[0]
    bins = {h: float(amp[int(round(h * f0 / df))]) for h in range(1, hmax + 1) if int(round(h * f0 / df)) < len(amp)}
    fund = bins.get(1, 0.0)
    rel = {h: (100 * a / fund if fund else float("nan")) for h, a in bins.items()}
    thd = _thd(res, pos[0], f0, int(_num(kw, "cycles", 1)), hmax)
    dom = max((h for h in bins if h > 1), key=lambda h: bins[h], default=None)
    rows = [("fundamental", fund, "")] + [(f"h{h} ({h * f0:g} Hz)", rel[h], "%") for h in bins if h > 1 and bins[h] > 0]
    rows.append(("THD", 100 * thd, "%"))
    vals = {"fundamental": fund, "thd": thd, "harmonics_pct": rel, "dominant": dom}
    text = _block(name, "spectrum analyser", rows)
    return Reading(name, "spectrum", vals, text + (f"\n  dominant harmonic: h{dom}" if dom else ""))


def _energy(res, name, pos, kw):
    if len(pos) != 1:
        raise MeterError("energy needs an element name, e.g. .meter energy EN Rload")
    p = res.power(pos[0])
    dur = float(res.t[-1] - res.t[0]) if len(res.t) > 1 else 0.0
    joules = p * dur
    rows = [("mean power", p, "W"), ("duration", dur, "s"), ("energy", joules, "J"), ("energy", joules / 3600, "Wh")]
    return Reading(name, "energy", {"power": p, "J": joules, "Wh": joules / 3600},
                   _block(name, "energy meter", rows))


def _indicator(res, name, pos, kw):
    if len(pos) != 1:
        raise MeterError("indicator needs one signal, e.g. .meter indicator LED V(out) threshold=3")
    y, t = _sig(res, pos[0]), res.t
    th = _num(kw, "threshold", float(np.mean(y)))
    hyst = _num(kw, "hyst", 0.0)
    state, trans, high = (y[0] > th), 0, 0
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.0))
    for k, v in enumerate(y):
        if not state and v > th + hyst:
            state, trans = True, trans + 1
        elif state and v < th - hyst:
            state, trans = False, trans + 1
        if state:
            high += dt[k]
    duty = high / float(np.sum(dt)) if len(t) else float("nan")
    vals = {"on": bool(state), "duty": duty, "transitions": trans, "threshold": th}
    rows = [("state", "ON" if state else "OFF", ""), ("duty cycle", 100 * duty, "%"),
            ("transitions", trans, ""), ("threshold", th, "")]
    return Reading(name, "indicator", vals, _block(name, "indicator", rows))


def _gauge(res, name, pos, kw):
    if len(pos) != 1:
        raise MeterError("gauge needs one signal, e.g. .meter gauge G1 V(out) min=0 max=12")
    y = _sig(res, pos[0])
    lo, hi = _num(kw, "min", 0.0), _num(kw, "max")
    if hi is None or hi == lo:
        raise MeterError("gauge needs max= (different from min=)")
    val = float(np.mean(y[-max(1, len(y) // 20):]))
    pct = 100.0 * (val - lo) / (hi - lo)
    bar = "#" * int(round(max(0.0, min(pct, 100.0)) / 5)) if pct == pct else ""
    rows = [("value (final 5 %)", val, ""), ("scale", pct, "%")]
    return Reading(name, "gauge", {"value": val, "percent": pct},
                   _block(name, "gauge", rows) + f"\n  [{bar:<20}] {lo:g} .. {hi:g}")


def _logger(res, name, pos, kw):
    path = kw.get("file")
    if not path or not pos:
        raise MeterError("logger needs signals and file=, e.g. .meter logger LG V(out) file=out.csv")
    step = max(1, int(_num(kw, "decimate", 1)))
    cols = {p: _sig(res, p)[::step] for p in pos}
    t = res.t[::step]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t"] + pos)
        for k in range(len(t)):
            w.writerow([f"{t[k]:.9g}"] + [f"{cols[p][k]:.9g}" for p in pos])
    return Reading(name, "logger", {"file": path, "samples": len(t)},
                   f"logger {name}\n  {len(t)} samples of {len(pos)} signal(s) written to {path}")


_FACTORIES = {
    "voltmeter": _voltmeter, "ammeter": _ammeter, "wattmeter": _wattmeter, "analyzer": _analyzer,
    "analyser": _analyzer, "scope": _scope, "spectrum": _spectrum, "energy": _energy,
    "indicator": _indicator, "gauge": _gauge, "logger": _logger,
}
KINDS = tuple(sorted(set(_FACTORIES) - {"analyser"}))


def read(res, meter_tokens):
    """Read one instrument.  ``meter_tokens`` is the text after ``.meter``, e.g. ``["voltmeter", "VM", "V(out)"]``
    (a list or a string).  Returns a :class:`Reading`; raises :class:`MeterError` for a bad declaration."""
    tok = meter_tokens.split() if isinstance(meter_tokens, str) else list(meter_tokens)
    if len(tok) < 2:
        raise MeterError("a meter needs a kind and a name, e.g. .meter voltmeter VM V(out)")
    kind, name, rest = tok[0].lower(), tok[1], tok[2:]
    if kind not in _FACTORIES:
        raise MeterError(f"unknown instrument {kind!r}; choose from {', '.join(KINDS)}")
    pos, kw = _split(rest)
    return _FACTORIES[kind](res, name, pos, kw)


def read_all(res, meters):
    """Read every instrument; returns (readings, warnings).  One bad declaration does not stop the others."""
    out, warns = [], []
    for m in meters:
        try:
            out.append(read(res, m))
        except Exception as exc:
            warns.append(f".meter {' '.join(m) if not isinstance(m, str) else m}: {exc}")
    return out, warns


def report(readings):
    return "\n\n".join(r.text for r in readings)
