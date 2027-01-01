"""Text netlist format.

Circuit elements (SPICE-like, first letter = type):

    R<name> n1 n2 value
    L<name> n1 n2 value [ic=..]
    L<name> n1 n2 value isat=.. [lsat=..] [ic=..]   (saturable inductor: L falls from `value` towards lsat above isat)
    C<name> n1 n2 value [ic=..]
    V<name> n+ n- [DC v] [AC mag [phase]] [SIN(offset amp freq [phase]) | SQUARE v1 v2 freq [duty]
                  | STEP t v0 v1 | SIGNAL sig [gain]]
    I<name> n1 n2 (same forms as V)
    D<name> anode cathode [vf=.. ron=.. roff=..]            (ideal switching diode)
    D<name> anode cathode is=.. [n=.. rs=.. bv=.. cj=..]    (Shockley / Zener diode)
    S<name> n1 n2 gate_signal [ron=.. body_diode=1]
    Q<name> c b e NPN|PNP [is=.. bf=.. br=.. vaf=..]       (BJT)
    Q<name> anode cathode gate_signal                       (thyristor)
    M<name> d g s NMOS|PMOS [vto=.. kp=.. w=.. l=.. lambda=..]   (MOSFET)
    M<name> a b ra=.. la=.. ke=.. j=.. [bf=.. tload=..]     (DC motor)
    E<name> o+ o- i+ i- gain                                (VCVS)
    G<name> o+ o- i+ i- gm                                  (VCCS)
    F<name> o+ o- Vctrl gain                                (CCCS)
    H<name> o+ o- Vctrl r                                   (CCVS)
    X<name> OPAMP in+ in- out [gain=.. gbw=.. vmax=.. vmin=.. rout=..]
    T<name> p1 p2 s1 s2 n [lm=.. llk=..]       (transformer, n = Np/Ns)
    K<name> a b c d L1 L2 k                     (coupled inductors)
    G<name> a b c n VLL freq                    (3-phase source, VLL rms)

Control blocks:

    B<anything> TYPE out in1 in2 ... key=value ...

    e.g.  B1 TRIANGLE carrier freq=20k
          B2 CONST vref value=12
          B3 SUM err vref vo signs=+-
          B4 PI d err kp=0.05 ki=200 lo=0 hi=0.95
          B5 COMPARATOR g1 d carrier
          B6 VSENSOR vo out 0
          B7 ISENSOR il L1

Directives:

    .tran dt t_end [method=trap|be] [start=t] [every=n] [init=ic|op]
    .subckt NAME port1 port2 ... [param=default ...]   ...   .ends      (reusable sub-circuit)
    X<name> node1 node2 ... NAME [param=value ...]                    (instance; names become X1.R1, X1.sw ...)
    .losses [devices=S1,D1] [in=Vin] [out=Rload]   (loss and efficiency report after the run)
    .change time target value      (change a component/block value at a simulation time;
    .change time target key=value   e.g. '.change 5m RL 2'  or  '.change 0.3 M1 tload=4')
    .op                            (DC operating point)
    .dc Vsrc start stop step       (DC sweep of an independent source)
    .ac dec|oct|lin n fstart fstop (AC small-signal analysis)
    .plot sig1 sig2,sig3 ...       (comma = overlay in the same subplot)
    .measure mean|rms|max|min|pp|thd signal [f0]
    .meter voltmeter|ammeter|wattmeter|analyzer|scope|spectrum|energy|indicator|gauge|logger NAME ...
    .window duration               (measure over the last `duration` seconds)
    W<name> a b c n [f1 f2] vll= f= p= xs= ra= j= if= rf= lf= tm=    (synchronous generator; PM: psi= and no f1 f2)
    N<name> a b f1 f2 vr= rpm= if= ra= la= rf= lf= j= res= tm=       (DC generator: separate / shunt / series by wiring)
    Y<name> + - [cells=96] [ah=60] [soc=0.2] [r=ohm] [accel=1]      (lithium-ion battery pack; SOC probe soc(Y1))
    O<name> a k [color=red|green|blue|white|amber|uv|ir850|ir940|laser] [wl= vf= if=20m rs= eqe= rth= cth= ta= ith=]   (LED / laser diode; probes popt, lumen, tj, eff)
    Z<name> a k light=<W | signal> [resp= wl= qe= rsh= cj= idark=]   (photodiode / solar cell; probes iph, light)
    A<name> a k c e ctr=1.0 [if=5m vf= vsat= bw=]   (optocoupler: LED a-k, phototransistor c-e)
    P<name> + - voc= isc= vmp= imp= [ns=60] [series=1] [parallel=1] [ki=] [kv=] [g=1000] [t=25] [noct=]
                                                                   (PV panel; g W/m2 and t degC may be a control signal;
                                                                    probes power(P1), irr(P1), tcell(P1))
    B<name> PR out in kp= kr= f0= [fc=1]            (proportional-resonant controller for AC tracking)
    B<name> SOGI alpha beta in f0= [k=1.414]       (quadrature signal generator; beta lags alpha by 90 degrees)
    B<name> QUANT out in bits= [lo=0 hi=1]         (quantiser: digital PWM / ADC resolution)
    B<name> MPPT duty v i [algo=po|inc] [step=] [ts=] [d0=] [lo=] [hi=] [pol=-1]   (maximum-power-point tracker)
    .param name=value              (use {name} anywhere later)
    .end

Lines starting with '*' or '#' are comments; '+' continues the previous line.
"""
import os
import re

import numpy as np

from . import behavioral as beh
from ..controls import blocks as ctl
from ..core.changes import ValueChange
from ..core import devices as dv
from ..core import elements as el
from ..powerelec import machines as mc
from ..photonics import optoelectronics as oe
from ..embedded import comms as ecomms
from ..embedded import fixedpoint as efx
from ..embedded import peripherals as eper
from ..embedded import timing as etim
from ..core import waveforms as wf
from ..core.circuit import Circuit
from ..core.units import parse_value

BLOCK_TYPES = {
    # name: (class, number of outputs, number of inputs or None for variadic)
    "CONST": (ctl.Constant, 1, 0),
    "SINE": (ctl.SineWave, 1, 0),
    "TRIANGLE": (ctl.Triangle, 1, 0),
    "SAWTOOTH": (ctl.Sawtooth, 1, 0),
    "SQUARE": (ctl.SquareWave, 1, 0),
    "STEP": (ctl.StepSignal, 1, 0),
    "RAMP": (ctl.Ramp, 1, 0),
    "GAIN": (ctl.Gain, 1, 1),
    "SUM": (ctl.Sum, 1, None),
    "PRODUCT": (ctl.Product, 1, None),
    "DIVIDE": (ctl.Divide, 1, 2),
    "ABS": (ctl.Abs, 1, 1),
    "LIMITER": (ctl.Limiter, 1, 1),
    "RATELIMIT": (ctl.RateLimiter, 1, 1),
    "COMPARATOR": (ctl.Comparator, 1, 2),
    "AND": (ctl.Logic, 1, None),
    "OR": (ctl.Logic, 1, None),
    "XOR": (ctl.Logic, 1, None),
    "NOT": (ctl.Logic, 1, 1),
    "DEADTIME": (ctl.DeadTime, 2, 1),
    "PWM": (ctl.PWM, 1, 1),
    "INTEGRATOR": (ctl.Integrator, 1, 1),
    "PI": (ctl.PI, 1, 1),
    "PID": (ctl.PID, 1, 1),
    "TF": (ctl.TransferFunction, 1, 1),
    "LOWPASS": (ctl.LowPass, 1, 1),
    "DELAY": (ctl.UnitDelay, 1, 1),
    "ZOH": (ctl.SampleHold, 1, 1),
    "LOOKUP": (ctl.LookupTable, 1, 1),
    "SVPWM": (ctl.SVPWM, 3, 3),
    "MPPT": (ctl.MPPT, 1, 2),
    "PR": (ctl.PR, 1, 1),
    "SOGI": (ctl.SOGI, 2, 1),
    "QUANT": (ctl.Quantizer, 1, 1),
    "PLL": (ctl.PLL, 2, 1),
    "PLL3": (ctl.PLL3, 3, 3),
    "MIN": (ctl.MinMax, 1, None),
    "MAX": (ctl.MinMax, 1, None),
    "SR": (ctl.SRLatch, 1, 2),
    "DEADBAND": (ctl.DeadBand, 1, 1),
    "ONDELAY": (ctl.OnDelay, 1, 1),
    "OFFDELAY": (ctl.OffDelay, 1, 1),
    "ONESHOT": (ctl.OneShot, 1, 1),
    "COUNTER": (ctl.Counter, 1, None),
    "MUX": (ctl.Mux, 1, None),
    "PEAK": (ctl.PeakHold, 1, 1),
    "PCM": (ctl.PeakCurrentMode, 1, 2),
    "EXT": (ctl.External, 1, 0),
    "ADC": (eper.ADC, 1, 1),
    "DAC": (eper.DAC, 1, 1),
    "DPWM": (eper.DigitalPWM, 1, 1),
    "TRIP": (eper.TripZone, 1, 1),
    "WDOG": (eper.Watchdog, 1, 1),
    "LINK": (ecomms.CommLink, 1, 1),
    "DELAYC": (etim.ComputationDelay, 1, 1),
    "FXGAIN": (efx.FixedGain, 1, 1),
    "FXPI": (efx.FixedPI, 1, 1),
    "FXQ": (efx.FixedQuantizer, 1, 1),
    "FXSUM": (efx.FixedSum, 1, None),
    "ABC2DQ": (ctl.ABCtoDQ, 2, 4),
    "DQ2ABC": (ctl.DQtoABC, 3, 3),
    "AVERAGE": (ctl.MovingAverage, 1, 1),
    "RMS": (ctl.RMSMeter, 1, 1),
    "VSENSOR": None,
    "ISENSOR": None,
    "PROBE": None,
}


class Netlist:
    def __init__(self, circuit, tran=None, plots=None, measures=None, analyses=None, warnings=None, losses=None,
                 meters=None, steps=None, source=None, options=None):
        self.circuit = circuit
        self.options = options or {}     # Simulator arguments from '.options'
        self.steps = steps or []         # [(param, [values])] from '.step param NAME ...'
        self.source = source             # (text, title, base_dir) so '.step' can re-parse with new values
        self.meters = meters or []       # token lists from '.meter kind name signals... key=value' (see instruments.py)
        self.losses = losses             # None, or {"devices": [...], "input": [...], "output": [...]} from '.losses'
        self.warnings = warnings or []   # suspicious but legal input (e.g. '1M' = milli)
        self.tran = tran or {}
        self.plots = plots or []
        self.measures = measures or []
        self.analyses = analyses or []   # [("op",), ("dc", src, values), ("ac", freqs)]

    @property
    def sim_opts(self):
        """Simulator arguments from '.options' (reltol, abstol, vntol, gmin, itl4, method)."""
        return dict(self.options)

    def op(self):
        return self.circuit.op(**self.sim_opts)

    def dc(self):
        a = next(a for a in self.analyses if a[0] in ("dc", "dc2"))
        if a[0] == "dc2":
            return self.circuit.dc2(a[1], a[2], a[3], a[4], **self.sim_opts)
        return self.circuit.dc(a[1], a[2], **self.sim_opts)

    def ac(self):
        a = next(a for a in self.analyses if a[0] == "ac")
        return self.circuit.ac(a[1], **self.sim_opts)

    def check(self):
        """Structural circuit checks (:mod:`openpe.core.diagnose`) plus the signals that '.measure', '.plot', '.stop', '.four' and '.tf' name: returns a list of ``Issue``."""
        from ..core.diagnose import Issue
        from ..core.simulator import Simulator
        issues = list(self.circuit.check())
        if any(i.kind == "no-ground" for i in issues):
            return issues
        sim = Simulator(self.circuit, 1e-6, 0.0)
        nodes = set(sim.node_index) | set(el.GROUND_NAMES)
        names = {e.name for e in sim.elements} | {e.name for e in self.circuit.elements}
        used = []
        for m in self.measures:
            if not getattr(m, "is_expression", False):
                used += [(".measure", t) for t in m[1:]]
        for grp in self.plots:
            used += [(".plot", t) for t in ([grp] if isinstance(grp, str) else grp)]
        used += [(".stop", t) for spec in self.tran.get("stop_when", []) for t in spec.replace(">", " ").replace("<", " ").split()]
        used += [(".four", s) for _, s, _ in self.tran.get("_four", [])]
        for a in self.analyses:
            if a[0] in ("tf", "pz", "sens"):
                used.append((f".{a[0]}", f"V({a[1]})"))
        seen = set()
        for where, tok in used:
            mt = re.fullmatch(r"V\(([^,()]+)(?:,([^,()]+))?\)", tok)
            if mt:
                for n in (g for g in mt.groups() if g):
                    if n not in nodes and (where, n) not in seen:
                        seen.add((where, n))
                        issues.append(Issue("unknown-node", f"{where} refers to node {n!r}, which is not in the circuit", (n,)))
            mi = re.fullmatch(r"I\(([^()]+)\)", tok)
            if mi and mi.group(1) not in names and (where, mi.group(1)) not in seen:
                seen.add((where, mi.group(1)))
                issues.append(Issue("unknown-element", f"{where} refers to element {mi.group(1)!r}, which is not in the circuit", (mi.group(1),)))
        return issues

    def _metric(self, words):
        from ..analysis.measures import measure
        w = self.window
        if not self.tran:                                   # operating-point netlist: the metric is the signal itself, e.g. '.mc 200 V(out) R1=1%'
            if len(words) != 1:
                raise ValueError(f"an operating-point {words[0]!r} metric is just a signal such as V(out)")
            return lambda res: float(res[words[0]])
        if len(words) < 2:
            raise ValueError("a transient metric needs a measurement kind, e.g. 'mean V(out)'")

        def metric(res):
            return measure(res.last(w) if w else res, list(words))
        return metric

    def _sim_kwargs(self):
        if not self.tran:
            opts = dict(self.options)
            return lambda c: c.op(**opts)
        kw = dict(self.options)
        kw.update({k: v for k, v in self.tran.items() if not k.startswith("_")})
        return kw

    def mc(self):
        """Monte Carlo of the '.mc' directive: returns :class:`openpe.analysis.tolerance.MonteCarlo`."""
        from ..analysis import tolerance
        a = next(a for a in self.analyses if a[0] == "mc")
        lim = tuple(parse_value(x) for x in a[4]["limits"].split(",")) if "limits" in a[4] else None
        return tolerance.monte_carlo(self.circuit, a[3], self._metric(a[2]), self._sim_kwargs(), n=a[1], seed=int(a[4].get("seed", 1)),
                                     workers=int(a[4].get("workers", 1)), limits=lim)

    def worst(self):
        """Worst-case corners of the '.worst' directive."""
        from ..analysis import tolerance
        a = next(a for a in self.analyses if a[0] == "worst")
        return tolerance.worst_case(self.circuit, a[3], self._metric(a[2]), self._sim_kwargs(), workers=int(a[4].get("workers", 1)))

    def tf(self):
        a = next(a for a in self.analyses if a[0] == "tf")
        return self.circuit.tf(a[1], a[2], **self.sim_opts)

    def pz(self):
        a = next(a for a in self.analyses if a[0] == "pz")
        return self.circuit.pz(a[1], a[2], **self.sim_opts)

    def sp(self):
        a = next(a for a in self.analyses if a[0] == "sp")
        r = self.circuit.sparams(a[1], a[2], z0=a[3], **self.sim_opts)
        if a[4]:
            r.to_touchstone(a[4])
        return r

    def zin(self):
        a = next(a for a in self.analyses if a[0] == "zin")
        return self.circuit.zin(a[1], a[3], n=a[2], **self.sim_opts)

    def stab(self):
        a = next(a for a in self.analyses if a[0] == "stab")
        return self.circuit.loop_gain(a[1], a[2], **self.sim_opts)

    def sens(self):
        a = next(a for a in self.analyses if a[0] == "sens")
        return self.circuit.sens(a[1], **self.sim_opts)

    def noise(self):
        a = next(a for a in self.analyses if a[0] == "noise")
        return self.circuit.noise(a[1], a[3], ref=a[2], source=a[4], **self.sim_opts)

    @property
    def window(self):
        return self.tran.get("_window")

    def run(self, **overrides):
        kw = dict(self.options)
        kw.update({k: v for k, v in self.tran.items() if not k.startswith("_")})        # explicit .tran settings beat .options
        kw.update(overrides)
        return self.circuit.simulate(**kw)


def _step_job(args):
    """One '.step' point in a worker process: re-parse with the parameter values and run the transient."""
    text, title, base, names, combo, overrides = args
    return parse(text, title=title, _overrides=dict(zip(names, combo)), base_dir=base, _nostep=True).run(**overrides)


def _run_steps(self, workers=1, **overrides):
    """Run the transient once per '.step' value -> {value: Results} (several '.step' lines make a Cartesian product with tuple keys).
    ``workers > 1`` runs the points in forked processes (Linux / macOS); the order of the result is that of the steps."""
    if not self.steps:
        return {None: self.run(**overrides)}
    if self.source is None:
        raise ValueError("netlist was not built from text, cannot re-parse for .step")
    import itertools
    text, title, base = self.source
    names = [n for n, _ in self.steps]
    combos = list(itertools.product(*[v for _, v in self.steps]))
    jobs = [(text, title, base, names, combo, overrides) for combo in combos]
    results = None
    if workers and workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        try:
            ctx = mp.get_context("fork")
        except ValueError:                                      # no fork on this platform: run serially
            ctx = None
        if ctx is not None:
            with ctx.Pool(min(int(workers), len(jobs))) as pool:
                results = pool.map(_step_job, jobs)
    if results is None:
        results = [_step_job(j) for j in jobs]
    return {(c[0] if len(c) == 1 else c): r for c, r in zip(combos, results)}


def _step_table(self, workers=1, window=None, **overrides):
    """Run all '.step' points and evaluate every '.measure' on each: returns ``(header, rows)`` with the step value(s) first."""
    from ..analysis.measures import evaluate, label
    runs = self.run_steps(workers=workers, **overrides)
    win = window or self.window
    header = [" x ".join(n for n, _ in self.steps) if self.steps else "run"] + [label(m) for m in self.measures]
    rows = []
    for key, res in runs.items():
        r = res.last(win) if win else res
        rows.append([key] + list(evaluate(r, self.measures).values()))
    return header, rows, runs


Netlist.step_table = _step_table  # type: ignore[attr-defined]
Netlist.run_steps = _run_steps  # type: ignore[attr-defined]


_OPTION_MAP = {"reltol": ("reltol", float), "abstol": ("abstol", float), "vntol": ("vntol", float), "gmin": ("gmin", float), "itl4": ("nr_max", lambda v: int(v))}


def _options(tokens, warnings, lineno):
    """Translate '.options' into Simulator arguments; unknown options are reported once as ignored."""
    out, temp, tnom = {}, None, None
    unknown = []
    for t in tokens:
        if "=" not in t:
            unknown.append(t)
            continue
        k, v = t.split("=", 1)
        k = k.lower()
        if k in _OPTION_MAP:
            name, cast = _OPTION_MAP[k]
            out[name] = cast(parse_value(v))
        elif k == "method":
            m = v.lower()
            if m in ("trap", "trapezoidal"):
                out["method"] = "trap"
            elif m in ("euler", "be", "gear"):
                out["method"] = "be"
                if m == "gear":
                    warnings.append(f"line {lineno}: method=gear is approximated by backward Euler")
            else:
                unknown.append(t)
        elif k == "temp":
            temp = float(parse_value(v))
        elif k == "tnom":
            tnom = float(parse_value(v))
        else:
            unknown.append(t)
    if unknown:
        warnings.append(f"line {lineno}: .options {' '.join(unknown)} is not used by OpenPE and was ignored")
    return out, temp, tnom


def _tolerance_directive(d, tokens):
    """Parse the arguments of '.mc' / '.worst': positional metric words, 'NAME[:attr]=tol' tolerances (a trailing % means percent) and the options seed, workers, limits."""
    words, spec, opts = [], {}, {}
    for t in tokens:
        if "=" in t:
            k, v = t.split("=", 1)
            if k.lower() in ("seed", "workers", "limits"):
                opts[k.lower()] = v
            else:
                spec[k] = float(v[:-1]) / 100.0 if v.endswith("%") else float(parse_value(v))
        else:
            words.append(t)
    if d == ".mc":
        if not words:
            raise ValueError(".mc needs the number of runs: '.mc 100 mean V(out) R1=1%'")
        n, words = int(words[0]), words[1:]
    else:
        n = 0
    if len(words) < 1:
        raise ValueError(f"{d} needs a measurement, e.g. 'mean V(out)'")
    if not spec:
        raise ValueError(f"{d} needs at least one tolerance, e.g. R1=1%")
    return ("mc" if d == ".mc" else "worst", n, words, spec, opts)


def _kv(tokens):
    pos, kw = [], {}
    for t in tokens:
        if "=" in t:
            k, v = t.split("=", 1)
            kw[k.lower()] = v
        else:
            pos.append(t)
    return pos, kw


def _num(v):
    if isinstance(v, str) and v.lower() in ("true", "yes", "on"):
        return 1.0
    if isinstance(v, str) and v.lower() in ("false", "no", "off"):
        return 0.0
    return parse_value(v)


def _numlist(v):
    return [parse_value(x) for x in v.strip("[]()").replace(";", ",").split(",") if x]


def _isnum(t):
    try:
        parse_value(t)
        return True
    except ValueError:
        return False


def _pwl_file(kw, base_dir):
    """``V1 a 0 PWL(file=trace.csv [repeat=1m] [tscale=1e-3] [vscale=1] [tcol=0] [vcol=1])``: a waveform from measured or exported data."""
    path = kw["file"].strip("\"'")
    if base_dir and not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    return wf.PWL.from_csv(path, int(parse_value(kw.get("tcol", "0"))), int(parse_value(kw.get("vcol", "1"))), float(parse_value(kw.get("tscale", "1"))),
                           float(parse_value(kw.get("vscale", "1"))), parse_value(kw["repeat"]) if "repeat" in kw else None)


def _source_value(name, args):
    """Parse a source specification -> dict(value, signal, gain, ac, ac_phase)."""
    if not args:
        raise ValueError(f"{name}: missing source value")
    out = {"value": None, "signal": None, "gain": 1.0, "ac": 0.0, "ac_phase": 0.0, "dc": None}
    # SIN follows SPICE argument order: offset amplitude freq [phase_deg]
    waves = {"SIN": lambda off, amp, f, ph=0.0: wf.Sine(amp, f, ph, off),
             "SQUARE": wf.Square, "STEP": wf.Step, "PULSE": wf.Pulse, "EXP": wf.Exp,
             "PWL": lambda *a: wf.PWL(list(zip(a[0::2], a[1::2])))}
    i = 0
    while i < len(args):
        k = args[i].upper()
        if k == "DC":
            out["dc"] = parse_value(args[i + 1])
            i += 2
        elif k == "AC":
            out["ac"] = parse_value(args[i + 1])
            i += 2
            if i < len(args) and _isnum(args[i]):
                out["ac_phase"] = parse_value(args[i])
                i += 1
        elif k in waves:
            j = i + 1
            while j < len(args) and _isnum(args[j]):
                j += 1
            out["value"] = waves[k](*(parse_value(a) for a in args[i + 1:j]))
            i = j
        elif k == "SIGNAL":
            out["signal"] = args[i + 1]
            i += 2
            if i < len(args) and _isnum(args[i]):
                out["gain"] = parse_value(args[i])
                i += 1
        elif _isnum(args[i]):
            out["value"] = parse_value(args[i])
            i += 1
        else:
            raise ValueError(f"{name}: unexpected source token {args[i]!r}")
    if out["value"] is None:          # only DC given: it is the transient value too
        out["value"] = out["dc"] if out["dc"] is not None else 0.0
        out["dc"] = None
    return out


def _freqs(kind, n, f1, f2):
    kind = kind.lower()
    n, f1, f2 = int(parse_value(n)), parse_value(f1), parse_value(f2)
    if kind == "lin":
        return np.linspace(f1, f2, n)
    per = {"dec": 10.0, "oct": 2.0}[kind]
    count = int(round(n * np.log(f2 / f1) / np.log(per))) + 1
    return np.logspace(np.log10(f1), np.log10(f2), count)


_IGNORED_DIRECTIVES = {".save", ".probe", ".global", ".width", ".print",
                       ".backanno", ".plotwin", ".wave", ".lib_section"}


def _extract_section(text, section):
    """Lines of ``.lib SECTION`` ... ``.endl`` (all of ``text`` without .lib / .endl markers when no section is named)."""
    out, on = [], section is None
    for ln in text.splitlines():
        tk = ln.split()
        low = tk[0].lower() if tk else ""
        if low == ".lib" and len(tk) == 2:
            on = section is not None and tk[1].lower() == section.lower()
            continue
        if low == ".endl":
            on = section is None
            continue
        if on:
            out.append(ln)
    return "\n".join(out)


def _expand_includes(text, base, depth=0):
    """Inline '.include file' / '.lib file' lines (SPICE model libraries)."""
    import os
    out = []
    for ln in text.splitlines():
        tk = ln.split()
        if tk and tk[0].lower() in (".include", ".inc", ".lib") and len(tk) >= 2:
            if depth > 8:
                raise ValueError("include nesting too deep")
            fn = tk[1].strip("\"'")
            path = fn if os.path.isabs(fn) or base is None else os.path.join(base, fn)
            if not os.path.exists(path):
                raise ValueError(f"{tk[0]}: file not found: {fn}")
            with open(path, encoding="utf-8", errors="replace") as f:
                body = f.read()
            if tk[0].lower() == ".lib":
                body = _extract_section(body, tk[2] if len(tk) > 2 else None)
            out.append(_expand_includes(body, os.path.dirname(path), depth + 1))
        else:
            out.append(ln)
    return "\n".join(out)


_MODEL_TYPES = {"d": "D", "npn": "NPN", "pnp": "PNP", "nmos": "NMOS", "pmos": "PMOS", "njf": "NJF", "pjf": "PJF"}
_MODEL_ALIASES = {"cjo": "cj"}               # BJT / MOSFET models: a single linear junction capacitance; diodes keep CJO and get the voltage-dependent model


def _parse_model(tok):
    """'.model NAME TYPE(a=1 b=2)' tokens -> (name, TYPE, {param: value-string})."""
    if len(tok) < 3:
        raise ValueError(".model needs a name and a type")
    rest = " ".join(tok[2:]).replace("(", " ").replace(")", " ").split()
    typ = rest[0].lower()
    if typ not in _MODEL_TYPES:
        raise ValueError(f".model type {rest[0]!r} not supported (D, NPN, PNP, NMOS, PMOS, NJF, PJF)")
    params = {}
    for t in rest[1:]:
        if "=" in t:
            k, v = t.split("=", 1)
            params[k.lower() if typ == "d" else _MODEL_ALIASES.get(k.lower(), k.lower())] = v
    return tok[1].lower(), _MODEL_TYPES[typ], params


def parse(text, title=None, _subckts=None, _overrides=None, _nostep=False, base_dir=None):
    """Parse netlist text into a :class:`Netlist`."""
    source_text = text
    text = _expand_includes(text, base_dir)
    overrides = dict(_overrides or {})
    raw = text.splitlines()
    lines = []
    for ln in raw:
        s = re.split(r";|\s\$\s", ln, maxsplit=1)[0].rstrip()
        if not s.strip() or s.lstrip()[0] in "*#":
            continue
        if s.lstrip().startswith("+") and lines:
            lines[-1] += " " + s.lstrip()[1:]
        else:
            lines.append(s.strip())

    # ---- sub-circuit definitions:  .subckt NAME port1 port2 ... [param=default ...]  ...  .ends
    subckts = dict(_subckts or {})
    outer = []
    i = 0
    while i < len(lines):
        tk = lines[i].split()
        if tk[0].lower() == ".subckt":
            if len(tk) < 2:
                raise ValueError(f"netlist line {i + 1}: .subckt needs a name")
            ports = [t for t in tk[2:] if "=" not in t and t.lower() not in ("params:", "params")]
            defaults = dict(t.split("=", 1) for t in tk[2:] if "=" in t)
            body = []
            i += 1
            while i < len(lines) and lines[i].split()[0].lower() != ".ends":
                body.append(lines[i])
                i += 1
            if i >= len(lines):
                raise ValueError(f".subckt {tk[1]} has no matching .ends")
            subckts[tk[1].lower()] = (tk[1], ports, defaults, body)
        else:
            outer.append(lines[i])
        i += 1
    lines = outer

    # ---- .model cards (SPICE device models) and .step
    warnings = []
    models, steps, rest = {}, [], []
    for ln in lines:
        tk = ln.split()
        if tk[0].lower() == ".model":
            try:
                nm, typ, mp = _parse_model(tk)
                models[nm] = (typ, mp)
            except ValueError as exc:
                warnings.append(f"{exc}: model {tk[1] if len(tk) > 1 else '?'} skipped")
        elif tk[0].lower() == ".temp" and len(tk) > 2:
            steps.append(("temp", [parse_value(x) for x in tk[1:]]))          # '.temp -40 27 125': one run per temperature
        elif tk[0].lower() == ".step":
            a = [x for x in tk[1:] if x.lower() not in ("lin", "dec", "oct")]
            if a and a[0].lower() != "param":                                 # '.step temp list ...', '.step R1 list 1k 2k 3k' or '.step R1 1k 10k 3k': a temperature or a component value
                a = ["param"] + a
            if len(a) < 4 or a[0].lower() != "param":
                raise ValueError(".step supports: .step param NAME start stop step | .step param NAME list v1 v2 ... | .step temp list v1 v2 ... | .step COMPONENT list v1 v2 ...")
            if a[2].lower() == "list":
                vals = [parse_value(x) for x in a[3:]]
            else:
                lo, hi, st = (parse_value(x) for x in a[2:5])
                vals = list(lo + st * np.arange(int(round((hi - lo) / st)) + 1))
            steps.append((a[1], vals))
        else:
            rest.append(ln)
    lines = rest

    params = {}
    losses = None
    c = Circuit(title or "netlist")
    tran, plots, measures, analyses, meters = {}, [], [], [], []
    ic_nodes = {}
    consumed = set()
    temp_c = None
    tnom = 27.0
    sim_opts = {}
    milli = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?M(?!EG)[a-zA-Z]*$")

    numparams, funcs = {}, {}

    def _const(text):
        """Evaluate a constant expression (numbers, .param names, .func functions); ValueError if it needs circuit values."""
        try:
            return parse_value(text)
        except ValueError:
            pass
        ex = beh.Expression(text, numparams, funcs)
        if ex.nodes or ex.currents:
            raise ValueError("depends on circuit values")
        return ex.evaluate(lambda n: 0.0, lambda n: 0.0, 0.0)

    def subst(s):
        def one(m):
            inner = m.group(1).strip()
            if re.fullmatch(r"\w+", inner) and inner in params:
                return params[inner]
            try:
                return repr(_const(inner))
            except ValueError:
                return m.group(0)                       # needs node voltages: left for a behavioural source
        return re.sub(r"\{([^{}]+)\}", one, s)

    for lineno, ln in enumerate(lines, 1):
        ln = subst(ln)
        mb = re.match(r"^([Bb]\S*)\s+(\S+)\s+(\S+)\s+([VvIi])\s*=\s*(.+)$", ln) or \
            re.match(r"^([EeGg]\S*)\s+(\S+)\s+(\S+)\s+()value\s*=\s*(.+)$", ln, re.I)
        if mb:
            nm, na, nb, kd, ex = mb.groups()
            kd = kd.upper() or ("V" if nm[0] in "Ee" else "I")
            try:
                c.add(beh.BehavioralSource(nm, na, nb, ex.strip().strip("{}"), kd, numparams, funcs))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"netlist line {lineno}: {ln!r}: {exc}") from exc
            continue
        if re.search(r"(?i)\bPWL\s*\(\s*file\s*=", ln):                 # PWL(file=...): keep the file options as ordinary key=value tokens
            ln = re.sub(r"(?i)\bPWL\s*\(", "PWL ", ln).replace(")", " ")
        tok = ln.split()
        head = tok[0]
        for t in tok[1:]:
            v = t.split("=", 1)[-1]
            if milli.match(v) and not v.upper().startswith("MEG", len(v.rstrip("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"))):
                warnings.append(f"line {lineno}: '{v}' means {parse_value(v):g} (SPICE: M = milli); "
                                f"write '{v.split('M')[0]}meg' for mega")
        try:
            if head.startswith("."):
                d = head.lower()
                if d == ".param":
                    for t in re.findall(r"(\w+)\s*=\s*(\{[^{}]*\}|\S+)", " ".join(tok[1:])):
                        k, v = t
                        if k in overrides:
                            consumed.add(k)
                            params[k] = repr(overrides[k])
                        else:
                            v = v.strip("{}")
                            try:
                                params[k] = repr(_const(v))
                            except ValueError:
                                params[k] = v
                        try:
                            numparams[k] = parse_value(params[k])
                        except ValueError:
                            pass
                elif d == ".func":
                    fname, fn = beh.make_function(" ".join(tok[1:]), numparams, funcs)
                    funcs[fname] = fn
                elif d in (".options", ".option", ".opt"):
                    # .options reltol=1e-4 abstol=1n vntol=1u gmin=1e-12 itl4=100 method=trap temp=85 tnom=27
                    opts, temp_override, tnom_override = _options(tok[1:], warnings, lineno)
                    sim_opts.update(opts)
                    if temp_override is not None:
                        temp_c = temp_override
                    if tnom_override is not None:
                        tnom = tnom_override
                elif d in _IGNORED_DIRECTIVES:
                    warnings.append(f"line {lineno}: {head} is not used by OpenPE and was ignored")
                elif d == ".tran":
                    pos, kw = _kv(tok[1:])
                    tran["dt"] = parse_value(pos[0])
                    tran["t_end"] = parse_value(pos[1])
                    if "method" in kw:
                        tran["method"] = kw["method"].lower()
                    if "start" in kw:
                        tran["t_record_start"] = parse_value(kw["start"])
                    if "every" in kw:
                        tran["record_every"] = int(parse_value(kw["every"]))
                    if "adaptive" in kw:
                        tran["adaptive"] = bool(_num(kw["adaptive"]))
                    if "lte" in kw:                    # .tran 1u 10m lte=1 [lte_rel=1e-3] [lte_abs=1u]
                        tran["lte"] = bool(_num(kw["lte"]))
                        for key in ("lte_rel", "lte_abs"):
                            if key in kw:
                                tran[key] = _num(kw[key])
                    if "init" in kw:
                        tran["initial"] = kw["init"].lower()   # 'ic' (default) or 'op'

                elif d == ".losses":
                    _, lkw = _kv(tok[1:])
                    losses = {"devices": [x for x in lkw.get("devices", "").split(",") if x],
                              "input": [x for x in lkw.get("in", "").split(",") if x],
                              "output": [x for x in lkw.get("out", "").split(",") if x]}
                elif d == ".change":
                    pos, kw = _kv(tok[1:])
                    if len(pos) < 2 or (len(pos) < 3 and not kw):
                        raise ValueError("expected '.change time target value' or '.change time target key=value'")
                    t_chg, target = parse_value(pos[0]), pos[1]
                    if len(pos) >= 3:
                        c.changes.append(ValueChange(t_chg, target, None, parse_value(pos[2])))
                    for k, v in kw.items():
                        c.changes.append(ValueChange(t_chg, target, k, _num(v)))
                elif d == ".op":
                    analyses.append(("op",))
                elif d == ".dc":
                    start, stop, step = (parse_value(v) for v in tok[2:5])
                    nstep = int(round((stop - start) / step))
                    first = start + step * np.arange(nstep + 1)
                    if len(tok) >= 9:                       # nested sweep: .dc V1 a b s V2 c d s (V1 is the outer variable)
                        s2, e2, d2 = (parse_value(v) for v in tok[6:9])
                        analyses.append(("dc2", tok[1], first, tok[5], s2 + d2 * np.arange(int(round((e2 - s2) / d2)) + 1)))
                    else:
                        analyses.append(("dc", tok[1], first))
                elif d == ".noise":
                    # .noise V(out) [ref] dec 20 10 1meg [source=V1]
                    tk = [t for t in tok[1:] if "=" not in t]
                    kwn = dict(t.split("=", 1) for t in tok[1:] if "=" in t)
                    nodes = tk[0][2:-1].split(",")
                    analyses.append(("noise", nodes[0], nodes[1] if len(nodes) > 1 else "0", _freqs(*tk[1:5]),
                                     kwn.get("source")))
                elif d == ".ac":
                    analyses.append(("ac", _freqs(*tok[1:5])))
                elif d == ".tf":
                    # .tf V(out) V1
                    analyses.append(("tf", tok[1][2:-1].split(",")[0], tok[2]))
                elif d == ".pz":
                    # .pz V(out) V1
                    analyses.append(("pz", tok[1][2:-1].split(",")[0], tok[2]))
                elif d in (".mc", ".worst"):
                    # .mc 100 mean V(out) R1=1% C1=20% [seed=1] [workers=2] [limits=lo,hi]    .worst mean V(out) R1=1% C1=20%
                    analyses.append(_tolerance_directive(d, tok[1:]))
                elif d == ".stop":
                    # .stop V(out) > 15   (end the transient the first step the condition holds; several .stop lines combine with OR)
                    tran.setdefault("stop_when", []).append(" ".join(tok[1:]))
                elif d == ".temp":
                    # .temp 85   (global circuit temperature in degC; nominal 27)
                    temp_c = float(parse_value(tok[1]))
                elif d == ".nodeset":
                    # .nodeset V(q)=5 V(qb)=0   (starting guess of the DC operating point: picks a state of a bistable circuit)
                    for item in tok[1:]:
                        key, val = item.split("=", 1)
                        sim_opts.setdefault("nodeset", {})[key[2:-1] if key.upper().startswith("V(") else key] = parse_value(val)
                elif d == ".ic":
                    # .ic V(n)=1.2 V(m)=0   (initial node voltages for the transient: applied to capacitors from the node to ground)
                    for item in tok[1:]:
                        key, val = item.split("=", 1)
                        ic_nodes[key[2:-1] if key.upper().startswith("V(") else key] = parse_value(val)
                elif d == ".sp":
                    # .sp dec 20 1k 1g [z0=50] P(in) P(out,ref) [file=name.s2p]
                    pos, kwp = _kv([t for t in tok[1:] if not t.upper().startswith("P(")])
                    prts = [tuple(x.strip() for x in t[2:-1].split(",")) if "," in t else t[2:-1] for t in tok[1:] if t.upper().startswith("P(")]
                    if not prts:
                        raise ValueError(".sp needs at least one port, e.g. P(in) P(out)")
                    analyses.append(("sp", prts, _freqs(*pos[:4]), float(parse_value(kwp.get("z0", "50"))), kwp.get("file")))
                elif d == ".zin":
                    # .zin V(p[,n]) dec 20 10 1meg
                    nodes = tok[1][2:-1].split(",")
                    analyses.append(("zin", nodes[0], nodes[1] if len(nodes) > 1 else "0", _freqs(*tok[2:6])))
                elif d == ".stab":
                    # .stab VZ dec 20 10 1meg
                    analyses.append(("stab", tok[1], _freqs(*tok[2:6])))
                elif d == ".sens":
                    # .sens V(out)
                    analyses.append(("sens", tok[1][2:-1].split(",")[0]))
                elif d == ".plot":
                    plots.extend([_split_overlay(g) for g in tok[1:]])
                elif d == ".four":
                    # .four 1k V(out) [harmonics]
                    tran.setdefault("_four", []).append((parse_value(tok[1]), tok[2], int(tok[3]) if len(tok) > 3 else 9))
                elif d == ".window":
                    tran["_window"] = parse_value(tok[1])
                elif d in (".measure", ".meas"):
                    # .measure mean V(out)  |  .measure pout = mean P(RL)  |  .measure eff = pout / pin
                    from ..analysis.measures import NamedMeasure
                    if len(tok) >= 4 and tok[2] == "=":
                        measures.append(NamedMeasure(tok[1], tok[3:]))
                    elif len(tok) >= 2 and "=" in tok[1] and not tok[1].startswith("="):
                        nm_, first = tok[1].split("=", 1)
                        measures.append(NamedMeasure(nm_, ([first] if first else []) + tok[2:]))
                    else:
                        measures.append(tok[1:])
                elif d == ".meter":
                    meters.append(tok[1:])
                elif d == ".title":
                    c.title = " ".join(tok[1:])
                elif d == ".end":
                    break
                else:
                    raise ValueError(f"unknown directive {head}")
                continue

            kind = head[0].upper()
            pos, kw = _kv(tok[1:])
            # SPICE model reference: D name a k MODEL | Q name c b e MODEL | M name d g s [b] MODEL
            mi = {"D": 2, "Q": 3, "M": len(pos) - 1, "J": 3}.get(kind)
            if mi is not None and mi >= 2 and mi < len(pos) and pos[mi].lower() in models:
                mtyp, mparams = models[pos[mi].lower()]
                pos = pos[:mi] + ([mtyp] if kind != "D" else []) + pos[mi + 1:]
                if kind == "M" and len(pos) == 5:      # drop bulk node
                    pos = pos[:3] + pos[4:]
                keep = {"D": ("is", "n", "rs", "bv", "ibv", "cj", "tt", "cjo", "vj", "m", "fc"),
                        "Q": ("is", "bf", "br", "vaf", "tf", "tr", "cje", "cjc", "vje", "mje", "vjc", "mjc", "fc"),
                        "M": ("vto", "kp", "w", "l", "lam", "lambda", "nsub"),
                        "J": ("vto", "beta", "lam", "lambda", "is")}[kind]
                kw = {**{k: v for k, v in mparams.items() if k in keep}, **kw}
            elif kind == "M" and len(pos) == 5 and pos[4].upper() in ("NMOS", "PMOS"):
                pos = pos[:3] + pos[4:]
            if head.upper().startswith("RLY"):       # relay: RLY1 c1 c2 a b rcoil=100 lcoil=50m ipull=40m idrop=20m ron=10m
                names = {"ipull": "i_pull", "idrop": "i_drop"}
                c.add(dv.Relay(head, pos[0], pos[1], pos[2], pos[3], **{names.get(k, k): _num(v) for k, v in kw.items()}))
            elif kind == "R":
                c.add(el.Resistor(head, pos[0], pos[1], parse_value(pos[2]), tc1=_num(kw.get("tc1", 0)), tc2=_num(kw.get("tc2", 0))))
            elif kind == "L" and "isat" in kw:
                c.add(dv.SaturableInductor(head, pos[0], pos[1], parse_value(pos[2]), _num(kw["isat"]),
                                           lsat=_num(kw["lsat"]) if "lsat" in kw else None, ic=_num(kw.get("ic", 0))))
            elif kind == "L" and ({"dcr", "cp", "rp"} & set(kw)):       # L1 a b 10u dcr=10m cp=5p rp=20k
                c.add(dv.RealInductor(head, pos[0], pos[1], parse_value(pos[2]), dcr=_num(kw.get("dcr", 0)), cp=_num(kw.get("cp", 0)), rp=_num(kw.get("rp", 0)), ic=_num(kw.get("ic", 0))))
            elif kind == "L":
                c.add(el.Inductor(head, pos[0], pos[1], parse_value(pos[2]), _num(kw.get("ic", 0))))
            elif head.upper().startswith("CV"):      # voltage-dependent capacitor: CV1 a b c0=1n vj=3 m=0.5 [fc=0.5]
                c.add(dv.VarCap(head, pos[0], pos[1], **{k: _num(v) for k, v in kw.items()}))
            elif kind == "C" and ({"esr", "esl", "rleak"} & set(kw)):   # C1 a b 100u esr=20m esl=5n rleak=1meg
                c.add(dv.RealCapacitor(head, pos[0], pos[1], parse_value(pos[2]), esr=_num(kw.get("esr", 0)), esl=_num(kw.get("esl", 0)), rleak=_num(kw.get("rleak", 0)), ic=_num(kw.get("ic", 0))))
            elif kind == "C":
                c.add(el.Capacitor(head, pos[0], pos[1], parse_value(pos[2]), _num(kw.get("ic", 0))))
            elif kind in "VI":
                if "file" in kw and [p_.upper() for p_ in pos[2:3]] == ["PWL"]:
                    spec = {"value": _pwl_file(kw, base_dir), "signal": None, "gain": 1.0, "ac": _num(kw.get("ac", 0)), "ac_phase": 0.0, "dc": None}
                else:
                    spec = _source_value(head, re.sub(r"[()]", " ", " ".join(pos[2:])).split())
                cls = el.VoltageSource if kind == "V" else el.CurrentSource
                c.add(cls(head, pos[0], pos[1], spec.pop("value"), **spec))
            elif kind == "D":
                opts = {k: _num(v) for k, v in kw.items()}
                if set(opts) & {"is", "n", "rs", "bv", "ibv", "cj", "tt", "cjo", "vj", "m", "fc"}:
                    if "is" in opts:
                        opts["is_"] = opts.pop("is")
                    c.add(dv.PNDiode(head, pos[0], pos[1], **opts))
                else:
                    c.add(el.Diode(head, pos[0], pos[1], **opts))
            elif kind == "J":                       # junction FET: J1 d g s NJF [vto= beta= lam= is=]  (a .model NJF/PJF supplies the parameters)
                if len(pos) < 4 or pos[3].upper() not in ("NJF", "PJF"):
                    raise ValueError("a JFET line is 'J<name> drain gate source NJF|PJF [vto= beta= lam= is=]' or refers to a .model of type NJF / PJF")
                opts = {k: _num(v) for k, v in kw.items()}
                if "lambda" in opts:
                    opts["lam"] = opts.pop("lambda")
                if "is" in opts:
                    opts["is_"] = opts.pop("is")
                c.add(dv.JFET(head, pos[0], pos[1], pos[2], pos[3], **opts))
            elif head.upper().startswith("MOV"):     # varistor: MOV1 a b vref=300 iref=1m alpha=30
                c.add(dv.Varistor(head, pos[0], pos[1], **{k: _num(v) for k, v in kw.items()}))
            elif head.upper().startswith("NTC") or head.upper().startswith("PTC"):   # NTC1 a b r25=10k b=3950 [temp=]
                opts = {k: _num(v) for k, v in kw.items()}
                if head.upper().startswith("PTC") and "b" in opts:
                    opts["b"] = -abs(opts["b"])
                c.add(dv.Thermistor(head, pos[0], pos[1], **opts))
            elif kind == "E":
                c.add(dv.VCVS(head, *pos[:4], parse_value(pos[4])))
            elif kind == "G" and len(pos) == 5:
                c.add(dv.VCCS(head, *pos[:4], parse_value(pos[4])))
            elif kind == "F":
                c.add(dv.CCCS(head, pos[0], pos[1], pos[2], parse_value(pos[3])))
            elif kind == "H":
                c.add(dv.CCVS(head, pos[0], pos[1], pos[2], parse_value(pos[3])))
            elif kind == "X" and pos and pos[-1].lower() in subckts:
                sname, ports, defaults, body = subckts[pos[-1].lower()]
                nodes = pos[:-1]
                if len(nodes) != len(ports):
                    raise ValueError(f"subcircuit {sname} has {len(ports)} port(s) ({', '.join(ports)}) "
                                     f"but {len(nodes)} node(s) were given")
                vals = dict(defaults)
                lower = {k.lower(): k for k in defaults}
                for k, v in kw.items():
                    if k not in lower:
                        raise ValueError(f"subcircuit {sname} has no parameter {k!r}"
                                         + (f" (parameters: {', '.join(defaults)})" if defaults else ""))
                    vals[lower[k]] = v
                head_params = {**params, **vals}
                sub_text = ".param " + " ".join(f"{k}={v}" for k, v in head_params.items()) + "\n" + "\n".join(body) \
                    if head_params else "\n".join(body)
                sub = parse(sub_text, title=head, _subckts=subckts)
                c.subcircuit(head, sub.circuit, dict(zip(ports, nodes)))
                warnings.extend(f"{head}: {w}" for w in sub.warnings)
            elif kind == "X":
                if pos[0].upper() != "OPAMP":
                    raise ValueError("'X<name> OPAMP in+ in- out ...' is the built-in op-amp; for a sub-circuit "
                                     "write 'X<name> node1 node2 ... SUBCKT_NAME' with a matching .subckt definition")
                c.add(dv.OpAmp(head, pos[1], pos[2], pos[3], **{k: _num(v) for k, v in kw.items()}))
            elif kind == "Q" and len(pos) >= 4 and pos[3].upper() in ("NPN", "PNP"):
                opts = {k: _num(v) for k, v in kw.items()}
                if "is" in opts:
                    opts["is_"] = opts.pop("is")
                c.add(dv.BJT(head, pos[0], pos[1], pos[2], pos[3], **opts))
            elif kind == "M" and len(pos) >= 4 and pos[3].upper() in ("NMOS", "PMOS"):
                opts = {k: _num(v) for k, v in kw.items()}
                if "lambda" in opts:
                    opts["lam"] = opts.pop("lambda")
                c.add(dv.MOSFET(head, pos[0], pos[1], pos[2], pos[3], **opts))
            elif kind == "S":
                opts = {k: _num(v) for k, v in kw.items()}
                if "body_diode" in opts:
                    opts["body_diode"] = bool(opts["body_diode"])
                c.add(el.Switch(head, pos[0], pos[1], pos[2], **opts))
            elif kind == "Q":
                c.add(el.Thyristor(head, pos[0], pos[1], pos[2], **{k: _num(v) for k, v in kw.items()}))
            elif head.upper().startswith("TL"):     # lossless transmission line: TL1 p1 p2 z0=50 td=5n  (a plain 'T' is the transformer)
                c.add(dv.TransmissionLine(head, pos[0], pos[1], **{k: _num(v) for k, v in kw.items()}))
            elif head.upper().startswith("T3"):     # three-phase bank: T31 a b c a2 b2 c2 group=Dyn11 vll1=11k vll2=400 [n=] [n1=0 n2=0] [lm= llk= rp= rs= isat= lsat= rc=]
                opts = {k: (v if k in ("group", "n1", "n2") else _num(v)) for k, v in kw.items()}
                c.add(el.ThreePhaseTransformer(head, *pos[:6], **opts))
            elif head.upper().startswith("TM"):     # multi-winding: TM1 p1 p2 w1=a,b,n[,rs,llk] w2=c,d,n lm= llk= rp= isat= lsat= rc=
                wins = []
                for key in sorted((k for k in kw if re.fullmatch(r"w\d+", k)), key=lambda s: int(s[1:])):
                    parts = kw[key].split(",")
                    wins.append((parts[0], parts[1], parse_value(parts[2])) + tuple(parse_value(x) for x in parts[3:]))
                c.add(el.MultiWindingTransformer(head, pos[0], pos[1], wins, **{k: _num(v) for k, v in kw.items() if k in ("lm", "llk", "rp", "isat", "lsat", "rc")}))
            elif kind == "T":
                c.add(el.Transformer(head, *pos[:4], parse_value(pos[4]), **{k: _num(v) for k, v in kw.items()}))
            elif kind == "K":
                c.add(el.CoupledInductors(head, *pos[:4], *(parse_value(p) for p in pos[4:7])))
            elif kind == "M":
                opts = {k: (v if k == "tload" and not re.match(r"^[-+.\d]", v) else _num(v))
                        for k, v in kw.items()}
                if "tload" in opts:
                    opts["t_load"] = opts.pop("tload")
                c.add(el.DCMotor(head, pos[0], pos[1], **opts))
            elif kind == "W":                       # synchronous generator: W a b c n [f1 f2] vll= f= p= xs= ra= j= if= rf= lf= tm=
                names = {"vll": "rated_vll", "f": "freq", "p": "pole_pairs", "if": "if_rated", "b": "bf", "tm": "t_mech",
                         "isat": "if_sat"}
                opts = {names.get(k, k): (v if k == "tm" and not re.match(r"^[-+.\d]", v) else _num(v)) for k, v in kw.items()}
                if len(pos) not in (4, 6):
                    raise ValueError("a generator needs nodes a b c n and, for a wound field, f1 f2")
                c.add(mc.SynchronousGenerator(head, *pos, **opts))
            elif kind == "U":                       # induction motor: U name a b c n rs= rr= lls= llr= lm= p= j= tl=
                names = {"p": "pole_pairs", "tl": "t_load"}
                opts = {names.get(k, k): (v if k == "tl" and not re.match(r"^[-+.\d]", v) else _num(v)) for k, v in kw.items()}
                c.add(mc.InductionMotor(head, *pos[:4], **opts))
            elif kind == "N":                       # DC generator: N a b f1 f2 vr= rpm= if= ra= la= rf= lf= j= tm=
                names = {"vr": "v_rated", "rpm": "rpm_rated", "if": "if_rated", "b": "bf", "tm": "t_mech", "isat": "if_sat",
                         "res": "residual"}
                opts = {names.get(k, k): (v if k == "tm" and not re.match(r"^[-+.\d]", v) else _num(v)) for k, v in kw.items()}
                c.add(mc.DCGenerator(head, pos[0], pos[1], pos[2], pos[3], **opts))
            elif kind == "Y":                       # battery pack: Y name + - cells= ah= soc= r= accel=
                opts = {k: _num(v) for k, v in kw.items()}
                names = {"ah": "capacity_ah", "soc": "soc0", "r": "r_int"}
                c.add(el.Battery(head, pos[0], pos[1], **{names.get(k, k): v for k, v in opts.items()}))
            elif kind == "P":                       # PV panel: P name + - voc= isc= vmp= imp= cells= series= parallel= ki= kv= g= t= noct=
                opts = {}
                for k, v in kw.items():
                    opts[k] = v if (k in ("g", "t") and not re.match(r"^[-+.\d]", v)) else _num(v)
                if "ns" in opts:
                    opts["cells"] = opts.pop("ns")
                c.add(dv.SolarPanel(head, pos[0], pos[1], **opts))
            elif kind == "O":                       # LED / laser: O name a k color=red [wl= vf= if= n= rs= eqe= droop= cj= rth= cth= ta= ith= eta_s= lm=]
                names = {"if": "if_ref", "droop": "i_droop", "lm": "lm_per_w", "tcvf": "tc_vf", "tceqe": "tc_eqe"}
                opts = {names.get(k, k): (v if k == "color" else _num(v)) for k, v in kw.items()}
                c.add(oe.LED(head, pos[0], pos[1], **opts))
            elif kind == "Z":                       # photodiode / solar cell: Z name a k light=<W | signal> [resp= wl= qe= m= is= n= rs= rsh= cj= idark=]
                names = {"is": "is_"}
                opts = {names.get(k, k): (v if k == "light" and not re.match(r"^[-+.\d]", v) else _num(v)) for k, v in kw.items()}
                c.add(oe.Photodiode(head, pos[0], pos[1], **opts))
            elif kind == "A":                       # optocoupler: A name a k c e ctr= [if= vf= n= vsat= va= iceo= bw= ipeak=]
                names = {"if": "if_ref", "ipeak": "i_peak"}
                opts = {names.get(k, k): _num(v) for k, v in kw.items()}
                c.add(oe.Optocoupler(head, *pos[:4], **opts))
            elif kind == "G":
                c.add(el.ThreePhaseSource(head, *pos[:4], parse_value(pos[4]), parse_value(pos[5]),
                                          *(parse_value(p) for p in pos[6:7])))
            elif kind == "B":
                blk = _parse_block(pos, kw)
                blk.netname = head
                c.add(blk)
            else:
                raise ValueError(f"unknown element type {head!r}")
        except (IndexError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"netlist line {lineno}: {ln!r}: {exc}") from exc
    for k_, v_ in overrides.items():            # '.step R1 list 1k 2k': a step name that is not a .param is a component (or control block) whose value is replaced
        if k_ != "temp" and k_ not in consumed:
            try:
                c.set_value(k_, float(v_))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f".step {k_}: there is no .param and no component or block with that name ({exc})") from exc
    if "temp" in overrides:                      # the value of a '.step temp' / multi-value '.temp' point wins over a plain '.temp'
        temp_c = float(overrides["temp"])
    if temp_c is not None:
        c.set_temperature(temp_c, tnom)
    for e in c.elements:                       # '.ic V(n)=v': capacitors between the node and ground start charged to v
        if type(e).__name__ == "Capacitor":
            a, b = e.nodes
            if a in ic_nodes and b in ("0", "gnd", "GND"):
                e.ic = ic_nodes[a]
            elif b in ic_nodes and a in ("0", "gnd", "GND"):
                e.ic = -ic_nodes[b]
    for node in ic_nodes:
        if not any(type(e).__name__ == "Capacitor" and node in e.nodes and ("0" in e.nodes or "gnd" in e.nodes) for e in c.elements):
            warnings.append(f".ic V({node}): no capacitor from {node} to ground, the initial condition is ignored")
    return Netlist(c, tran, plots, measures, analyses, warnings, losses, meters=meters, options=sim_opts,
                   steps=[] if _nostep else steps, source=(source_text, title, base_dir))


def _split_overlay(group):
    """Split 'V(out),I(L1)' on commas that are not inside parentheses."""
    parts, depth, cur = [], 0, ""
    for ch in group:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p for p in parts if p]


def _parse_block(pos, kw):
    btype = pos[0].upper()
    args = pos[1:]
    if btype not in BLOCK_TYPES:
        raise ValueError(f"unknown block type {btype}; known: {', '.join(BLOCK_TYPES)}")
    gain = _num(kw.pop("gain", 1))
    if btype == "VSENSOR":
        return ctl.VoltageSensor(args[0], args[1], args[2] if len(args) > 2 else "0", gain=gain)
    if btype == "ISENSOR":
        return ctl.CurrentSensor(args[0], args[1], gain=gain)
    if btype == "PROBE":
        return ctl.ProbeSensor(args[0], args[1], gain=gain)
    if gain != 1:
        kw["gain"] = str(gain)
    cls, n_out, n_in = BLOCK_TYPES[btype]
    outs, ins = args[:n_out], args[n_out:]
    if n_in is not None and len(ins) != n_in:
        raise ValueError(f"{btype} expects {n_in} input(s), got {len(ins)}")
    params = {}
    for k, v in kw.items():
        if k in ("num", "den", "xs", "ys"):
            params[k] = _numlist(v)
        elif k in ("signs", "carrier", "op", "algo"):
            params[k] = v
        elif k in ("out_comp", "mode", "update", "reset"):
            params[k] = v
        elif k in ("ib", "fb"):
            params[k] = int(parse_value(v))
        else:
            params[k] = _num(v)
    if btype.startswith("FX"):                      # fixed-point blocks take the Q-format as ib= (integer bits) and fb= (fractional bits)
        ib, fb = params.pop("ib", 0), params.pop("fb", 15)
        params["q"] = efx.QFormat(ib, fb)
        if btype == "FXSUM":
            return cls(outs[0], ins, **params)
    if btype in ("AND", "OR", "XOR", "NOT"):
        return cls(outs[0], ins, btype.lower())
    if btype in ("MIN", "MAX"):
        return cls(outs[0], ins, btype.lower())
    if btype == "PLL":
        return cls(outs[0], outs[1], ins[0], **params)
    if btype == "PLL3":
        return cls(outs[0], outs[1], outs[2], ins[0], ins[1], ins[2], **params)
    if btype == "SR":
        return cls(outs[0], ins[0], ins[1], **params)
    if btype == "COUNTER":
        return cls(outs[0], ins[0], ins[1] if len(ins) > 1 else None, **params)
    if btype == "MUX":
        return cls(outs[0], ins[0], ins[1:], **params)
    if btype in ("SUM", "PRODUCT"):
        return cls(outs[0], ins, **params)
    if btype == "SVPWM":
        return cls(outs[0], outs[1], outs[2], ins[0], ins[1], ins[2], **params)
    if btype == "ABC2DQ":
        return cls(outs[0], outs[1], *ins, **params)
    if btype == "DQ2ABC":
        return cls(outs[0], outs[1], outs[2], *ins, **params)
    if btype in ("DEADTIME", "SOGI"):
        return cls(outs[0], outs[1], ins[0], **params)
    if btype in ("COMPARATOR", "MPPT", "PCM"):
        return cls(outs[0], ins[0], ins[1], **params)
    if btype == "DIVIDE":
        return cls(outs[0], ins[0], ins[1], **params)
    if n_in == 0:
        return cls(outs[0], **params)
    return cls(outs[0], ins[0], **params)


def load(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    import os
    return parse(text, title=os.path.splitext(os.path.basename(path))[0], base_dir=os.path.dirname(os.path.abspath(path)))
