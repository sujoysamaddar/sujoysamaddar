"""Text file format for power systems (``.psys``) and a runner for the studies it lists.

    # a comment
    system name=Plant base_mva=100 freq=60
    bus MV kv=13.8
    bus LV kv=0.48
    utility U1 bus=MV mva_sc=500 xr=10
    transformer T1 from=MV to=LV mva=2.5 z_pct=5.75 xr=6 conn=D,YG
    load L1 bus=LV mw=1.8 mvar=1.1
    pv PV1 bus=LV mw=0.9 pf=0.98 mva=1.0 fault_pu=1.2 harmonics=1     # PV plant behind inverters
    relay R1 pickup=120 tms=0.3 curve=IEC-NI
    analysis loadflow
    analysis shortcircuit
    analysis arcflash bus=LV equipment=switchgear relay=R1 device_kv=13.8

One element per line: ``keyword name key=value ...``; numbers accept SPICE suffixes (2.5k, 4u, 13.8k).
"""
import os
import shlex
from dataclasses import dataclass, field

from ..core.units import parse_value
from .arcflash import arc_flash_study, study_report
from .harmonics import frequency_scan, harmonic_analysis
from .loadflow import load_flow
from .motorstart import motor_start_dynamic, motor_start_static
from .protection import CurvePoints, OvercurrentRelay
from .shortcircuit import ShortCircuit
from .stability import Fault, TransientStability
from .system import PowerSystem, PowerSystemError

ELEMENTS = ("bus", "utility", "line", "transformer", "generator", "pv", "load", "motor", "shunt", "filter", "harmonic")


@dataclass
class PowerCase:
    system: PowerSystem
    analyses: list = field(default_factory=list)      # [(kind, {param: value})]
    relays: dict = field(default_factory=dict)
    meters: list = field(default_factory=list)        # [(name, {line=, fault=})]
    title: str = ""


def _val(v):
    try:
        return parse_value(v)
    except ValueError:
        return v


def _kv(tokens, lineno):
    out = {}
    for t in tokens:
        if "=" not in t:
            raise PowerSystemError(f"line {lineno}: expected key=value, got {t!r}")
        k, v = t.split("=", 1)
        out[k.lower()] = v
    return out


def _num(kw, key, default=None, required=False, lineno=0):
    if key not in kw:
        if required:
            raise PowerSystemError(f"line {lineno}: missing {key}=")
        return default
    try:
        return parse_value(kw[key])
    except ValueError:
        raise PowerSystemError(f"line {lineno}: {key}={kw[key]!r} is not a number") from None


def looks_like_psys(text):
    """True if ``text`` looks like a power-system file rather than a circuit netlist."""
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s[0] in "#*;":
            continue
        return s.split()[0].lower() in ELEMENTS + ("system", "analysis", "relay")
    return False


def parse_psys(text, title=""):
    ps = PowerSystem(title or "system")
    case = PowerCase(ps, title=title)
    for lineno, raw in enumerate(text.splitlines(), 1):
        s = raw.split("#", 1)[0].strip()
        if not s or s[0] in "*;":
            continue
        try:
            tok = shlex.split(s)
        except ValueError as exc:
            raise PowerSystemError(f"line {lineno}: {exc}") from exc
        kind = tok[0].lower()
        try:
            _apply(case, kind, tok[1:], lineno)
        except PowerSystemError:
            raise
        except (KeyError, ValueError, TypeError) as exc:
            raise PowerSystemError(f"line {lineno}: {raw.strip()!r}: {exc}") from exc
    return case


def _apply(case, kind, tok, lineno):
    ps = case.system
    if kind == "system":
        kw = _kv(tok, lineno)
        ps.name = kw.get("name", ps.name)
        ps.base_mva = _num(kw, "base_mva", ps.base_mva)
        ps.freq = _num(kw, "freq", ps.freq)
        return
    if kind == "analysis":
        case.analyses.append((tok[0].lower(), _kv(tok[1:], lineno)))
        return
    if kind == "meter":
        if not tok:
            raise PowerSystemError(f"line {lineno}: meter needs a name, e.g. meter AM1 line=FEED")
        kw = _kv(tok[1:], lineno)
        if "line" not in kw:
            raise PowerSystemError(f"line {lineno}: meter {tok[0]} needs line=<line or transformer name>")
        case.meters.append((tok[0], kw))
        return
    if kind not in ELEMENTS + ("relay",):
        raise PowerSystemError(f"line {lineno}: unknown keyword {kind!r}")
    if not tok:
        raise PowerSystemError(f"line {lineno}: {kind} needs a name")
    name, kw = tok[0], _kv(tok[1:], lineno)
    n = lambda key, default=None, req=False: _num(kw, key, default, req, lineno)      # noqa: E731
    if kind == "bus":
        ps.add_bus(name, n("kv", req=True), kw.get("type", "pq").lower(), n("vm", 1.0), n("va", 0.0), n("x"), n("y"))
    elif kind == "utility":
        ps.add_utility(name, kw["bus"], n("mva_sc", req=True), n("xr", 10.0), n("x0_ratio", 1.0), n("vset", 1.0))
    elif kind == "line":
        ps.add_line(name, kw["from"], kw["to"], n("r", req=True), n("x", req=True), n("b", 0.0), kw.get("unit", "pu"),
                    n("length", 1.0), n("r0"), n("x0"), n("rating_a"), n("rating_mva"))
    elif kind == "transformer":
        conn = tuple(c.upper() for c in kw.get("conn", "D,YG").split(","))
        ps.add_transformer(name, kw["from"], kw["to"], n("mva", req=True), n("z_pct", req=True), n("xr", 10.0),
                           n("kv_from"), n("kv_to"), n("tap", 1.0), n("shift", 0.0), conn, n("zn_from", 0.0), n("zn_to", 0.0))
    elif kind == "generator":
        ps.add_generator(name, kw["bus"], n("mw", req=True), n("mvar", 0.0), n("vset"), n("mva"), n("xd2", 0.2), n("xd1"),
                         n("x2"), n("x0", 0.05), n("ra", 0.0), n("H", 3.0), n("D", 0.0), n("qmin"), n("qmax"),
                         n("zn_ohm", 0.0), kw.get("grounded", "1") not in ("0", "false", "no"),
                         kw.get("slack", "0") in ("1", "true", "yes"))
    elif kind == "pv":                                      # PV plant behind inverters: pv NAME bus=B mw= [mvar= | pf=] [mva=] [fault_pu=1.2] [harmonics=1]
        ps.add_pv(name, kw["bus"], n("mw", req=True), n("mvar", 0.0), n("pf"), n("mva"), n("fault_pu", 1.2),
                  kw.get("harmonics", "0") in ("1", "true", "yes"))
    elif kind == "load":
        ph = tuple(float(x) for x in kw["phases"].split(",")) if "phases" in kw else None
        ps.add_load(name, kw["bus"], n("mw", req=True), n("mvar"), n("pf"), n("zfrac", 0.0), phases=ph)
    elif kind == "motor":
        ps.add_motor(name, kw["bus"], n("kw"), n("hp"), n("pf", 0.88), n("eff", 0.94), n("lrc", 6.0), n("pf_start", 0.2),
                     n("h", 0.5), n("load_h", 0.5))
    elif kind == "shunt":
        ps.add_shunt(name, kw["bus"], n("mvar", req=True))
    elif kind == "filter":
        ps.add_filter(name, kw["bus"], n("mvar", req=True), n("tuned_h", req=True), n("q"))
    elif kind == "harmonic":
        spec = {int(k): float(v) for k, v in (p.split(":") for p in kw["spectrum"].split(","))}
        ps.add_harmonic_source(name, kw["bus"], n("mva", req=True), spec)
    elif kind == "relay":
        if "points" in kw:                                  # points=100:1000,300:10 -> (A:s) pairs
            case.relays[name] = CurvePoints(name, [tuple(float(x) for x in p.split(":")) for p in kw["points"].split(",")])
        else:
            case.relays[name] = OvercurrentRelay(name, n("pickup", req=True), n("tms", 1.0), kw.get("curve", "IEC-NI"),
                                                 n("inst_pickup"), n("inst_delay", 0.02), n("delay", 0.5))


def load_psys(path):
    with open(path, encoding="utf-8") as fh:
        return parse_psys(fh.read(), os.path.splitext(os.path.basename(path))[0])


def run_case(case, only=None):
    """Run the case's ``analysis`` lines (or the kinds in ``only``); returns (text report, {kind: result object})."""
    ps = case.system
    wanted = [(k, kw) for k, kw in case.analyses if not only or k in only] or \
             [(k, {}) for k in (only or ("loadflow", "shortcircuit"))]
    text, results = [], {}
    for kind, kw in wanted:
        num = lambda key, d=None: parse_value(kw[key]) if key in kw else d          # noqa: E731
        if kind == "loadflow":
            r = load_flow(ps, method=kw.get("method", "newton"), source_impedance=kw.get("source_impedance", "0") in ("1", "true"))
            results["loadflow"] = r
            text.append(r.to_text())
        elif kind == "shortcircuit":
            sc = ShortCircuit(ps, num("v_prefault", 1.0))
            results["shortcircuit"] = sc
            text.append(sc.report())
        elif kind == "arcflash":
            sc = results.get("shortcircuit") or ShortCircuit(ps)
            spec = {k: kw[k] for k in ("equipment",) if k in kw}
            for k in ("gap_mm", "working_distance_mm", "time", "device_kv"):
                if k in kw:
                    spec[k] = parse_value(kw[k])
            if "grounded" in kw:
                spec["grounded"] = kw["grounded"] not in ("0", "false", "no")
            if "relay" in kw:
                if kw["relay"] not in case.relays:
                    raise PowerSystemError(f"analysis arcflash: unknown relay {kw['relay']!r}")
                spec["device"] = case.relays[kw["relay"]]
            buses = kw["bus"].split(",") if "bus" in kw else list(ps.buses)
            res = arc_flash_study(ps, {b: dict(spec) for b in buses}, sc)
            results["arcflash"] = res
            text.append(study_report(res))
        elif kind == "motorstart":
            mname = kw.get("motor") or next(iter(ps.motors), None)
            if not mname:
                raise PowerSystemError("analysis motorstart: the system has no motors")
            st = motor_start_static(ps, mname, v_min=num("v_min", 0.8))
            dy = motor_start_dynamic(ps, mname)
            results["motorstart"] = (st, dy)
            text.append(st.to_text() + "\n" + dy.to_text())
        elif kind == "harmonics":
            r = harmonic_analysis(ps)
            results["harmonics"] = r
            text.append(r.to_text())
            for b in {s.bus for s in ps.harmonic_sources.values()}:
                sc_ = frequency_scan(ps, b, h_max=50)
                text.append(f"resonances at {b}: parallel h = {', '.join(f'{h:.1f}' for h in sc_.parallel_resonances) or '-'}; "
                            f"series h = {', '.join(f'{h:.1f}' for h in sc_.series_resonances) or '-'}")
        elif kind == "stability":
            ts = TransientStability(ps)
            f = Fault(kw["fault_bus"], num("t_on", 0.1), num("t_clear", 0.2), trip=tuple(kw.get("trip", "").split(",")) if kw.get("trip") else ())
            run = ts.simulate(f, t_end=num("t_end", 3.0))
            cct = ts.critical_clearing_time(Fault(f.bus, f.t_on, trip=f.trip))
            results["stability"] = (run, cct)
            text.append(f"Transient stability: fault at {f.bus}, cleared at {f.t_clear:g} s -> "
                        f"{'STABLE' if run.stable else 'UNSTABLE'} (max relative angle {run.max_angle_deg:.1f} deg); "
                        f"critical clearing time {cct:.3f} s")
        elif kind == "unbalanced":
            from .unbalanced import unbalanced_load_flow
            r = unbalanced_load_flow(ps)
            results["unbalanced"] = r
            text.append(r.to_text())
        elif kind == "opf":
            from .opf import opf
            r = opf(ps, method=kw.get("method", "dc"))
            results["opf"] = r
            text.append(r.to_text())
        elif kind == "contingency":
            from .contingency import contingency
            r = contingency(ps, vlo=num("vmin", 0.95), vhi=num("vmax", 1.05), load_limit=num("loading", 100.0))
            results["contingency"] = r
            text.append(r.to_text())
        elif kind == "pvcurve":
            from .contingency import pv_curve
            r = pv_curve(ps, step=num("step", 0.1))
            results["pvcurve"] = r
            text.append(r.to_text())
        else:
            raise PowerSystemError(f"unknown analysis {kind!r}")
        text.append("")
    if case.meters and (not only or "meters" in only or "loadflow" in only):
        from .meters import line_current
        lf = results.get("loadflow") or load_flow(ps)
        meters = []
        for name, kw in case.meters:
            try:
                lc = line_current(ps, lf, kw["line"], name=name, fault=kw.get("fault"), sc=results.get("shortcircuit"))
                meters.append(lc)
                text.append(lc.to_text())
            except PowerSystemError as exc:
                text.append(f"current meter {name}: {exc}")
        results["meters"] = meters
    return "\n".join(text).rstrip() + "\n", results
