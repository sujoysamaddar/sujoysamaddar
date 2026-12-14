"""Text file format for a charging station (``.evs``) and a runner.

    # a comment
    station name="Downtown hub" hours=24 arrive_hours=24 dt_min=1 policy=urgency ess_mode=peak_shave vehicles=150 dc_share=0.5 seed=3
    grid kv=11 mva_sc=250 xr=8 limit_kw=600 kv_lv=0.4
    transformer kva=1000 count=1               # or kva=auto: sized from the installed chargers
    tariff peak=0.32 shoulder=0.22 off=0.12 demand=10 sell=0.45 peak_hours=17-21 off_hours=0-6
    cluster A feeder_m=100 cable_mm2=150 runs=1
    charger A type=DC150 count=2               # AC7 AC11 AC22 DC50 DC150 DC350 DC60OLD
    ess A kwh=200 kw=100 soc=0.5
    pv B kwp=80 cloud=0.15
    fleet mix=city:0.3,sedan:0.35,suv:0.2,van:0.1,truck:0.05 shape=commuter park_hours=4     # or  fleet file=arrivals.csv
                                    # shape: commuter | evening | uniform | retail
    run profile=15                              # optional: voltage-profile interval in minutes

One keyword per line, ``keyword [name] key=value ...``; numbers accept SPICE suffixes.
"""
import os
import shlex
from dataclasses import dataclass, field

from ..power.system import PowerSystemError
from ..units import parse_value
from .components import CHARGERS, TRANSFORMERS, TransformerSpec, cable_by_area, select_transformer
from .station import Cluster, EssSpec, GridSpec, PvSpec, Station, Tariff

KEYWORDS = ("station", "grid", "transformer", "tariff", "cluster", "charger", "ess", "pv", "fleet", "run")


@dataclass
class EvCase:
    station: Station
    hours: float = 24.0
    dt_min: float = 1.0
    fleet_file: str = None
    profile_min: float = 15.0
    transformer_auto: bool = False
    title: str = ""
    notes: list = field(default_factory=list)


def looks_like_evs(text):
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s[0] in "#*;":
            continue
        return s.split()[0].lower() in ("station", "cluster", "charger", "ess", "pv", "fleet")
    return False


def _kv(tokens, lineno):
    out = {}
    for t in tokens:
        if "=" not in t:
            raise PowerSystemError(f"line {lineno}: expected key=value, got {t!r}")
        k, v = t.split("=", 1)
        out[k.lower()] = v
    return out


def _num(kw, key, default=None, lineno=0):
    if key not in kw:
        return default
    try:
        return parse_value(kw[key])
    except ValueError:
        raise PowerSystemError(f"line {lineno}: {key}={kw[key]!r} is not a number") from None


def _hours(text, lineno):
    try:
        a, b = text.split("-")
        return (float(a), float(b))
    except ValueError:
        raise PowerSystemError(f"line {lineno}: hours must look like 17-21, got {text!r}") from None


def parse_evs(text, title=""):
    st = Station(title or "EV charging station")
    case = EvCase(st, title=title)
    clusters = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        try:
            tok = shlex.split(raw, comments=True)
        except ValueError as exc:
            raise PowerSystemError(f"line {lineno}: {exc}") from exc
        if not tok:
            continue
        kind, rest = tok[0].lower(), tok[1:]
        if kind not in KEYWORDS:
            raise PowerSystemError(f"line {lineno}: unknown keyword {kind!r}; use one of {', '.join(KEYWORDS)}")
        name = None
        if kind in ("cluster", "charger", "ess", "pv") and rest and "=" not in rest[0]:
            name, rest = rest[0], rest[1:]
        kw = _kv(rest, lineno)
        n = lambda key, default=None: _num(kw, key, default, lineno)          # noqa: E731
        if kind == "station":
            st.name = kw.get("name", st.name)
            case.hours, case.dt_min = n("hours", case.hours), n("dt_min", case.dt_min)
            st.policy = kw.get("policy", st.policy)
            st.ess_mode = kw.get("ess_mode", st.ess_mode)
            st.vehicles_per_day = int(n("vehicles", st.vehicles_per_day))
            st.dc_share, st.seed = n("dc_share", st.dc_share), int(n("seed", st.seed))
            st.loading_limit = n("loading_limit", st.loading_limit)
            st.arrive_hours = n("arrive_hours", st.arrive_hours)
        elif kind == "grid":
            g = st.grid
            st.grid = GridSpec(n("kv", g.kv_mv), n("mva_sc", g.mva_sc), n("xr", g.xr), n("limit_kw", g.limit_kw), n("kv_lv", g.kv_lv))
        elif kind == "transformer":
            count = int(n("count", 1))
            if kw.get("kva", "") == "auto":
                case.transformer_auto = True
            else:
                kva = n("kva", 1000.0)
                spec = TRANSFORMERS.get(kva)
                if "z_pct" in kw or spec is None:
                    spec = TransformerSpec(kva, n("z_pct", 6.0), n("no_load_w", 0.0007 * kva * 1000),
                                           n("load_loss_w", 0.011 * kva * 1000), n("xr", 8.0))
                st.transformer = spec
            st.transformers = count
        elif kind == "tariff":
            t = st.tariff
            st.tariff = Tariff(n("peak", t.peak), n("shoulder", t.shoulder), n("off", t.off),
                               _hours(kw["peak_hours"], lineno) if "peak_hours" in kw else t.peak_hours,
                               _hours(kw["off_hours"], lineno) if "off_hours" in kw else t.off_hours,
                               n("demand", t.demand_per_kw_month), n("sell", t.sell_per_kwh))
        elif kind == "cluster":
            if not name:
                raise PowerSystemError(f"line {lineno}: cluster needs a name")
            try:
                cable = cable_by_area(n("cable_mm2", 150.0))
            except ValueError as exc:
                raise PowerSystemError(f"line {lineno}: {exc}") from exc
            cl = Cluster(name, [], n("feeder_m", 100.0), cable, int(n("runs", 1)))
            clusters[name] = cl
            st.clusters.append(cl)
        elif kind in ("charger", "ess", "pv"):
            cl = clusters.get(name)
            if cl is None:
                raise PowerSystemError(f"line {lineno}: {kind} refers to unknown cluster {name!r} (declare it first)")
            if kind == "charger":
                t = kw.get("type", "").upper()
                if t not in CHARGERS:
                    raise PowerSystemError(f"line {lineno}: unknown charger type {t!r}; choose from {', '.join(CHARGERS)}")
                cl.chargers += [CHARGERS[t]] * int(n("count", 1))
            elif kind == "ess":
                cl.ess = EssSpec(n("kwh", 100.0), n("kw", 50.0), n("soc", 0.5), n("soc_min", 0.1), n("soc_max", 0.95), n("eff", 0.95))
            else:
                cl.pv = PvSpec(n("kwp", 50.0), n("perf", 0.8), n("cloud", 0.15))
        elif kind == "fleet":
            if "mix" in kw:
                try:
                    st.mix = {k: float(v) for k, v in (p.split(":") for p in kw["mix"].split(","))}
                except ValueError:
                    raise PowerSystemError(f"line {lineno}: mix must look like city:0.3,sedan:0.7") from None
            if "shape" in kw:
                from .vehicles import SHAPES
                if kw["shape"] not in SHAPES:
                    raise PowerSystemError(f"line {lineno}: unknown arrival shape {kw['shape']!r}; choose from {', '.join(SHAPES)}")
                st.fleet_shape = kw["shape"]
            st.park_hours = n("park_hours", st.park_hours)
            if "file" in kw:
                case.fleet_file = kw["file"]
        elif kind == "run":
            case.profile_min = n("profile", case.profile_min)
    if not st.clusters or not any(c.chargers for c in st.clusters):
        raise PowerSystemError("the station needs at least one cluster with a charger")
    if case.transformer_auto:
        out = sum(ct.rated_kw / ct.efficiency(ct.rated_kw) for _, ct in st.all_chargers())
        spec = select_transformer(out * 0.6 / 0.97)
        st.transformer = spec
        case.notes.append(f"transformer sized automatically: {spec.kva:g} kVA for {out:.0f} kW of chargers at 60 % diversity")
    return case


def load_evs(path):
    with open(path, encoding="utf-8") as fh:
        case = parse_evs(fh.read(), os.path.splitext(os.path.basename(path))[0])
    case.base_dir = os.path.dirname(os.path.abspath(path))
    return case


def run_evs(case, policy=None, seed=None, hours=None):
    """Simulate the station, run the distribution study and list the components.
    Returns (text report, {'result', 'distribution', 'bom', ...})."""
    from .distribution import analyze, bill_of_materials, bom_text, voltage_profile
    from .station import simulate
    from .vehicles import load_fleet_csv
    fleet = None
    if case.fleet_file:
        path = case.fleet_file if os.path.isabs(case.fleet_file) else os.path.join(getattr(case, "base_dir", "."), case.fleet_file)
        fleet = load_fleet_csv(path)
    res = simulate(case.station, fleet, hours or case.hours, case.dt_min, policy, seed)
    if case.profile_min:
        voltage_profile(res, case.profile_min)
    dist = analyze(res)
    bom = bill_of_materials(case.station, res)
    text = "\n".join(case.notes + [res.to_text(), "", dist.to_text(), "", "Components", bom_text(bom)]) + "\n"
    return text, {"result": res, "distribution": dist, "bom": bom}


def compare_policies(case, policies=None, seed=None):
    """Run every smart-charging policy on the same vehicles; returns a list of dicts and a text table."""
    from .policies import POLICIES
    from .station import simulate
    from .vehicles import generate_fleet, load_fleet_csv
    st = case.station
    if case.fleet_file:
        path = case.fleet_file if os.path.isabs(case.fleet_file) else os.path.join(getattr(case, "base_dir", "."), case.fleet_file)
        fleet = load_fleet_csv(path)
    else:
        fleet = generate_fleet(st.vehicles_per_day, st.arrive_hours or case.hours, st.mix, st.dc_share,
                               st.seed if seed is None else seed, st.fleet_shape, st.park_hours)
    rows = []
    for pol in policies or POLICIES:
        r = simulate(st, fleet, case.hours, case.dt_min, pol)
        m = r.summary()
        h = r.t_min / 60.0
        peak = r.p_import[[st.tariff.level(x) == "peak" for x in h]].sum() * case.dt_min / 60.0
        rows.append({"policy": pol, "served": m["vehicles served"], "lost": m["vehicles lost (queue timeout)"],
                     "met %": m["sessions meeting target (%)"], "kWh": m["energy delivered to batteries (kWh)"],
                     "peak kW": m["peak import (kW)"], "peak-price kWh": float(peak), "energy cost": m["energy cost"],
                     "margin": m["margin"]})
    head = f"{'policy':<9}{'served':>7}{'lost':>6}{'met %':>7}{'kWh':>9}{'peak kW':>9}{'peak-price kWh':>16}{'cost':>9}{'margin':>9}"
    lines = [head] + [f"{r['policy']:<9}{r['served']:>7}{r['lost']:>6}{r['met %']:>7.1f}{r['kWh']:>9.0f}{r['peak kW']:>9.0f}"
                      f"{r['peak-price kWh']:>16.0f}{r['energy cost']:>9.0f}{r['margin']:>9.0f}" for r in rows]
    return rows, "\n".join(lines)
