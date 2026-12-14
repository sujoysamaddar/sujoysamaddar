"""The charging station's power distribution module, analysed with the standard power-system tools.

    ps = build_power_system(station)                 # grid -> transformer -> LV bus -> feeders -> cluster buses
    voltage_profile(result)                          # load flow through the day: bus voltages, feeder and transformer loading
    rep = analyze(result)                            # at the peak: load flow, fault levels, breaker / cable checks,
                                                     # arc flash and harmonic distortion
    bill_of_materials(station)                       # sized standard components
    to_psys(station, result)                         # the same system as a .psys file for `python -m openpe power`

Everything is the same code that runs ordinary power-system studies (``openpe.power``): the station only supplies the
loads, taken from the time simulation.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from ..power import (OvercurrentRelay, PowerSystem, ShortCircuit, ThermalMagneticBreaker, arc_flash_study, harmonic_analysis,
                     load_flow, plot_sld)
from .components import CABLES, select_breaker, select_busbar

SQRT3 = math.sqrt(3.0)


# ------------------------------------------------------------------------------------ model
def build_power_system(st, name=None, base_mva=1.0, freq=50.0):
    """PowerSystem of the station: MV grid, transformer(s), LV bus, one feeder per cluster.  Cluster loads start at
    zero; use :func:`set_loads` or the snapshot helpers to apply a moment of the simulation."""
    ps = PowerSystem(name or st.name, base_mva=base_mva, freq=freq)
    g, tx = st.grid, st.transformer
    ps.add_bus("GRID", g.kv_mv)
    ps.add_bus("LV", g.kv_lv)
    ps.add_utility("UTIL", "GRID", g.mva_sc, xr=g.xr)
    ps.add_transformer("TX", "GRID", "LV", tx.kva * st.transformers / 1000.0, tx.z_pct, xr=tx.xr, conn=("D", "YG"))
    for cl in st.clusters:
        bus = f"CL_{cl.name}"
        ps.add_bus(bus, g.kv_lv)
        length_km = cl.feeder_m / 1000.0
        ps.add_line(f"F_{cl.name}", "LV", bus, cl.cable.r_ohm_km * length_km / cl.runs, cl.cable.x_ohm_km * length_km / cl.runs,
                    unit="ohm", rating_a=cl.cable.ampacity * cl.runs * 0.9)
        ps.add_load(f"LD_{cl.name}", bus, 0.0, 0.0)
    return ps


def set_loads(ps, st, p_kw, q_kvar):
    """Put each cluster's net power (kW, kvar; negative = solar surplus) on its bus."""
    for ci, cl in enumerate(st.clusters):
        ld = ps.loads[f"LD_{cl.name}"]
        ld.p_mw, ld.q_mvar = float(p_kw[ci]) / 1000.0, float(q_kvar[ci]) / 1000.0
    return ps


def voltage_profile(result, every_min=15.0):
    """Run a load flow every ``every_min`` minutes of the simulated day.  Stores ``result.voltage`` with the bus
    voltages (pu), the lowest voltage, feeder loading and transformer loading, and returns it."""
    st = result.station
    ps = build_power_system(st)
    step = max(1, int(round(every_min / result.dt_min)))
    idx = list(range(0, len(result.t_min), step))
    buses = list(ps.buses)
    v = np.full((len(idx), len(buses)), np.nan)
    floading = np.zeros((len(idx), len(st.clusters)))
    txl = np.zeros(len(idx))
    for j, k in enumerate(idx):
        set_loads(ps, st, result.cluster_net[k], result.cluster_q[k])
        lf = load_flow(ps)
        if not lf.converged:
            continue
        v[j] = [lf.bus(b).vm for b in buses]
        for ci, cl in enumerate(st.clusters):
            br = lf.branch(f"F_{cl.name}")
            floading[j, ci] = br.loading_pct or 0.0
        txl[j] = lf.branch("TX").loading_pct or 0.0
    result.voltage = {"t_min": result.t_min[idx], "buses": buses, "v": v, "vmin": np.nanmin(v[:, 2:], axis=1),
                      "feeder_loading": floading, "tx_loading": txl}
    return result.voltage


# ------------------------------------------------------------------------------------ harmonics
def _cluster_spectra(st, result, k):
    """Harmonic current sources per cluster at step k: magnitude-weighted spectrum of the active chargers."""
    out = []
    slots = [(ci, ct) for ci, cl in enumerate(st.clusters) for ct in cl.chargers]
    for ci, cl in enumerate(st.clusters):
        s_tot, acc = 0.0, {}
        for si, (cj, ct) in enumerate(slots):
            if cj != ci:
                continue
            kw = result.slot_kw[k, si]
            if kw < 1e-6:
                continue
            s_kva = kw / ct.efficiency(kw) / ct.pf
            s_tot += s_kva
            for h, pct in ct.spectrum.items():
                acc[h] = acc.get(h, 0.0) + s_kva * pct
        if s_tot > 0:
            out.append((ci, s_tot / 1000.0, {h: v / s_tot for h, v in acc.items()}))
    return out


# ------------------------------------------------------------------------------------ analysis at the peak
@dataclass
class DistributionReport:
    peak_step: int
    peak_minute: float
    loadflow: object
    shortcircuit: ShortCircuit
    system: PowerSystem
    feeders: list = field(default_factory=list)          # per cluster: dict of current, breaker, cable, checks
    main: dict = field(default_factory=dict)
    arcflash: list = field(default_factory=list)
    harmonics: object = None
    warnings: list = field(default_factory=list)

    def to_text(self):
        t = int(self.peak_minute)
        rows = [f"Distribution at the peak (t = {t // 60:02d}:{t % 60:02d}): " + self.loadflow.to_text().splitlines()[0],
                f"{'bus':<10}{'V (pu)':>9}{'V (V)':>9}{'3ph kA':>9}{'LG kA':>9}"]
        for b in self.loadflow.buses:
            f3 = self.shortcircuit.fault(b.name, "3ph").i_ka
            lg = self.shortcircuit.fault(b.name, "lg").i_ka
            rows.append(f"{b.name:<10}{b.vm:9.4f}{b.v_kv * 1000:9.1f}{f3:9.2f}{lg:9.2f}")
        rows += ["", f"main: transformer {self.main['kva']:.0f} kVA loaded {self.main['loading_pct']:.1f} %, LV breaker "
                     f"{self.main['breaker'].frame_a:.0f} A ({self.main['breaker'].kind}, {self.main['breaker'].icu_ka:g} kA) vs "
                     f"{self.main['isc_ka']:.1f} kA fault, busbar {self.main['busbar'][1]} ({self.main['busbar'][0]} A)"]
        rows.append(f"{'feeder':<10}{'I (A)':>8}{'cable':>20}{'ampacity':>10}{'breaker':>10}{'trip Ir':>9}{'drop %':>8}  check")
        for f in self.feeders:
            rows.append(f"{f['name']:<10}{f['i_a']:8.0f}{f['cable']:>20}{f['ampacity']:10.0f}{f['breaker'].frame_a:10.0f}{f['ir']:9.0f}"
                        f"{f['drop_pct']:8.2f}  {'OK' if f['ok'] else 'CHECK: ' + '; '.join(f['issues'])}")
        for a in self.arcflash:
            rows.append(f"arc flash at {a.bus}: {a.ia_ka:.1f} kA, {a.clearing_time:.2f} s, {a.energy_cal_cm2:.1f} cal/cm2 "
                        f"(PPE category {a.ppe_category}), boundary {a.boundary_mm:.0f} mm")
        if self.harmonics is not None:
            rows.append(self.harmonics.to_text())
        rows += [f"warning: {w}" for w in self.warnings]
        return "\n".join(rows)


def analyze(result, k=None, relay_pickup_factor=1.1):
    """Distribution study at the peak-import minute (or step ``k``): load flow, fault levels, feeder and main
    protection / cable checks, arc flash at the LV bus and harmonic distortion from the active chargers."""
    st = result.station
    k = int(np.argmax(result.p_import)) if k is None else int(k)
    ps = build_power_system(st)
    set_loads(ps, st, result.cluster_net[k], result.cluster_q[k])
    lf = load_flow(ps)
    sc = ShortCircuit(ps)
    isc_lv = sc.fault("LV", "3ph").i_ka
    warnings = []
    if not lf.converged:
        warnings.append("the load flow did not converge at the peak")
    s_lv = math.hypot(float(result.p_import_lv[k]), float(result.q_lv[k]))
    i_main = s_lv * 1000.0 / (SQRT3 * st.grid.kv_lv * 1000.0)
    brk = select_breaker(i_main, isc_lv)
    main = {"kva": st.transformer_kva(), "loading_pct": 100.0 * float(result.tx_loading[k]), "i_a": i_main,
            "breaker": brk, "isc_ka": isc_lv, "busbar": select_busbar(brk.frame_a)}
    if main["loading_pct"] > 100.0 * st.loading_limit + 1e-9:
        warnings.append(f"transformer loaded {main['loading_pct']:.0f} % at the peak")
    feeders = []
    for ci, cl in enumerate(st.clusters):
        br = lf.branch(f"F_{cl.name}")
        i_a = br.i_ka * 1000.0
        isc_cl = sc.fault(f"CL_{cl.name}", "3ph").i_ka
        fb = select_breaker(i_a, isc_cl, margin=1.05)
        amp = cl.cable.ampacity * cl.runs * 0.9
        drop = 100.0 * (1.0 - lf.bus(f"CL_{cl.name}").vm / max(lf.bus("LV").vm, 1e-9))
        ir = max(0.4 * fb.frame_a, i_a)           # adjustable thermal trip setting of the moulded-case breaker
        issues = []
        if ir > amp:
            issues.append(f"trip setting {ir:.0f} A above the cable ampacity {amp:.0f} A (cable overloaded)")
        if drop > 3.0:
            issues.append(f"voltage drop {drop:.1f} %")
        feeders.append({"name": f"F_{cl.name}", "i_a": i_a, "cable": f"{cl.runs} x {cl.cable.name.split(' ', 2)[2]}",
                        "ampacity": amp, "breaker": fb, "ir": ir, "drop_pct": drop, "ok": not issues, "issues": issues})
        if not feeders[-1]["ok"]:
            warnings.append(f"{cl.name}: " + "; ".join(issues))
    # arc flash at the LV bus, cleared by the main breaker's thermal-magnetic curve
    dev = ThermalMagneticBreaker("main", brk.frame_a)
    af = arc_flash_study(ps, {"LV": {"equipment": "switchgear", "device": dev, "device_kv": st.grid.kv_lv}}, sc)
    # harmonics from the chargers active at the peak
    hrep = None
    srcs = _cluster_spectra(st, result, k)
    if srcs:
        for ci, mva, spec in srcs:
            ps.add_harmonic_source(f"H_{st.clusters[ci].name}", f"CL_{st.clusters[ci].name}", mva, spec)
        try:
            hrep = harmonic_analysis(ps)
            for item in hrep.violations:
                warnings.append(f"harmonics at {item[0]}: {item[1]} {item[2]:.1f} % over the {item[3]:.1f} % limit")
        except Exception as exc:                              # keep the rest of the report
            warnings.append(f"harmonic study skipped: {exc}")
    return DistributionReport(k, float(result.t_min[k]), lf, sc, ps, feeders, main, af, hrep, warnings)


def plot_one_line(result, save=None, k=None, show=False, title=None):
    """One-line diagram at the peak with load-flow voltages and fault levels."""
    rep = analyze(result, k)
    return plot_sld(rep.system, rep.loadflow, rep.shortcircuit, save=save, show=show,
                    title=title or f"{result.station.name}: one-line diagram at the peak", figsize=(11, 7))


# ------------------------------------------------------------------------------------ sizing and bill of materials
def bill_of_materials(st, result=None):
    """List of (item, quantity, rating, note) for the station's distribution module.  Ratings follow the simulated peak
    when a result is given, otherwise the installed capacity."""
    rows = []
    v_lv = st.grid.kv_lv * 1000.0
    peak_kw = float(result.p_import_lv.max()) if result is not None else st.import_limit_kw()
    i_main = peak_kw / (SQRT3 * v_lv * 0.97 / 1000.0)
    sc_mv_ka = st.grid.mva_sc / (SQRT3 * st.grid.kv_mv)
    rows.append(("MV ring-main unit / switchgear", 1, f"{st.grid.kv_mv:g} kV, {max(16.0, math.ceil(sc_mv_ka))} kA", "load-break switch + transformer protection"))
    rows.append(("Distribution transformer Dyn11", st.transformers, f"{st.transformer.kva:g} kVA, {st.transformer.z_pct:g} %",
                 f"no-load {st.transformer.no_load_w:.0f} W, load loss {st.transformer.load_loss_w:.0f} W"))
    isc = ShortCircuit(build_power_system(st)).fault("LV", "3ph").i_ka
    brk = select_breaker(i_main, isc)
    rows.append((f"LV main {brk.kind}", 1, f"{brk.frame_a:.0f} A, {brk.icu_ka:g} kA", f"fault level {isc:.1f} kA"))
    bb = select_busbar(brk.frame_a)
    rows.append(("LV busbar", 1, f"{bb[0]} A", bb[1]))
    rows.append(("Energy meter (class 0.5S) - main", 1, "CT-operated", "revenue metering"))
    for cl in st.clusters:
        i_cl = cl.feeder_limit_kw(v_lv) * 1000.0 / (SQRT3 * v_lv * 0.97)
        fb = select_breaker(min(i_cl, cl.cable.ampacity * cl.runs * 0.9), isc, margin=1.05)
        rows.append((f"Feeder {cl.name}: cable", cl.runs, f"{cl.cable.name}, {cl.feeder_m:g} m", f"ampacity {cl.cable.ampacity:.0f} A each"))
        rows.append((f"Feeder {cl.name}: {fb.kind}", 1, f"{fb.frame_a:.0f} A, {fb.icu_ka:g} kA", ""))
        rows.append((f"Feeder {cl.name}: energy meter", 1, "class 1", ""))
        by_type = {}
        for ct in cl.chargers:
            by_type[ct.name] = by_type.get(ct.name, 0) + 1
        for name, n in by_type.items():
            ct = next(c for c in cl.chargers if c.name == name)
            rows.append((f"{cl.name}: {name} charger ({ct.kind.upper()})", n, f"{ct.rated_kw:g} kW",
                         "RCD type B + SPD per outlet" if ct.kind == "ac" else f"efficiency {ct.eff_peak:.3f} at full load"))
        if cl.ess:
            rows.append((f"{cl.name}: battery energy storage", 1, f"{cl.ess.kwh:g} kWh / {cl.ess.kw:g} kW", "with power conversion system"))
        if cl.pv:
            rows.append((f"{cl.name}: solar array + inverter", 1, f"{cl.pv.kwp:g} kWp", ""))
    rows.append(("Surge protection (type 1+2)", 1, "LV main + each feeder", ""))
    rows.append(("Earthing system / lightning protection", 1, "TN-S, <= 1 ohm", ""))
    rows.append(("Energy-management controller (OCPP 2.0)", 1, "load management, ESS dispatch", ""))
    return rows


def bom_text(rows):
    w = max(len(r[0]) for r in rows)
    out = [f"{'component':<{w}}  {'qty':>3}  {'rating':<30} note"]
    out += [f"{r[0]:<{w}}  {r[1]:>3}  {r[2]:<30} {r[3]}" for r in rows]
    return "\n".join(out)


def to_psys(st, result=None, k=None):
    """The station's distribution system as a ``.psys`` file (loads from the peak step of ``result`` if given), so
    the full power-system tools run on it: ``python -m openpe power station.psys``."""
    if result is not None:
        k = int(np.argmax(result.p_import)) if k is None else int(k)
        p_kw, q_kvar = result.cluster_net[k], result.cluster_q[k]
        s_lv = math.hypot(float(result.p_import_lv[k]), float(result.q_lv[k]))
    else:
        p_kw = [cl.feeder_limit_kw() * 0.5 for cl in st.clusters]
        q_kvar = [0.2 * x for x in p_kw]
        s_lv = math.hypot(sum(p_kw), sum(q_kvar))
    g, tx = st.grid, st.transformer
    lines = [f"# {st.name}: power distribution module (generated by openpe.ev)",
             f'system name="{st.name}" base_mva=1 freq=50', f"bus GRID kv={g.kv_mv:g}", f"bus LV kv={g.kv_lv:g}"]
    lines += [f"bus CL_{cl.name} kv={g.kv_lv:g}" for cl in st.clusters]
    lines += [f"utility UTIL bus=GRID mva_sc={g.mva_sc:g} xr={g.xr:g}",
              f"transformer TX from=GRID to=LV mva={tx.kva * st.transformers / 1000.0:g} z_pct={tx.z_pct:g} xr={tx.xr:g} conn=D,YG"]
    for ci, cl in enumerate(st.clusters):
        lk = cl.feeder_m / 1000.0
        lines.append(f"line F_{cl.name} from=LV to=CL_{cl.name} r={cl.cable.r_ohm_km * lk / cl.runs:.5g} "
                     f"x={cl.cable.x_ohm_km * lk / cl.runs:.5g} unit=ohm rating_a={cl.cable.ampacity * cl.runs * 0.9:.0f}")
    for ci, cl in enumerate(st.clusters):
        lines.append(f"load LD_{cl.name} bus=CL_{cl.name} mw={p_kw[ci] / 1000.0:.5g} mvar={q_kvar[ci] / 1000.0:.5g}")
        spec = {}
        for ct in cl.chargers:
            for h, pct in ct.spectrum.items():
                spec[h] = max(spec.get(h, 0.0), pct)
        if spec and p_kw[ci] > 0:
            lines.append(f"harmonic H_{cl.name} bus=CL_{cl.name} mva={max(abs(p_kw[ci]), 1.0) / 1000.0 / 0.97:.5g} "
                         f"spectrum={','.join(f'{h}:{v:g}' for h, v in sorted(spec.items()))}")
    i_main = s_lv * 1000.0 / (SQRT3 * g.kv_lv * 1000.0)
    pick = max(100.0, 1.25 * i_main)
    lines += [f"relay MAIN pickup={pick:.0f} tms=0.05 curve=IEC-VI inst_pickup={pick * 10:.0f}",
              "analysis loadflow", "analysis shortcircuit", "analysis arcflash bus=LV equipment=switchgear relay=MAIN device_kv=0.4",
              "analysis harmonics" if any(cl.chargers for cl in st.clusters) else ""]
    return "\n".join(x for x in lines if x) + "\n"


__all__ = ["DistributionReport", "OvercurrentRelay", "analyze", "bill_of_materials", "bom_text", "build_power_system",
           "plot_one_line", "set_loads", "to_psys", "voltage_profile", "CABLES"]
