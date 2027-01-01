"""Command-line interface (``openpe`` / ``python -m openpe``): run netlists, power-system and station studies, converter and solar design,
validation, benchmark, and the graphical front ends.  With no arguments it starts the schematic editor."""
import argparse
import os
import sys


def _measure(res, spec):
    """Kept for backwards compatibility: see :func:`openpe.measures.measure`."""
    from .analysis.measures import measure
    return measure(res, spec)


def _fmt_key(k):
    return ", ".join(f"{x:.6g}" for x in k) if isinstance(k, tuple) else f"{k:.6g}" if isinstance(k, (int, float)) else str(k)


def _run_steps_cli(nl, args, stem):
    """Run a '.step' sweep: one transient per point, a table of every '.measure' against the step value(s), optional CSV and an overlay plot."""
    header, rows, runs = nl.step_table(workers=getattr(args, "workers", 1), window=args.window or None)
    print(f"{nl.circuit.title}: {len(rows)} .step points ({', '.join(n for n, _ in nl.steps)})")
    cols = [header[0]] + header[1:]
    width = [max(len(c), 12) for c in cols]
    if len(header) == 1:
        print("  (add .measure lines to tabulate results against the step values)")
    else:
        print("  " + "  ".join(c.rjust(w) for c, w in zip(cols, width)))
        for r in rows:
            print("  " + "  ".join(([_fmt_key(r[0])] + [f"{v:.6g}" for v in r[1:]])[i].rjust(w) for i, w in enumerate(width)))
    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for r in rows:
                w.writerow([_fmt_key(r[0])] + [f"{v:.9g}" for v in r[1:]])
        print(f"table written to {args.csv}")
    if args.plot or args.show:
        import matplotlib
        if not args.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [n for grp in nl.plots for n in ([grp] if isinstance(grp, str) else grp)] or [next(iter(runs.values())).names[0]]
        fig, ax = plt.subplots(figsize=(8, 4))
        for key, res in runs.items():
            ax.plot(res.t, res[names[0]], label=_fmt_key(key))
        ax.set_xlabel("time (s)")
        ax.set_ylabel(names[0])
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        if args.plot:
            fig.savefig(args.plot, dpi=120)
            print(f"plot written to {args.plot}")
        if args.show:
            plt.show()
    return 0


def _solve(text, spec, target, save):
    """--solve LABEL=LO:HI[:log] --target "MEASURE=VALUE"."""
    from .analysis.tuning import solve_for
    from .core.units import parse_value
    try:
        label, rng = spec.split("=", 1)
        parts = rng.split(":")
        if len(parts) not in (2, 3) or not target or "=" not in target:
            raise ValueError("expected LABEL=LO:HI[:log] together with --target \"MEASURE=VALUE\"")
        lo, hi = parse_value(parts[0]), parse_value(parts[1])
        log = len(parts) == 3 and parts[2].lower().startswith("log")
        meas, val = target.rsplit("=", 1)
        sol = solve_for(text, label.strip(), meas.strip(), parse_value(val), lo, hi, log=log)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(sol)
    for k, (v, m) in enumerate(sol.history, 1):
        print(f"  run {k:>2}: {sol.label} = {v:<14.8g} {sol.spec} = {m:.6g}")
    if save:
        with open(save, "w", encoding="utf-8") as fh:
            fh.write(sol.text)
        print(f"  tuned netlist written to {save}")
    return 0 if sol.converged else 1


def _sweep(text, title, spec, window, csv_path):
    """--sweep LABEL=START:STOP:N[:log]  ->  table of the netlist's .measure values."""
    from .analysis.designparams import apply_overrides, format_value, sweep_values
    from .formats.netlist import parse
    try:
        label, rng = spec.split("=", 1)
        parts = rng.split(":")
        if len(parts) not in (3, 4):
            raise ValueError
        n = int(parts[2])
        log = len(parts) == 4 and parts[3].lower().startswith("log")
        values = sweep_values(parts[0], parts[1], n, log)
    except ValueError as exc:
        print(f"error: --sweep needs LABEL=START:STOP:N[:log] ({exc or 'bad format'})", file=sys.stderr)
        return 2
    probe = parse(text, title=title)
    if not probe.tran or not probe.measures:
        print("error: --sweep needs a .tran analysis and at least one .measure line to tabulate", file=sys.stderr)
        return 2
    rows = []
    for v in values:
        t2 = apply_overrides(text, [f"{label}={format_value(v)}"])
        nl = parse(t2, title=title)
        res = nl.run()
        w = window or nl.window
        mres = res.last(w) if w else res
        row = {"value": v}
        from .analysis.measures import evaluate
        errs = {}
        row.update(evaluate(mres, nl.measures, errs))          # one bad measure must not abort the sweep
        for lab, msg in errs.items():
            print(f"warning: {lab}: {msg}", file=sys.stderr)
        rows.append(row)
    cols = list(rows[0])
    widths = [max(len(c), 12) for c in cols]
    print(f"sweep of {label}")
    print("  ".join(c.rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(f"{r[c]:.6g}".rjust(w) for c, w in zip(cols, widths)))
    if csv_path:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(cols)
            wr.writerows([[r[c] for c in cols] for r in rows])
        print(f"  table written to {csv_path}")
    return 0


def _power(args):
    from .power import PowerSystemError, load_psys, plot_sld, run_case
    try:
        case = load_psys(args.file)
        text, res = run_case(case, only=args.only or None)
    except (PowerSystemError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(text)
    if args.plot or args.show:
        plot_sld(case.system, res.get("loadflow"), res.get("shortcircuit"), save=args.plot, show=args.show)
        if args.plot:
            print(f"one-line diagram written to {args.plot}")
    return 0


def _solar(args):
    from .energy import solar as sl
    from .energy.pv import PVModule
    if args.curves:
        m = PVModule.from_datasheet(args.voc, args.isc, args.vmp, args.imp, cells=args.cells)
        print(f"module {args.voc:g} V open circuit, {args.isc:g} A short circuit, {args.vmp * args.imp:.0f} W; single-diode fit: "
              f"n={m.n:g}, Rs={m.rs:.3f} ohm, Rsh={m.rsh_ref:.0f} ohm")
        print(f"{'G (W/m2)':>10}{'T (degC)':>10}{'Vmp':>8}{'Imp':>8}{'Pmp (W)':>9}{'Voc':>8}{'Isc':>8}")
        for g, t in ((1000, 25), (800, 25), (600, 25), (400, 25), (200, 25), (1000, 45), (1000, 65)):
            v, i, p = m.mpp(g, t)
            print(f"{g:>10}{t:>10}{v:>8.2f}{i:>8.2f}{p:>9.1f}{m.voc_at(g, t):>8.2f}{m.isc_at(g, t):>8.2f}")
        sh = m.string_mpp([1000.0] * (m.substrings - 1) + [300.0])
        print(f"one of {m.substrings} substrings shaded to 300 W/m2: global maximum {sh[2]:.0f} W at {sh[0]:.1f} V, "
              f"{len(sh[3])} power peak(s)")
        if args.plot:
            sl.plot_curves(m, save=args.plot, shaded=[1000.0] * (m.substrings - 1) + [300.0])
            print(f"curves written to {args.plot}")
        return 0
    tilt = abs(args.lat) if args.tilt is None else args.tilt
    sysm = sl.PVSystem(kwp=args.kwp, lat=args.lat, lon=args.lon, tz=args.tz, tilt=tilt, azimuth=args.azimuth, tracking=args.tracking)
    if args.optimize:
        best, az, table = sl.optimize_tilt(sysm, tilts=list(range(0, 91, 5)), climate=args.climate)
        for tl, _, y in table:
            print(f"  tilt {tl:>4.0f}  {y:>7.0f} kWh/kWp")
        print(f"best tilt {best:g} degrees (latitude {args.lat:g})")
        return 0
    if args.annual:
        res = sysm.year(args.climate)
        print(f"{args.kwp:g} kWp at latitude {args.lat:g}, {args.tracking} tilt {tilt:g}, azimuth {args.azimuth:g}, {args.climate} climate")
        print(res.to_text())
        if args.plot:
            sl.plot_year(res, save=args.plot)
            print(f"plot written to {args.plot}")
        return 0
    res = sysm.day(args.day, 10.0, args.sky)
    print(res.to_text())
    if args.plot:
        sl.plot_day(res, save=args.plot)
        print(f"plot written to {args.plot}")
    return 0


def _examples(args):
    """Copy the bundled data (circuits, powersystems, evstations, examples) next to the user: from the installed package, or from a source checkout."""
    import shutil
    from ._paths import data_root
    root = data_root()
    if not os.path.isdir(os.path.join(root, "circuits")):
        print("error: no bundled examples found in this installation", file=sys.stderr)
        return 2
    if os.path.exists(args.folder) and os.listdir(args.folder):
        print(f"error: {args.folder} exists and is not empty", file=sys.stderr)
        return 2
    n = 0
    for name in ("circuits", "powersystems", "evstations", "examples"):
        src = os.path.join(root, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(args.folder, name), ignore=shutil.ignore_patterns("__pycache__", "output"))
            n += sum(len(f) for _, _, f in os.walk(os.path.join(args.folder, name)))
    print(f"{n} files copied to {args.folder}; try:  openpe run {os.path.join(args.folder, 'circuits', 'buck_current_mode.net')} --summary")
    return 0


def _converter(args):
    import numpy as np
    from .powerelec import converters as cvt
    from .powerelec import magnetics as mg
    from .powerelec import smallsignal as ss
    from .core.units import parse_value
    try:
        fsw = parse_value(args.fsw)
        d = cvt.design(args.topology, args.vin, args.vout, args.iout, fsw, args.ripple_i, args.ripple_v, rc=args.rc)
        print(d.to_text())
        if args.efficiency:
            print("efficiency estimate: " + ", ".join(f"{100 * f:.0f} % load {100 * d.efficiency(f * args.iout)['efficiency']:.1f} %" for f in (0.1, 0.25, 0.5, 0.75, 1.0)))
        if args.magnetics:
            p = d.parts
            if "L" in p and args.topology in ("buck", "boost", "buckboost"):
                st = d.stress
                print("\ninductor:\n" + mg.design_inductor(p["L"], st["iL_peak"], st["iL_rms"], fsw, di_pp=2 * (st["iL_peak"] - st["iL_avg"])).to_text())
            elif args.topology == "flyback":
                st = d.stress
                print("\nflyback transformer:\n" + mg.design_flyback_transformer(p["Lm"], st["i_primary_peak"], st["i_primary_peak"] * 0.55, p["n"], fsw, args.iout).to_text())
            elif args.topology == "llc":
                print("\nresonant inductor and transformer are tank elements: use the LLC values above with the transformer from `design_transformer`")
            else:
                print("\n(magnetics design is available for buck, boost, buckboost and flyback; use openpe.magnetics for the others)")
        if args.control != "open" and d.model is None:
            print("note: there is no averaged model for this topology; the netlist uses a slow integral loop")
        if args.bode:
            if d.model is None:
                raise ValueError("no averaged model for this topology")
            rhp = d.model.rhp_zero_hz
            comp = None
            if args.control not in ("open",):
                comp, mgn = ss.auto_compensator(d.model.gvd, min(fsw / 12, rhp / 5 if rhp else 1e9), args.pm) if args.control == "auto" else \
                    (lambda c: (c, ss.margins(c.tf * d.model.gvd)))(ss.design_compensator(d.model.gvd, fsw / 12, args.pm, args.control))
                print("compensator: " + comp.to_text() + f"; loop crossover {mgn['fc']:.0f} Hz, phase margin {mgn['pm']:.0f} deg")
            ss.plot_loop(d.model.gvd, comp, fmax=fsw / 2, save=args.bode)
            print(f"loop plot written to {args.bode}")
        text = d.netlist(args.control)
        if args.netlist:
            with open(args.netlist, "w", encoding="utf-8") as fh:
                fh.write(text)
            print(f"netlist written to {args.netlist}")
        if args.run:
            from .formats.netlist import parse
            nl = parse(text)
            res = nl.run()
            res = res if hasattr(res, "data") else res[0]
            t = np.array(res.t if hasattr(res, "t") else res.data["t"])
            key = "V(out)" if "V(out)" in res.data else next(k for k in res.data if k.startswith("V("))
            last = t > t[-1] - min(0.3 * t[-1], 20.0 / fsw * 5)
            v = np.array(res.data[key])[last]
            print(f"simulated {len(t)} steps: mean {key} = {v.mean():.4g} V, peak-to-peak {v.max() - v.min():.3g} V over the last {t[-1] - t[last][0]:.3g} s")
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _optics(args):
    from .photonics import optics as ox
    from .core.units import parse_value
    try:
        cur = parse_value(args.current)
        if args.what == "led":
            p = ox.led_point(args.color, cur, args.tj, **({"if_ref": cur} if cur >= 0.1 else {}))
            print(f"{args.color} LED ({p['wl']:g} nm) at {cur * 1e3:g} mA, junction {args.tj:g} degC: Vf {p['vf']:.3f} V, electrical {p['p_elec'] * 1e3:.1f} mW, "
                  f"optical {p['p_opt'] * 1e3:.2f} mW, {p['lumen']:.2f} lm, {p['efficacy']:.1f} lm/W, wall-plug {100 * p['wallplug']:.1f} %")
            if args.plot:
                ox.plot_led_curves(args.color, save=args.plot)
                print(f"curves written to {args.plot}")
        elif args.what == "string":
            vf = ox.led_point(args.color, cur, **({"if_ref": cur} if cur >= 0.1 else {}))["vf"]
            d = ox.design_led_array(args.vs, vf, cur, n_leds=args.leds)
            print(f"{args.color} LED, Vf {vf:.2f} V at {cur * 1e3:g} mA, supply {args.vs:g} V: {d['series']} in series x {d['strings']} strings = {d['leds']} LEDs, "
                  f"{d['current_total'] * 1e3:.0f} mA total, LED power {d['p_led']:.2f} W")
            if d["ballast"]:
                b = d["ballast"]
                print(f"ballast per string {b['r']:.2f} ohm -> {b['r_std']:g} ohm (E24), {b['i_actual'] * 1e3:.1f} mA, {b['p_resistor']:.2f} W in the resistor, "
                      f"efficiency {100 * d['efficiency']:.0f} %; a constant-current driver would avoid that loss (`optics driver`)")
        elif args.what == "driver":
            vf = ox.led_point(args.color, cur, **({"if_ref": cur} if cur >= 0.1 else {}))["vf"]
            n = max(int((args.vs - 1.0) // vf), 1)
            d = ox.buck_led_driver(args.vs, n * vf, cur, parse_value(args.fsw))
            print(f"{n} x {args.color} LED ({n * vf:.1f} V) from {args.vs:g} V at {cur * 1e3:g} mA: duty {d['duty']:.3f}, inductor {d['L'] * 1e6:.0f} uH "
                  f"({d['ripple_a'] * 1e3:.0f} mA ripple), sense resistor {d['r_sense']:.2f} ohm, input power {d['p_in']:.2f} W (see circuits/led_driver_buck.net)")
        elif args.what == "lighting":
            nx, ny = (int(v) for v in args.grid.lower().split("x"))
            leds = ox.led_grid(nx, ny, args.pitch, args.height, args.flux, args.half_angle)
            ex = max(nx, ny) * args.pitch / 2.0
            m = ox.illuminance_map(leds, (-ex, ex), (-ex, ex), 61)
            print(f"{nx * ny} luminaires of {args.flux:g} lm ({args.half_angle:g} degree half angle) at {args.height:g} m, pitch {args.pitch:g} m: average {m['avg']:.0f} lux, "
                  f"min {m['min']:.0f}, max {m['max']:.0f}; uniformity min/avg {m['uniformity']:.2f}, min/max {m['min_max']:.2f}")
            if args.plot:
                ox.plot_illuminance(m, save=args.plot)
                print(f"map written to {args.plot}")
        elif args.what == "link":
            lb = ox.LinkBudget(args.tx_dbm, -30.0, args.atten, args.km, args.coupling_db, args.connectors, 0.5, args.splices)
            rx = ox.Receiver(args.resp, parse_value(args.rf), 0.7 * args.rate)
            lb.rx_sensitivity_dbm = ox.dbm(rx.sensitivity(args.ber))
            print(f"receiver at {args.rate / 1e6:g} Mbit/s, {args.resp:g} A/W, {args.rf} ohm: sensitivity {lb.rx_sensitivity_dbm:.1f} dBm for BER {args.ber:g}")
            print(lb.to_text())
        elif args.what == "receiver":
            rx = ox.Receiver(args.resp, parse_value(args.rf), 0.7 * args.rate)
            print(f"{args.rate / 1e6:g} Mbit/s, {args.resp:g} A/W, {args.rf} ohm: thermal noise {rx.thermal_a() * 1e9:.1f} nA rms, "
                  f"sensitivity {ox.dbm(rx.sensitivity(args.ber)):.1f} dBm at BER {args.ber:g}")
        elif args.what == "flicker":
            if not args.file or not args.signal:
                raise ValueError("flicker needs a netlist and --signal, e.g. optics flicker circuits/led_pwm_dimming.net --signal 'lumen(O1)'")
            from .formats.netlist import load
            nl = load(args.file)
            res = nl.run()
            res = res if hasattr(res, "data") else res[0]
            t = list(res.t) if hasattr(res, "t") else list(res.data["t"])
            if args.window:
                w = tuple(parse_value(x) for x in args.window.split(":"))
            else:
                w = (t[len(t) // 2], t[-1])
            m = ox.flicker_metrics(t, res.data[args.signal], w)
            print(f"{args.signal}: mean {m['mean']:.4g}, percent flicker {m['percent']:.1f} %, flicker index {m['index']:.3f}, frequency {m['frequency']:.0f} Hz; "
                  f"IEEE 1789: {m['ieee1789']}")
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _pv(args):
    from .energy import pvdb
    from .energy import solarfin
    from .energy import solarlayout
    from .energy import weather as wx
    if args.library:
        print("modules:")
        for m in pvdb.MODULES.values():
            print(f"  {m.name:<40} {m.pmax:>5.0f} W  {m.efficiency * 100:>5.1f} %  Voc {m.voc:>5.1f} V  bifaciality {m.bifaciality:.2f}")
        print("inverters:")
        for i in pvdb.INVERTERS.values():
            print(f"  {i.name:<40} {i.pac_kw:>7.0f} kW  MPPT {i.vmin_mppt:g}-{i.vmax_mppt:g} V  max {i.vmax_dc:g} V  eff {i.eff_euro * 100:.1f} % (euro)")
        return 0
    try:
        if args.weather:
            w = wx.load(args.weather, lat=args.lat, lon=args.lon, tz=args.tz) if not args.weather.lower().endswith(".epw") else wx.read_epw(args.weather)
        else:
            w = wx.synthetic(48.0 if args.lat is None else args.lat, 11.0 if args.lon is None else args.lon, 1.0 if args.tz is None else args.tz,
                             args.climate, args.seed)
        print(w.summary())
        for msg in w.check():
            print(f"weather warning: {msg}")
        mod = pvdb.read_pan(args.module) if args.module.lower().endswith(".pan") else pvdb.module(args.module)
        inv = pvdb.read_ond(args.inverter) if args.inverter.lower().endswith(".ond") else pvdb.inverter(args.inverter)
        tilt = args.tilt if args.tilt is not None else round(abs(w.lat) * 0.8)
        d = solarlayout.design_array(mod, inv, kwp_target=args.kwp, dc_ac=args.dc_ac, t_min=args.tmin, lat=w.lat, tilt=tilt)
        if not args.no_design:
            print("\n" + d.to_text())
        az = args.azimuth if args.azimuth is not None else (180.0 if w.lat >= 0 else 0.0)
        horizon = [tuple(float(x) for x in p.split(":")) for p in args.horizon.split(",")] if args.horizon else None
        plant = d.plant(tilt=tilt, azimuth=az, tracking=args.tracking, gcr=args.gcr or (d.gcr if args.tracking == "fixed" else None),
                        layout=args.layout, albedo=args.albedo, soiling=args.soiling, horizon=horizon)
        res = plant.run(w)
        print("\n" + res.to_text())
        if args.report:
            res.to_html(args.report)
            print(f"\nreport written to {args.report}")
        if args.plot:
            res.plot_tree(save=args.plot)
            print(f"loss tree written to {args.plot}")
        if args.finance:
            pvh = res.hourly["p_grid"]
            load = solarfin.load_profile(args.load, args.load_kwh or 1.2 * res.annual_kwh)
            capex = solarfin.Capex(per_kwp=args.capex, kwp=plant.kwp, inverter_per_kw=55.0, ac_kw=plant.ac_kw)
            tariff = solarfin.Tariff(import_price=args.import_price, export_price=args.export_price if args.export_price > 0 else None)
            bat = solarfin.BatterySpec(kwh=args.battery_kwh) if args.battery_kwh > 0 else None
            fr = solarfin.analyze(pvh, load, capex, tariff, bat, degradation=mod.degradation, discount=args.discount)
            print("\neconomics\n" + fr.to_text())
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _vehicle(args):
    from .ev import aging, drivecycle, obc, powertrain, trip
    try:
        car = powertrain.EV.preset(args.car)
        name = args.cycle
        if name in ("urban", "highway", "mixed"):
            cyc = getattr(drivecycle, name)()
        elif name.startswith("constant:"):
            cyc = drivecycle.constant(float(name.split(":")[1]), 600)
        else:
            cyc = drivecycle.from_csv(name)
        print(f"{args.car}: {car.p.mass_kg:.0f} kg, {car.p.battery_kwh:g} kWh, motor {car.motor.name} ({car.motor.peak_power_kw:.0f} kW peak)")
        print(f"0-100 km/h {car.acceleration_time(0, 100):.1f} s, top speed {car.max_speed_kmh():.0f} km/h, gradeability {car.gradeability(30):.0f} % at 30 km/h")
        print(f"cycle '{cyc.name}': " + car.simulate(cyc, t_amb=args.temp).summary())
        if args.age_years is not None:
            a = aging.AgingModel()
            kw = dict(years=args.age_years, cycles_per_day=1.0, dod=0.6, temp_c=args.temp)
            print(f"after {args.age_years:g} years: capacity {100 * (1 - a.capacity_fade(**kw)):.0f} % of new, years to 80 %: {a.years_to_eol(cycles_per_day=1.0, dod=0.6, temp_c=args.temp):.1f}")
        if args.obc:
            print(obc.design_obc(args.obc, args.grid).to_text())
        if args.trip:
            legs = [trip.Segment(*(float(x) for x in leg.split(":"))) for leg in args.trip.split(",")]
            chg = [trip.Charger(float(c.split(":")[0]), float(c.split(":")[1]), f"km{c.split(':')[0]}") for c in (args.chargers or "").split(",") if c]
            print(trip.plan_trip(car, legs, chg, t_amb=args.temp).to_text())
    except (KeyError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def _ev(args):
    from .ev import compare_policies, load_evs, plot_dashboard, plot_one_line, run_evs, to_psys
    from .power import PowerSystemError
    try:
        if os.path.exists(args.file):
            case = load_evs(args.file)
        else:
            raise OSError(f"{args.file}: no such file")
        if args.compare:
            if case.design is not None:                                  # compare the policies on the designed station
                from .ev import EvCase
                case = EvCase(run_evs(case)[1]["design"].station, case.hours, case.dt_min)
            rows, table = compare_policies(case, seed=args.seed)
            print(f"{case.station.name}: smart-charging policies on the same vehicles\n{table}")
            return 0
        text, out = run_evs(case, args.policy, args.seed, args.hours)
    except (PowerSystemError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(text)
    station = out["design"].station if "design" in out else case.station
    if args.plot:
        out["plot"](save=args.plot) if "plot" in out else plot_dashboard(out["result"], save=args.plot)
        print(f"{'design plots' if 'plot' in out else 'dashboard'} written to {args.plot}")
    if args.export and "design" in out:
        with open(args.export, "w", encoding="utf-8") as fh:
            fh.write(out["design"].to_evs())
        print(f"designed station written to {args.export}")
    if args.sld:
        plot_one_line(out["result"], save=args.sld)
        print(f"one-line diagram written to {args.sld}")
    if args.psys:
        with open(args.psys, "w", encoding="utf-8") as fh:
            fh.write(to_psys(station, out["result"]))
        print(f"distribution system written to {args.psys}")
    return 0


def _run_analyses(nl, args, plot_names, stem):
    """Run and print every non-transient analysis of a netlist (operating point, sweeps, AC, noise, transfer function, poles, impedance, loop gain, network parameters, tolerance runs)."""
    for a in nl.analyses:
        if a[0] == "op":
            print(nl.op().table())
        elif a[0] == "dc2":
            r = nl.dc()
            print(f"DC sweep of {r.xname} ({len(r.x)} values) x {r.yname} ({len(r.y)} values): {', '.join(r.names[:6])}")
        elif a[0] == "dc":
            r = nl.dc()
            print(f"DC sweep of {a[1]}: {len(r.t)} points")
            if args.plot or args.show:
                names = [n for n in plot_names if n in r] or [f"V({n})" for n in r.names[:1]]
                r.plot(*[[n] for n in names], save=f"{stem}_dc.png" if stem else None, show=args.show)
        elif a[0] == "tf":
            print(nl.tf().to_text())
        elif a[0] == "pz":
            print(nl.pz().to_text())
        elif a[0] == "sens":
            print(nl.sens().to_text())
        elif a[0] == "mc":
            mc = nl.mc()
            print(f".mc {a[1]} runs of {' '.join(a[2])}: ")
            print(mc.summary())
        elif a[0] == "worst":
            wc = nl.worst()
            print(f".worst {' '.join(a[2])}:")
            print(wc.summary() if hasattr(wc, "summary") else wc)
        elif a[0] == "sp":
            r = nl.sp()
            n = len(r.ports)
            print(f"{n}-port network parameters at {len(r.freq)} frequencies, reference {r.z0:g} ohm" + (f", written to {a[4]}" if a[4] else ""))
            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    print(f"  S{i}{j}: {r.s_db(i, j)[0]:.2f} dB at {r.freq[0]:.4g} Hz ... {r.s_db(i, j)[-1]:.2f} dB at {r.freq[-1]:.4g} Hz")
        elif a[0] == "zin":
            print(nl.zin().to_text())
        elif a[0] == "stab":
            print(nl.stab().to_text())
        elif a[0] == "noise":
            r = nl.noise()
            print(f"Noise at V({a[1]}): {r.onoise[0]:.4g} V/rtHz at {r.freq[0]:.4g} Hz, integrated {r.rms():.4g} V rms")
            top = max(r.contrib, key=lambda n: float((r.contrib[n] ** 2).sum()))
            print(f"  dominant source: {top}")
        elif a[0] == "ac":
            r = nl.ac()
            outs = [n for n in plot_names if n.startswith("V(")] or [f"V({list(r._node)[-1]})"]
            for o in outs:
                f_pk, g_pk = r.peak(o)
                lo, hi = r.corners(o)
                print(f"AC {o}: peak gain {g_pk:.2f} dB at {f_pk:.4g} Hz, "
                      f"-3 dB corners: low {lo:.4g} Hz, high {hi:.4g} Hz")
            if args.plot or args.show:
                r.plot(*outs, save=f"{stem}_ac.png" if stem else None, show=args.show)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openpe", description="OpenPE power-electronics simulator")
    from . import __version__
    ap.add_argument("--version", action="version", version=f"OpenPE {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    ex = sub.add_parser("examples", help="copy the bundled example circuits, power systems, charging stations and scripts into a folder")
    ex.add_argument("folder", nargs="?", default="openpe-examples")
    ck = sub.add_parser("check", help="find floating nodes, loops of voltage sources and unknown signal names in a netlist before simulating (exit status 1 if any)")
    ck.add_argument("netlist")
    r = sub.add_parser("run", help="simulate a netlist")
    r.add_argument("netlist")
    r.add_argument("--plot", help="save waveform plot (PNG)")
    r.add_argument("--show", action="store_true", help="open an interactive plot window")
    r.add_argument("--csv", help="export waveforms to CSV")
    r.add_argument("--summary", action="store_true", help="print mean/rms/min/max of plotted signals")
    r.add_argument("--window", type=float, help="measure over the last N seconds only")
    r.add_argument("--set", action="append", default=[], metavar="LABEL=VALUE",
                   help="override a value without editing the file, e.g. --set R1.value=4.7k --set vin=24 "
                        "(repeatable; see --list-params)")
    r.add_argument("--workers", type=int, default=1, help="run the points of a .step sweep in this many processes")
    r.add_argument("--list-params", action="store_true", help="list the adjustable values and exit")
    r.add_argument("--solve", metavar="LABEL=LO:HI[:log]",
                   help="find the value of a parameter that reaches --target, searching between LO and HI "
                        "(e.g. --solve R1.value=2:50 --target \"overshoot V(b)=20\")")
    r.add_argument("--target", metavar="MEASURE=VALUE",
                   help="measurement and the value to reach, for --solve (e.g. \"max V(b)=12\")")
    r.add_argument("--save", metavar="FILE", help="with --solve: write the tuned netlist to FILE")
    r.add_argument("--sweep", metavar="LABEL=START:STOP:N[:log]",
                   help="re-run for N values of a parameter and tabulate the .measure results, "
                        "e.g. --sweep R1.value=2:50:6:log")
    pw = sub.add_parser("power", help="run power-system studies (load flow, short circuit, arc flash, ...) from a .psys file")
    pw.add_argument("file")
    pw.add_argument("--only", action="append", default=[], metavar="KIND",
                    help="run only this study (loadflow, shortcircuit, arcflash, motorstart, harmonics, stability, contingency, pvcurve); repeatable")
    pw.add_argument("--plot", metavar="PNG", help="save the one-line diagram")
    pw.add_argument("--show", action="store_true", help="open the one-line diagram in a window")
    ev = sub.add_parser("ev", help="simulate an EV charging station from a .evs file (chargers, storage, solar, distribution)")
    ev.add_argument("file")
    ev.add_argument("--policy", choices=["fcfs", "equal", "urgency", "tou"], help="smart-charging policy (default: from the file)")
    ev.add_argument("--compare", action="store_true", help="run all four policies on the same vehicles and tabulate")
    ev.add_argument("--seed", type=int, help="random seed for the vehicle arrivals")
    ev.add_argument("--hours", type=float, help="simulated hours")
    ev.add_argument("--plot", metavar="PNG", help="save the dashboard")
    ev.add_argument("--sld", metavar="PNG", help="save the one-line diagram at the peak")
    ev.add_argument("--psys", metavar="FILE", help="write the distribution system as a .psys file")
    ev.add_argument("--export", metavar="FILE", help="for a design brief: write the designed station as a .evs file you can tune and simulate")
    vh = sub.add_parser("vehicle", help="electric-vehicle powertrain: consumption and range on a drive cycle, performance figures, ageing, on-board charger, trip plan")
    vh.add_argument("--car", default="sedan", help="preset: compact, sedan, suv, van")
    vh.add_argument("--cycle", default="mixed", help="urban, highway, mixed, constant:KMH, or a CSV file (time_s, speed_kmh[, grade_percent])")
    vh.add_argument("--temp", type=float, default=25.0, help="ambient temperature in C")
    vh.add_argument("--age-years", type=float, help="also report the range after this many years (1 cycle per day at 60 percent depth, 25 C unless --temp)")
    vh.add_argument("--obc", type=float, metavar="KW", help="size an on-board charger of this power (--grid selects the supply)")
    vh.add_argument("--grid", default="1ph230", help="1ph230, 1ph120, 3ph400, 3ph208")
    vh.add_argument("--trip", metavar="KM:KMH,...", help="route as distance:speed legs, e.g. 150:110,50:80; chargers with --chargers")
    vh.add_argument("--chargers", metavar="KM:KW,...", help="charger positions and powers along the route")
    so = sub.add_parser("solar", help="solar power: energy yield of a photovoltaic system, a day, a year, or a module's I-V curves")
    so.add_argument("--lat", type=float, default=48.0, help="latitude in degrees (south negative)")
    so.add_argument("--lon", type=float, default=11.0, help="longitude in degrees (east positive)")
    so.add_argument("--tz", type=float, default=1.0, help="time zone offset from UTC in hours")
    so.add_argument("--kwp", type=float, default=10.0, help="array size in kWp")
    so.add_argument("--tilt", type=float, help="module tilt in degrees (default: the latitude)")
    so.add_argument("--azimuth", type=float, default=180.0, help="degrees from north; 180 faces south")
    so.add_argument("--tracking", choices=["fixed", "single_axis"], default="fixed")
    so.add_argument("--day", type=int, default=172, help="day of the year for the daily simulation (172 = 21 June)")
    so.add_argument("--sky", type=float, default=1.0, help="mean cloud multiplier for the day (1 clear, 0.5 cloudy)")
    so.add_argument("--annual", action="store_true", help="simulate a year")
    so.add_argument("--climate", choices=["sunny", "temperate", "cloudy", "tropical"], default="temperate")
    so.add_argument("--optimize", action="store_true", help="find the tilt that maximises the annual energy")
    so.add_argument("--curves", action="store_true", help="print the I-V curve summary of the module (--voc --isc --vmp --imp --cells)")
    so.add_argument("--voc", type=float, default=37.8)
    so.add_argument("--isc", type=float, default=8.9)
    so.add_argument("--vmp", type=float, default=30.5)
    so.add_argument("--imp", type=float, default=8.2)
    so.add_argument("--cells", type=int, default=60)
    so.add_argument("--plot", metavar="PNG", help="save the plot (day, year or module curves)")
    pv = sub.add_parser("pv", help="detailed solar plant study on hourly weather: design, loss tree, P50/P90, economics (see --help)")
    pv.add_argument("--library", action="store_true", help="list the built-in modules and inverters")
    pv.add_argument("--weather", metavar="FILE", help="hourly weather: .epw, PVGIS or generic .csv (default: a synthetic typical year)")
    pv.add_argument("--lat", type=float, help="latitude (synthetic weather, or a csv without a header)")
    pv.add_argument("--lon", type=float)
    pv.add_argument("--tz", type=float)
    pv.add_argument("--climate", choices=["sunny", "temperate", "cloudy", "tropical"], default="temperate")
    pv.add_argument("--seed", type=int, default=1)
    pv.add_argument("--module", default="Generic 550 W mono", help="module name from the library, or a .PAN file")
    pv.add_argument("--inverter", default="Generic 100 kW", help="inverter name from the library, or an .OND file")
    pv.add_argument("--kwp", type=float, default=100.0, help="target array size (the design rounds to whole strings and inverters)")
    pv.add_argument("--dc-ac", type=float, default=1.2)
    pv.add_argument("--tmin", type=float, default=-10.0, help="coldest ambient temperature for the string sizing")
    pv.add_argument("--tilt", type=float)
    pv.add_argument("--azimuth", type=float, default=None, help="degrees from north (default 180 north of the equator, 0 south)")
    pv.add_argument("--tracking", choices=["fixed", "single_axis"], default="fixed")
    pv.add_argument("--gcr", type=float, help="ground coverage ratio for row shading (default: from the row pitch design)")
    pv.add_argument("--layout", choices=["linear", "landscape", "portrait"], default="landscape")
    pv.add_argument("--albedo", type=float, default=0.2)
    pv.add_argument("--soiling", type=float, default=0.02)
    pv.add_argument("--horizon", metavar="AZ:EL,...", help="horizon profile, e.g. 90:5,180:12,270:4")
    pv.add_argument("--no-design", action="store_true", help="do not print the array design and bill of materials")
    pv.add_argument("--report", metavar="HTML", help="write a one-page report")
    pv.add_argument("--plot", metavar="PNG", help="save the loss-tree chart")
    pv.add_argument("--finance", action="store_true", help="economics (LCOE, NPV, IRR, payback) with a load profile")
    pv.add_argument("--load", choices=["residential", "commercial", "industrial", "flat"], default="commercial")
    pv.add_argument("--load-kwh", type=float, help="annual consumption (default: 1.2 x the production)")
    pv.add_argument("--capex", type=float, default=850.0, help="plant cost per kWp (modules, structure, installation)")
    pv.add_argument("--import-price", type=float, default=0.25)
    pv.add_argument("--export-price", type=float, default=0.07, help="0 or negative: net metering at the import price")
    pv.add_argument("--battery-kwh", type=float, default=0.0)
    pv.add_argument("--discount", type=float, default=0.06)
    op = sub.add_parser("optics", help="optoelectronics design: LED operating point, LED string and driver, flicker, lighting, optical link budget, receiver")
    op.add_argument("what", choices=["led", "string", "driver", "flicker", "lighting", "link", "receiver"])
    op.add_argument("file", nargs="?", help="flicker: a netlist to simulate")
    op.add_argument("--color", default="white", help="led, string: red green blue white amber uv ir850 ir940 laser")
    op.add_argument("--current", default="20m", help="LED current (SPICE suffixes allowed)")
    op.add_argument("--tj", type=float, default=25.0, help="junction temperature for the led operating point")
    op.add_argument("--vs", type=float, default=12.0, help="supply or input voltage")
    op.add_argument("--leds", type=int, help="string: LEDs wanted in total")
    op.add_argument("--fsw", default="200k", help="driver: switching frequency")
    op.add_argument("--signal", help="flicker: the light signal to analyse, e.g. 'lumen(O1)'")
    op.add_argument("--window", help="flicker: analysis window as T0:T1 in seconds (default: the last half)")
    op.add_argument("--flux", type=float, default=800.0, help="lighting: lumens per luminaire")
    op.add_argument("--half-angle", type=float, default=60.0, help="lighting, link: half-intensity angle (degrees)")
    op.add_argument("--height", type=float, default=2.5, help="lighting: mounting height above the work plane (m)")
    op.add_argument("--grid", default="4x4", help="lighting: luminaires as NXxNY")
    op.add_argument("--pitch", type=float, default=1.5, help="lighting: spacing between luminaires (m)")
    op.add_argument("--plot", metavar="PNG", help="save a figure (led curves, illuminance map)")
    op.add_argument("--tx-dbm", type=float, default=-3.0, help="link: transmitter power")
    op.add_argument("--km", type=float, default=10.0, help="link: fibre length")
    op.add_argument("--atten", type=float, default=0.35, help="link: fibre attenuation (dB/km)")
    op.add_argument("--connectors", type=int, default=2)
    op.add_argument("--splices", type=int, default=0)
    op.add_argument("--coupling-db", type=float, default=3.0)
    op.add_argument("--rate", type=float, default=1e9, help="link, receiver: bit rate (the noise bandwidth is 0.7 x rate)")
    op.add_argument("--resp", type=float, default=0.8, help="receiver: responsivity A/W")
    op.add_argument("--rf", default="10k", help="receiver: transimpedance or load resistor")
    op.add_argument("--ber", type=float, default=1e-9)
    cv = sub.add_parser("converter", help="power-converter design: sizing, stress and loss estimate, compensator design, magnetics, generated netlist, simulation")
    cv.add_argument("topology", help="buck boost buckboost sepic cuk flyback llc dab inverter inverter3")
    cv.add_argument("--vin", type=float, required=True)
    cv.add_argument("--vout", type=float, required=True, help="output voltage (rms for the inverters)")
    cv.add_argument("--iout", type=float, required=True, help="load current (rms for the inverters)")
    cv.add_argument("--fsw", default="100k", help="switching frequency")
    cv.add_argument("--ripple-i", type=float, default=0.3, help="inductor current ripple (peak to peak, fraction)")
    cv.add_argument("--ripple-v", type=float, default=0.01, help="output voltage ripple (peak to peak, fraction)")
    cv.add_argument("--rc", type=float, default=0.0, help="capacitor ESR (ohm)")
    cv.add_argument("--control", default="open", help="open | auto | pi | type2 | type3 (closed loop from the averaged model)")
    cv.add_argument("--pm", type=float, default=60.0, help="phase margin target for the compensator")
    cv.add_argument("--magnetics", action="store_true", help="design the inductor / transformer")
    cv.add_argument("--netlist", metavar="FILE", help="write the generated netlist")
    cv.add_argument("--run", action="store_true", help="simulate the generated netlist at switching level and print the result")
    cv.add_argument("--bode", metavar="PNG", help="plot the plant, compensator and loop gain (topologies with an averaged model)")
    cv.add_argument("--efficiency", action="store_true", help="estimated efficiency at 10 / 25 / 50 / 75 / 100 % load")
    sub.add_parser("blocks", help="list control block types")
    fw = sub.add_parser("firmware", help="firmware package (C controller, HAL header, ISR skeleton, host test, CPU / memory budget) from the control blocks of a netlist")
    fw.add_argument("netlist", nargs="?")
    fw.add_argument("--dt", default="50u", help="control period (s), default 50u")
    fw.add_argument("--mcu", default="generic-cortex-m4f-168MHz", help="MCU profile (see --list-mcus)")
    fw.add_argument("--fixed", metavar="I.F", help="fixed-point Q-format as int_bits.frac_bits, e.g. 1.14 (needs Fixed* blocks: FXGAIN, FXPI, FXSUM, FXQ)")
    fw.add_argument("--out", default="firmware", help="output folder")
    fw.add_argument("--name", default="ctrl")
    fw.add_argument("--budget", action="store_true", help="print the CPU / memory budget only")
    fw.add_argument("--list-mcus", action="store_true")
    rt = sub.add_parser("rtos", help="real-time schedulability of control tasks: utilisation, worst-case response times, simulated jitter")
    rt.add_argument("tasks", nargs="+", metavar="NAME:PERIOD:WCET[:PRIORITY]", help="e.g. current:50u:18u:3 speed:1m:60u:2 (priority defaults to rate-monotonic)")
    rt.add_argument("--duration", default="50m", help="simulated time for the jitter run")
    vl = sub.add_parser("vlsi", help="VLSI / ULSI tools: technology scaling table, static timing and power of a Verilog design")
    vl.add_argument("what", choices=["scaling", "timing", "atpg", "place", "age"])
    vl.add_argument("file", nargs="?", help="structural Verilog file (timing)")
    vl.add_argument("--top", help="top module")
    vl.add_argument("--node", default="65nm")
    vl.add_argument("--clock-ps", type=float, default=1000.0, help="clock period for slack (ps)")
    vl.add_argument("--years", type=float, default=10.0, help="ageing study: years of stress")
    vl.add_argument("--temp", type=float, default=105.0, help="ageing study: junction temperature in C")
    vl.add_argument("--activity", type=float, default=0.5, help="input toggle probability per cycle for the power estimate")
    bn = sub.add_parser("bench", help="time the solver on a few reference workloads (steps per second)")
    bn.add_argument("--quick", action="store_true", help="shorter runs")
    vd = sub.add_parser("validate", help="check the solver against closed-form references (exit status 1 if any case is out of tolerance)")
    vd.add_argument("--ngspice", action="store_true", help="also compare with ngspice on the same circuits (needs ngspice on PATH)")
    gui = sub.add_parser("gui", help="start OpenPE Studio, the desktop GUI (default)")
    gui.add_argument("netlist", nargs="?", help="netlist to open")
    ed = sub.add_parser("editor", help="start the drag-and-drop schematic editor in a browser")
    ed.add_argument("--port", type=int, default=8765)
    ed.add_argument("--host", default="127.0.0.1")
    ed.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    if argv is None:
        argv = sys.argv[1:]
    if not argv:                      # no command: start the desktop GUI
        print("No command given - starting OpenPE Studio (desktop GUI). "
              "Other commands: 'editor', 'run <file.net>', '-h' for help.")
        argv = ["gui"]
    args = ap.parse_args(argv)

    if args.cmd == "gui":
        try:
            from .apps.gui import main as gui_main
        except ImportError as exc:
            print(f"Desktop GUI unavailable: {exc}\nStarting the browser-based schematic editor instead.",
                  file=sys.stderr)
            from .apps.server import serve
            serve()
            return 0
        return gui_main(args.netlist)

    if args.cmd == "editor":
        from .apps.server import serve
        serve(args.host, args.port, open_browser=not args.no_browser)
        return 0

    if args.cmd == "rtos":
        from .embedded import scheduler
        from .formats.netlist import _num
        try:
            ts = []
            for spec in args.tasks:
                f = spec.split(":")
                ts.append(scheduler.Task(f[0], _num(f[1]), _num(f[2]), int(f[3]) if len(f) > 3 else 1))
            if not any(len(s.split(":")) > 3 for s in args.tasks):
                ts = scheduler.rate_monotonic(ts)
            an = scheduler.analyze(ts)
            print(an.to_text())
            print(scheduler.simulate(ts, _num(args.duration)).to_text())
        except (ValueError, IndexError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        return 0 if an.schedulable else 1
    if args.cmd == "firmware":
        from .embedded import firmware, timing
        from .core.units import parse_value
        if args.list_mcus:
            for m in timing.MCUS.values():
                print(f"{m.name:<30}{m.clock_hz / 1e6:7.0f} MHz  {'FPU' if m.has_fpu else 'no FPU'}  RAM {m.ram_kb:g} kB  flash {m.flash_kb:g} kB  {m.note}")
            return 0
        if not args.netlist:
            print("error: give a netlist", file=sys.stderr)
            return 2
        from .formats.netlist import load
        nl = load(args.netlist)
        mcu, dt = timing.get_mcu(args.mcu), parse_value(args.dt)
        fixed = None
        if args.fixed:
            from .embedded.fixedpoint import QFormat
            ib, fb = (int(x) for x in args.fixed.split("."))
            fixed = QFormat(ib, fb)
        if args.budget:
            print(timing.report(nl.circuit, mcu, dt, fixed=fixed is not None))
            return 0
        files = firmware.generate(args.out, nl.circuit, dt, mcu, name=args.name, fixed=fixed)
        print(f"firmware written to {args.out}: {', '.join(files)}")
        print(files["BUDGET.txt"] and open(files["BUDGET.txt"]).read())
        return 0

    if args.cmd == "vlsi":
        from .vlsi import tech
        if args.what == "age":
            from .vlsi import reliability
            t = tech.get(args.node)
            d = reliability.delay_degradation(t, args.years, args.temp)
            print(f"{args.node}, {args.years:g} years at {args.temp:g} C: dVth NBTI {d.dvth_nbti_mv:.1f} mV, HCI {d.dvth_hci_mv:.1f} mV, delay +{d.delay_increase_percent:.1f} % (fmax -{d.fmax_loss_percent:.1f} %)")
            return 0
        if args.what == "scaling":
            print(f"{'node':<8}{'Vdd':>6}{'FO4 ps':>9}{'Mgates/mm2':>12}{'E/switch fJ':>13}{'Lcrit um':>10}")
            for r in tech.scaling_table():
                print(f"{r[0]:<8}{r[1]:6.2f}{r[2]:9.2f}{r[3]:12.2f}{r[4]:13.3f}{r[5]:10.1f}")
            return 0
        if not args.file:
            print("error: give a Verilog file", file=sys.stderr)
            return 2
        from .vlsi import cells, logic, power, sta
        nlist = logic.parse_verilog(open(args.file).read(), args.top)
        if args.what == "atpg":
            from .vlsi import dft
            r = dft.generate_tests(nlist)
            print(f"{nlist.name}: {r.total} stuck-at faults, {len(r.patterns)} patterns ({len(dft.compact(nlist, r.patterns))} after compaction), "
                  f"coverage of testable faults {100 * r.coverage:.1f} %, {len(r.redundant)} redundant, {len(r.aborted)} aborted")
            return 0
        if args.what == "place":
            from .vlsi import placement
            p = placement.place(nlist)
            print(f"{nlist.name}: {nlist.gate_count} cells on {p.rows}x{p.cols} sites, HPWL {p.random_hpwl:.0f} -> {p.hpwl:.0f} ({100 * p.improvement:.0f} % shorter)")
            return 0
        lib = cells.CellLib(tech.get(args.node))
        rep = sta.analyze(nlist, lib, args.clock_ps * 1e-12)
        print(f"{nlist.name}: {nlist.gate_count} cells at {args.node}")
        print(rep.to_text())
        act = power.activity_probabilistic(nlist, input_prob=0.5, input_activity=args.activity)
        print(power.estimate(nlist, lib, act, 1.0 / (args.clock_ps * 1e-12)).to_text())
        return 0

    if args.cmd == "bench":
        from .verification import benchmark
        benchmark.run(quick=args.quick)
        return 0

    if args.cmd == "validate":
        from .verification import validation
        rows = validation.run()
        print(validation.report(rows))
        ok = all(c.passed for c in rows)
        if args.ngspice:
            from .verification import crossval
            if crossval.ngspice_path() is None:
                print("ngspice not found on PATH: install it (apt install ngspice) to run the cross-simulator comparison")
                return 2
            print()
            xr = crossval.run()
            print(crossval.report(xr))
            ok = ok and all(c.passed for c in xr)
        return 0 if ok else 1

    if args.cmd == "blocks":
        from .formats.netlist import BLOCK_TYPES
        print("\n".join(sorted(BLOCK_TYPES)))
        return 0

    if args.cmd == "power":
        return _power(args)
    if args.cmd == "check":
        from .formats.netlist import load
        try:
            issues = load(args.netlist).check()
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        for i in issues:
            print(i)
        print(f"{args.netlist}: " + (f"{len(issues)} problem(s) found" if issues else "no problems found"))
        return 1 if issues else 0
    if args.cmd == "ev":
        return _ev(args)
    if args.cmd == "vehicle":
        return _vehicle(args)
    if args.cmd == "solar":
        return _solar(args)
    if args.cmd == "pv":
        return _pv(args)
    if args.cmd == "optics":
        return _optics(args)
    if args.cmd == "converter":
        return _converter(args)
    if args.cmd == "examples":
        return _examples(args)

    from .analysis.designparams import apply_overrides, extract_params, params_table
    from .formats.netlist import parse
    with open(args.netlist, encoding="utf-8") as fh:
        text = fh.read()
    from .ev.io import looks_like_evs
    if looks_like_evs(text):
        args.file, args.policy, args.compare, args.seed, args.hours, args.sld, args.psys, args.export = args.netlist, None, False, None, None, None, None, None
        return _ev(args)
    from .power.io import looks_like_psys
    if looks_like_psys(text):
        args.file, args.only, args.plot, args.show = args.netlist, [], args.plot, args.show
        return _power(args)
    title = os.path.splitext(os.path.basename(args.netlist))[0]
    try:
        if args.set:
            text = apply_overrides(text, args.set)
            for a in args.set:
                print(f"  override: {a}")
        if args.list_params:
            print(params_table(extract_params(text)))
            return 0
        nl = parse(text, title=title)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for w in nl.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if args.solve:
        return _solve(text, args.solve, args.target, args.save)
    if args.sweep:
        return _sweep(text, title, args.sweep, args.window, args.csv)
    if not nl.tran and not nl.analyses:
        print("netlist has no analysis directive (.tran, .op, .dc, .ac)", file=sys.stderr)
        return 2
    plot_names = [n for g in nl.plots for n in g]
    stem = args.plot[:-4] if args.plot and args.plot.lower().endswith(".png") else args.plot
    if nl.steps and nl.analyses:                                         # a .step sweeps the analyses too: one block per parameter value
        import itertools
        text_, title_, base_ = nl.source
        names_ = [n for n, _ in nl.steps]
        for k, combo in enumerate(itertools.product(*[v for _, v in nl.steps])):
            sub_nl = parse(text_, title=title_, _overrides=dict(zip(names_, combo)), base_dir=base_, _nostep=True)
            print("--- " + ", ".join(f"{n} = {_fmt_key(v)}" for n, v in zip(names_, combo)) + " ---")
            _run_analyses(sub_nl, args, plot_names, f"{stem}_step{k}" if stem else stem)
    else:
        _run_analyses(nl, args, plot_names, stem)
    if not nl.tran:
        return 0
    if nl.steps:
        return _run_steps_cli(nl, args, stem)
    res = nl.run()
    st = res.meta["stats"]
    print(f"{nl.circuit.title}: {st['steps']} steps, {st['factorizations']} matrix factorisations, "
          f"{st['cpu_time']:.2f} s CPU")
    if res.stopped:
        sp = res.stopped
        print(f"stopped at t = {sp['time']:.6g} s: {sp['signal']} {sp['op']} {sp['level']:g} (value {sp['value']:.6g})")
    window = args.window or nl.window
    mres = res.last(window) if window else res
    if nl.losses is not None:
        try:
            lres = res.last(window) if window else res.window(res.t[-1] * 0.5)
            print(lres.loss_report(nl.losses["devices"] or None, nl.losses["input"] or None,
                                   nl.losses["output"] or None))
        except Exception as exc:
            print(f"warning: .losses: {exc}", file=sys.stderr)
    from .analysis.measures import evaluate
    merrs = {}
    for lab, v in evaluate(mres, nl.measures, merrs).items():
        print(f"  {lab:<30} = {v:.6g}")
    for lab, msg in merrs.items():
        print(f"warning: .measure {lab}: {msg}", file=sys.stderr)
    for f0, sig, nh in nl.tran.get("_four", []):
        try:
            dc, rows, thd = mres.fourier(sig, f0, nh)
            print(f"Fourier analysis of {sig} at {f0:.6g} Hz: DC {dc:.6g}, THD {100 * thd:.4g} %")
            print(f"  {'harm':>4}{'freq Hz':>12}{'amplitude':>14}{'normalised':>12}{'phase deg':>11}")
            for h, f, a, nrm, ph in rows:
                print(f"  {h:4d}{f:12.6g}{a:14.6g}{nrm:12.5f}{ph:11.2f}")
        except Exception as exc:
            print(f"warning: .four {sig}: {exc}", file=sys.stderr)
    if nl.meters:
        from .analysis.instruments import read_all, report
        readings, meter_warns = read_all(mres, nl.meters)
        for w in meter_warns:
            print(f"warning: {w}", file=sys.stderr)
        if readings:
            print(report(readings))
    if args.summary:
        mres.summary(plot_names or None)
    if args.csv:
        res.to_csv(args.csv, plot_names or None)
        print(f"  waveforms written to {args.csv}")
    if args.plot or args.show:
        res.plot(*(nl.plots or []), save=args.plot, show=args.show)
        if args.plot:
            print(f"  plot written to {args.plot}")
    return 0
