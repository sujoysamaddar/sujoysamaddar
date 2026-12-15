"""Command line: python -m openpe run circuit.net [--plot out.png] [--csv out.csv]

Also works when this file is run directly (e.g. PyCharm: right-click > Run),
and with no arguments it starts the schematic editor.
"""
import argparse
import os
import sys

if __package__ in (None, ""):
    # Executed as a plain file rather than "python -m openpe": make the
    # package importable so the relative imports below work.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import openpe  # noqa: F401
    __package__ = "openpe"



def _measure(res, spec):
    """Kept for backwards compatibility: see :func:`openpe.measures.measure`."""
    from .measures import measure
    return measure(res, spec)


def _solve(text, spec, target, save):
    """--solve LABEL=LO:HI[:log] --target "MEASURE=VALUE"."""
    from .tuning import solve_for
    from .units import parse_value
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
    from .designparams import apply_overrides, format_value, sweep_values
    from .netlist import parse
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
        for m in nl.measures:
            try:
                row[" ".join(m)] = _measure(mres, m)
            except Exception as exc:          # one bad measure must not abort the sweep
                row[" ".join(m)] = float("nan")
                print(f"warning: {' '.join(m)}: {exc}", file=sys.stderr)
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
    from . import solar as sl
    from .pv import PVModule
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


def _pv(args):
    from . import pvdb, solarfin, solarlayout, weather as wx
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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openpe", description="OpenPE power-electronics simulator")
    sub = ap.add_subparsers(dest="cmd")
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
                    help="run only this study (loadflow, shortcircuit, arcflash, motorstart, harmonics, stability); repeatable")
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
    sub.add_parser("blocks", help="list control block types")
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
            from .gui import main as gui_main
        except ImportError as exc:
            print(f"Desktop GUI unavailable: {exc}\nStarting the browser-based schematic editor instead.",
                  file=sys.stderr)
            from .server import serve
            serve()
            return 0
        return gui_main(args.netlist)

    if args.cmd == "editor":
        from .server import serve
        serve(args.host, args.port, open_browser=not args.no_browser)
        return 0

    if args.cmd == "blocks":
        from .netlist import BLOCK_TYPES
        print("\n".join(sorted(BLOCK_TYPES)))
        return 0

    if args.cmd == "power":
        return _power(args)
    if args.cmd == "ev":
        return _ev(args)
    if args.cmd == "solar":
        return _solar(args)
    if args.cmd == "pv":
        return _pv(args)

    from .designparams import apply_overrides, extract_params, params_table
    from .netlist import parse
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
    for a in nl.analyses:
        if a[0] == "op":
            print(nl.op().table())
        elif a[0] == "dc":
            r = nl.dc()
            print(f"DC sweep of {a[1]}: {len(r.t)} points")
            if args.plot or args.show:
                names = [n for n in plot_names if n in r] or [f"V({n})" for n in r.names[:1]]
                r.plot(*[[n] for n in names], save=f"{stem}_dc.png" if stem else None, show=args.show)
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
    if not nl.tran:
        return 0
    res = nl.run()
    st = res.meta["stats"]
    print(f"{nl.circuit.title}: {st['steps']} steps, {st['factorizations']} matrix factorisations, "
          f"{st['cpu_time']:.2f} s CPU")
    window = args.window or nl.window
    mres = res.last(window) if window else res
    if nl.losses is not None:
        try:
            lres = res.last(window) if window else res.window(res.t[-1] * 0.5)
            print(lres.loss_report(nl.losses["devices"] or None, nl.losses["input"] or None,
                                   nl.losses["output"] or None))
        except Exception as exc:
            print(f"warning: .losses: {exc}", file=sys.stderr)
    for m in nl.measures:
        print(f"  {' '.join(m):<30} = {_measure(mres, m):.6g}")
    if nl.meters:
        from .instruments import read_all, report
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


if __name__ == "__main__":
    sys.exit(main())
