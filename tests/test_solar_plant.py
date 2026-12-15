"""Detailed solar plant study: weather files, module/inverter library, hourly plant model with loss tree, economics, array design, grid integration."""
import math
import os

import numpy as np
import pytest

from openpe import pvdb, solarfin, solarlayout, weather
from openpe.plant import PVPlant, diffuse_row_factor, horizon_elevation, iam_ashrae, row_shading_fraction
from openpe.power import PowerSystem, ShortCircuit, TransientStability, load_flow, parse_psys
from openpe.power.pvstudy import hosting_capacity, pv_day_study

ROOT = os.path.join(os.path.dirname(__file__), "..")


@pytest.fixture(scope="module")
def wx():
    return weather.synthetic(48.1, 11.6, 1, "temperate", seed=1)


def plant(**kw):
    base = dict(module=pvdb.module("550 W mono"), inverter=pvdb.inverter("100 kW"), n_series=24, n_strings=10, n_inverters=1, tilt=25)
    base.update(kw)
    return PVPlant(**base)


# ---------------------------------------------------------------- weather
def test_synthetic_year_is_physical(wx):
    assert wx.ghi.shape == (8760,) and wx.check() == []
    assert 900 < wx.ghi.sum() / 1000 < 1400 and wx.ghi.max() < 1200
    z, _ = wx.solar_position()
    assert wx.ghi[z > 90].max() == 0
    m = wx.monthly()
    assert m["ghi"][5] > 3 * m["ghi"][11] and m["temp"][6] > m["temp"][0] + 10
    assert np.allclose(weather.synthetic(48.1, 11.6, 1, "temperate", seed=1).ghi, wx.ghi)             # seeded
    assert not np.allclose(weather.synthetic(48.1, 11.6, 1, "temperate", seed=2).ghi, wx.ghi)
    assert weather.synthetic(48, 11, 1, "sunny").ghi.sum() > weather.synthetic(48, 11, 1, "cloudy").ghi.sum()
    south = weather.synthetic(-34, 18, 2, "temperate")                                                # seasons flip
    assert south.monthly()["ghi"][0] > south.monthly()["ghi"][5]


def test_epw_roundtrip(wx, tmp_path):
    f = tmp_path / "x.epw"
    weather.write_epw(wx, str(f))
    r = weather.read_epw(str(f))
    assert (r.lat, r.lon, r.tz) == (48.1, 11.6, 1.0)
    assert np.abs(r.ghi - wx.ghi).max() < 0.51 and np.abs(r.temp - wx.temp).max() < 0.06 and r.check() == []
    assert weather.load(str(f)).ghi.sum() == pytest.approx(r.ghi.sum())
    (tmp_path / "bad.epw").write_text("nonsense\n")
    with pytest.raises(ValueError, match="EPW"):
        weather.read_epw(str(tmp_path / "bad.epw"))


def test_pvgis_style_csv_and_ghi_only(wx, tmp_path):
    f = tmp_path / "p.csv"
    rows = ["Latitude (decimal degrees): 48.1", "Longitude (decimal degrees): 11.6", "Elevation (m): 520", "",
            "time,T2m,G(h),Gb(n),Gd(h),WS10m"]
    rows += [f"2015{k:04d},{wx.temp[k]:.1f},{wx.ghi[k]:.1f},{wx.dni[k]:.1f},{wx.dhi[k]:.1f},{wx.wind[k]:.1f}" for k in range(8760)]
    f.write_text("\n".join(rows) + "\n\nG(h): global\n")
    r = weather.read_csv(str(f))
    assert (r.lat, r.lon, r.elevation, r.tz) == (48.1, 11.6, 520.0, 1)
    assert np.abs(r.ghi - wx.ghi).max() < 0.06
    g = tmp_path / "g.csv"                                       # only GHI and temperature: DNI and DHI are derived
    g.write_text("ghi,temp\n" + "\n".join(f"{wx.ghi[k]:.1f},{wx.temp[k]:.1f}" for k in range(8760)) + "\n")
    r2 = weather.read_csv(str(g), lat=48.1, lon=11.6, tz=1)
    assert r2.dni.sum() > 0 and r2.check() == []
    with pytest.raises(ValueError, match="lat"):
        weather.read_csv(str(g))
    h = tmp_path / "short.csv"
    h.write_text("ghi,temp\n1,2\n3,4\n")
    with pytest.raises(ValueError, match="8760"):
        weather.read_csv(str(h), lat=1, lon=1)


# ---------------------------------------------------------------- library
def test_every_library_module_fits_and_inverters_match_their_efficiency():
    for m in pvdb.MODULES.values():
        mod = m.pv_module()
        assert mod.mpp()[2] == pytest.approx(m.pmax, rel=0.01), m.name
        gamma = (mod.mpp(1000, 45)[2] / mod.mpp(1000, 25)[2] - 1) / 20
        assert -0.0065 < gamma < -0.002, m.name
    for i in pvdb.INVERTERS.values():
        e = [i.efficiency_at(x) for x in (0.05, 0.1, 0.3, 0.5, 1.0)]
        euro = 0.03 * e[0] + 0.06 * e[1] + 0.13 * 0.5 * (e[1] + e[2]) + 0.10 * e[2] + 0.48 * e[3] + 0.20 * e[4]
        assert max(e) == pytest.approx(i.eff_max, abs=0.004) and euro == pytest.approx(i.eff_euro, abs=0.006), i.name
    with pytest.raises(KeyError, match="matches"):
        pvdb.module("550 W")
    with pytest.raises(KeyError):
        pvdb.inverter("nothing")


def test_pan_and_ond_readers(tmp_path):
    pan = tmp_path / "Test.PAN"
    pan.write_text("PVObject_=pvModule\n  Model=TestMod 450\n  Width=1.040\n  Height=2.094\n  NCelS=72\n  NCelP=2\n  Isc=11.5\n  Voc=49.5\n"
                   "  Imp=10.85\n  Vmp=41.5\n  muISC=5.7\n  muVocSpec=-138.6\n  muPmpReq=-0.35\n  BifacialityFactor=0.7\n")
    m = pvdb.read_pan(str(pan))
    assert (m.cells, m.voc, m.isc) == (72, 49.5, 11.5)
    assert m.gamma == pytest.approx(-0.0035) and m.kv == pytest.approx(-0.1386 / 49.5, rel=1e-3) and m.ki == pytest.approx(0.0057 / 11.5, rel=1e-3)
    assert m.bifaciality == 0.7 and m.pmax == pytest.approx(450.3, abs=0.1)
    ond = tmp_path / "Inv.OND"
    ond.write_text("PVObject_=pvGInverter\n  Model=Test 50\n  PNomConv=50.0\n  VMppMin=550\n  VMPPMax=1450\n  VAbsMax=1500\n  IMaxDC=120\n  NbMPPT=6\n  EfficEuro=98.4\n  EfficMax=98.8\n")
    i = pvdb.read_ond(str(ond))
    assert (i.pac_kw, i.vmin_mppt, i.n_mppt) == (50.0, 550.0, 6) and i.eff_euro == pytest.approx(0.984)
    (tmp_path / "empty.PAN").write_text("nothing\n")
    with pytest.raises(ValueError):
        pvdb.read_pan(str(tmp_path / "empty.PAN"))


# ---------------------------------------------------------------- plant model
def test_row_shading_geometry():
    assert row_shading_fraction(np.array([60.0]), np.array([180.0]), 180, 30, 0.4)[0] == 0.0           # high sun: none
    low = row_shading_fraction(np.array([8.0]), np.array([180.0]), 180, 30, 0.4)[0]
    assert 0.3 < low <= 1.0
    # a closer pitch (larger gcr) shades more; sun behind the module: no row shading is reported
    assert row_shading_fraction(np.array([15.0]), np.array([180.0]), 180, 30, 0.6)[0] > row_shading_fraction(np.array([15.0]), np.array([180.0]), 180, 30, 0.3)[0]
    assert row_shading_fraction(np.array([15.0]), np.array([0.0]), 180, 30, 0.6)[0] == 0.0
    # closed form: shaded fraction = 1 - 1/(gcr (cos b + sin b cot a)); b = 30, a = 20 deg
    b, a, g = math.radians(30), math.radians(20), 0.5
    assert row_shading_fraction(np.array([20.0]), np.array([180.0]), 180, 30, g)[0] == pytest.approx(1 - 1 / (g * (math.cos(b) + math.sin(b) / math.tan(a))))
    assert diffuse_row_factor(30, 0.6) < diffuse_row_factor(30, 0.3) < 1.0 and diffuse_row_factor(0, 0.5) == 1.0


def test_iam_and_horizon():
    assert iam_ashrae(np.array([1.0]))[0] == 1.0 and iam_ashrae(np.array([0.5]))[0] == pytest.approx(0.95)
    assert iam_ashrae(np.array([0.0]))[0] == 0.0
    h = horizon_elevation(np.array([0, 90, 180, 270, 350]), [(90, 10), (180, 20)])
    assert h[1] == pytest.approx(10) and h[2] == pytest.approx(20) and 0 <= h[0] <= 20
    assert np.all(horizon_elevation(np.arange(0, 360, 30.0), None) == 0)


def test_loss_tree_is_consistent(wx):
    r = plant(gcr=0.45).run(wx)
    labels = [t[0] for t in r.tree]
    assert labels[0].startswith("Global horizontal") and labels[-1] == "Availability"
    for (_, v, d, f), (_, vp, *_) in zip(r.tree[1:], r.tree[:-1]):
        assert d == pytest.approx(v - vp) and f == pytest.approx(v / vp - 1) if vp else True
    assert r.tree[-1][1] == pytest.approx(r.annual_kwh) and r.monthly_kwh.sum() == pytest.approx(r.annual_kwh)
    assert r.specific_yield == pytest.approx(r.annual_kwh / plant().kwp)
    assert 0.75 < r.performance_ratio < 0.92 and 900 < r.specific_yield < 1200
    assert r.hourly["p_grid"].max() <= plant().ac_kw + 1e-9
    assert np.all(r.hourly["p_grid"][wx.ghi == 0] == 0)
    p, s = r.p_values()
    assert p[50] > p[75] > p[90] > p[95] > p[99] and p[50] == pytest.approx(r.annual_kwh)
    assert s == pytest.approx(math.sqrt(sum(v * v for v in r.sigma.values())))
    assert "loss tree" in r.to_text() and "P90" in r.to_text()
    life = r.lifetime_kwh(25)
    assert life[0] == pytest.approx(r.annual_kwh) and life[-1] == pytest.approx(r.annual_kwh * (1 - plant().module.degradation) ** 24)


def test_design_choices_move_the_yield_the_right_way(wx):
    y = lambda **kw: plant(**kw).run(wx).annual_kwh                                                 # noqa: E731
    base = y(gcr=0.45)
    assert y() > base                                                                                   # row shading costs energy
    assert y(gcr=0.7) < y(gcr=0.45) < y(gcr=0.3)
    assert y(gcr=0.7, layout="portrait") < y(gcr=0.7, layout="landscape") < y(gcr=0.7, layout="linear")
    assert y(horizon=[(90, 10), (180, 25), (270, 10)]) < y()
    assert y(soiling=0.06) < y(soiling=0.02) < y(soiling=0.0)
    assert y(soiling=[0.0] * 6 + [0.1] * 6) < y(soiling=0.0)
    assert y(tilt=0) < y() and y(azimuth=90.0) < y() and y(azimuth=0.0) < y(azimuth=90.0)               # facing north is worst
    assert y(tracking="single_axis") > 1.1 * y()
    assert y(albedo=0.6) > y(albedo=0.1)
    assert y(snow=0.05) < y()
    assert y(availability=0.05) < y()
    assert y(mismatch=0.05) < y()


def test_bifacial_gain_and_inverter_limits(wx):
    mono = plant(gcr=0.4).run(wx)
    bif = plant(module=pvdb.module("550 W bifacial"), gcr=0.4).run(wx)
    gain = bif.annual_kwh / mono.annual_kwh - 1
    assert 0.03 < gain < 0.13
    assert not any("Bifacial" in t[0] for t in mono.tree) and any("Bifacial" in t[0] for t in bif.tree)
    assert plant(module=pvdb.module("550 W bifacial"), albedo=0.5, gcr=0.4).run(wx).annual_kwh > bif.annual_kwh
    over = plant(n_strings=20).run(wx)                                                                   # DC/AC 4.8 ... a small inverter clips a lot
    assert over.clipped_kwh > 0.2 * over.annual_kwh
    assert plant(n_strings=10).run(wx).clipped_kwh < 0.05 * mono.annual_kwh
    with pytest.raises(ValueError):
        plant(tracking="dual")
    with pytest.raises(ValueError):
        plant(gcr=1.4)


def test_run_years_and_report(wx, tmp_path):
    ws = weather.synthetic_years(4, lat=48.1, lon=11.6, tz=1, climate="temperate", seed=5)
    res, sd = plant().run_years(ws)
    assert len(res) == 4 and 0.0 < sd < 0.1
    html = tmp_path / "r.html"
    res[0].to_html(str(html))
    text = html.read_text()
    assert "<img src=\"data:image/png;base64," in text and "P90" in text and "Loss tree" in text
    fig = res[0].plot_tree(save=str(tmp_path / "t.png"))
    assert fig is not None and (tmp_path / "t.png").stat().st_size > 5000


# ---------------------------------------------------------------- economics
def test_dispatch_balances_energy_and_battery_helps():
    load = solarfin.load_profile("residential", 5000.0)
    hour = np.tile(np.arange(24), 365)
    pv = np.where((hour >= 9) & (hour <= 15), 2.0, 0.0) + np.where(hour == 12, 3.0, 0.0)
    f0 = solarfin.dispatch(pv, load)
    assert np.allclose(f0["direct"] + f0["export"], pv) and np.allclose(f0["direct"] + f0["import"], load)
    bat = solarfin.BatterySpec(kwh=10, kw=5)
    f1 = solarfin.dispatch(pv, load, bat)
    assert np.allclose(f1["direct"] + f1["charge"] + f1["export"], pv) and np.allclose(f1["direct"] + f1["import"] + f1["discharge"], load)
    assert f1["import"].sum() < f0["import"].sum() and f1["export"].sum() < f0["export"].sum()
    assert f1["soc"].min() >= bat.soc_min * bat.kwh - 1e-9 and f1["soc"].max() <= bat.kwh + 1e-9
    assert f1["charge"].max() <= bat.kw + 1e-9 and f1["discharge"].max() <= bat.kw + 1e-9
    eta = math.sqrt(bat.efficiency)                                  # the stored energy follows the charge and discharge flows through the one-way losses
    assert f1["soc"][-1] - bat.soc_min * bat.kwh == pytest.approx(f1["charge"].sum() * eta - f1["discharge"].sum() / eta, rel=1e-6)
    assert solarfin.load_profile("flat", 1000).sum() == pytest.approx(1000) and solarfin.load_profile("commercial", 1000).std() > 0
    with pytest.raises(ValueError):
        solarfin.load_profile("nuclear")


def test_finance_metrics_are_consistent(wx):
    r = plant(gcr=0.4).run(wx)
    pv = r.hourly["p_grid"]
    load = solarfin.load_profile("commercial", 1.2 * r.annual_kwh)
    cap = solarfin.Capex(per_kwp=850, kwp=r.plant.kwp, inverter_per_kw=55, ac_kw=r.plant.ac_kw)
    tar = solarfin.Tariff(import_price=0.25, export_price=0.07)
    f = solarfin.analyze(pv, load, cap, tar, degradation=0.005, discount=0.06)
    assert f.capex == pytest.approx(cap.total) and f.cashflow[0] == pytest.approx(-cap.total)
    assert f.npv == pytest.approx(float(np.sum(f.cashflow / 1.06 ** np.arange(26))))
    assert f.irr is not None and float(np.sum(f.cashflow / (1 + f.irr) ** np.arange(26))) == pytest.approx(0.0, abs=1e-3 * cap.total)
    assert (f.npv > 0) == (f.irr > 0.06)
    assert 0 < f.payback < f.discounted_payback < 25 and 0.03 < f.lcoe < 0.2
    assert 0 < f.self_consumption <= 1 and 0 < f.self_sufficiency <= 1
    assert f.year1["production"] == pytest.approx(pv.sum()) and f.bill_with < f.bill_without
    dear = solarfin.analyze(pv, load, solarfin.Capex(per_kwp=2500, kwp=cap.kwp, inverter_per_kw=55, ac_kw=cap.ac_kw), tar)
    assert dear.npv < f.npv and dear.payback > f.payback
    nm = solarfin.analyze(pv, load, cap, solarfin.Tariff(import_price=0.25, export_price=None))
    assert nm.npv > f.npv                                                                                # exports credited at the retail price
    sub = solarfin.analyze(pv, load, solarfin.Capex(per_kwp=850, kwp=cap.kwp, inverter_per_kw=55, ac_kw=cap.ac_kw, subsidy=20000), tar, degradation=0.005)
    assert sub.npv == pytest.approx(f.npv + 20000, rel=1e-6)
    bat = solarfin.analyze(pv, load, cap, tar, battery=solarfin.BatterySpec(kwh=200, kw=100))
    assert bat.self_consumption > f.self_consumption and bat.capex > f.capex
    dem = solarfin.analyze(pv, load, cap, solarfin.Tariff(import_price=0.25, export_price=0.07, demand_per_kw_month=10.0))
    assert dem.bill_without > f.bill_without
    with pytest.raises(ValueError):
        solarfin.analyze(pv[:100], load, cap, tar)
    assert "NPV" in f.to_text()


# ---------------------------------------------------------------- array design
def test_string_sizing_respects_the_voltage_limits():
    m, i = pvdb.module("550 W mono"), pvdb.inverter("100 kW")
    sz = solarlayout.size_strings(m, i, t_min=-15, t_max=70)
    mod = m.pv_module()
    assert sz.n_max * mod.voc_at(1000, -15) <= min(i.vmax_dc, m.vmax_system) < (sz.n_max + 1) * mod.voc_at(1000, -15)
    assert sz.n_min * mod.mpp(1000, 70)[0] >= i.vmin_mppt and (sz.n_min - 1) * mod.mpp(1000, 70)[0] < i.vmin_mppt
    assert sz.n_min <= sz.n_best <= sz.n_max and sz.feasible
    colder = solarlayout.size_strings(m, i, t_min=-40, t_max=70)
    assert colder.n_max < sz.n_max
    with pytest.raises(ValueError):
        solarlayout.design_array(pvdb.module("189 W"), pvdb.inverter("5 kW res"), kwp_target=10)           # 189 W thin film Voc 90 V x strings never fits the window


def test_array_design_and_cables():
    d = solarlayout.design_array(pvdb.module("550 W mono"), pvdb.inverter("100 kW"), kwp_target=500, dc_ac=1.2, t_min=-15, lat=48)
    assert d.n_modules == d.n_series * d.n_strings and d.kwp == pytest.approx(d.n_modules * 0.5518, rel=1e-3)
    assert abs(d.kwp - 500) / 500 < 0.1 and 1.0 <= d.dc_ac <= 1.5
    assert d.sizing.n_min <= d.n_series <= d.sizing.n_max and 0.15 < d.gcr < 0.9 and d.pitch > 2.0 and d.land_m2 > d.n_modules * 2
    assert d.capex() == pytest.approx(sum(q * p for _, q, _, p in d.bom)) and d.capex() > 0
    p = d.plant(azimuth=180)
    assert p.kwp == pytest.approx(d.kwp) and p.n_inverters == d.n_inverters and p.gcr == d.gcr
    for current, length, volts in ((14.0, 40.0, 1000.0), (200.0, 80.0, 1000.0), (30.0, 150.0, 400.0)):
        a, drop, runs = solarlayout.cable_size(current, length, volts, 0.01, "cu")
        assert drop <= 0.01 and solarlayout.AMPACITY[a] >= 1.25 * current / runs
        smaller = [x for x in solarlayout.STD_AREAS if x < a]
        if smaller and runs == 1:
            s = smaller[-1]
            assert solarlayout.AMPACITY[s] < 1.25 * current or 2 * solarlayout.RHO["cu"] * length / s * current / volts > 0.01
    assert solarlayout.cable_size(1e5, 1000, 400, 0.01, "cu", max_parallel=2)[0] is None
    assert "bill of materials" in d.to_text()
    flat, g_flat = solarlayout.row_pitch(2.28, 25, 48)
    assert g_flat < solarlayout.row_pitch(2.28, 25, 20)[1] and solarlayout.row_pitch(2.28, 10, 48)[1] > g_flat     # more south or flatter: closer rows
    assert flat > 2.28 * math.cos(math.radians(25))


# ---------------------------------------------------------------- grid integration
def feeder():
    ps = PowerSystem("feeder", base_mva=10, freq=50)
    ps.add_bus("GRID", kv=11)
    ps.add_bus("MV", kv=11)
    ps.add_bus("LV", kv=0.4)
    ps.add_utility("U", "GRID", mva_sc=200, xr=8)
    ps.add_line("L1", "GRID", "MV", r=0.5, x=0.7, unit="ohm")
    ps.add_transformer("T1", "MV", "LV", mva=1.0, z_pct=5, xr=6)
    ps.add_load("L", "LV", mw=0.5, mvar=0.15)
    return ps


def test_pv_in_the_load_flow_and_short_circuit():
    ps = feeder()
    base = ShortCircuit(ps).fault("LV", "3ph").i_ka
    lf0 = load_flow(ps)
    ps.add_pv("PV1", "LV", 0.4, pf=1.0, mva=0.5, fault_pu=1.2, harmonics=True)
    lf = load_flow(ps)
    assert lf.converged and lf.bus("LV").p_gen == pytest.approx(0.4)
    assert lf.branch("T1").p_from == pytest.approx(lf0.branch("T1").p_from - 0.4, abs=0.01)           # the transformer imports 0.4 MW less
    assert lf.total_loss[0] < lf0.total_loss[0]
    sc = ShortCircuit(ps).fault("LV", "3ph")
    extra = sc.i_ka - base
    assert extra == pytest.approx(1.2 * 0.5 / (math.sqrt(3) * 0.4), rel=0.15)                         # 1.2 x rated current of the inverters
    assert "PV1_h" in ps.harmonic_sources and ps.generators["PV1"].inverter_based
    ts = TransientStability(ps)                                                                          # inverters are not swing machines
    assert "PV1" not in ts.m_names
    pf = feeder()
    pf.add_pv("PV2", "LV", 0.3, pf=0.95)
    assert load_flow(pf).bus("LV").q_gen == pytest.approx(0.3 * math.tan(math.acos(0.95)), rel=0.02)


def test_hosting_capacity_and_day_study():
    ps = feeder()
    hc = hosting_capacity(ps, "LV", step_mw=0.1)
    assert 1.0 < hc.limit_mw < 1.6 and "loading" in hc.limiting
    assert hc.fault_ka_after > hc.fault_ka_before
    nr = hosting_capacity(ps, "LV", step_mw=0.1, allow_reverse=False)
    assert nr.limit_mw == pytest.approx(0.5, abs=0.11) and "reverse" in nr.limiting                    # no more than the load
    v = pv_day_study(ps, "LV", [0.0, 0.5, 1.0, 0.0], load_scale=[1.0, 1.0, 0.5, 1.0])
    assert v["v_bus"][2] > v["v_bus"][0] and v["import_mw"][1] < v["import_mw"][0] and v["import_mw"][2] < 0


def test_psys_pv_line():
    case = parse_psys("system name=t base_mva=10 freq=50\nbus A kv=11\nbus B kv=0.4\nutility U bus=A mva_sc=200 xr=8\n"
                      "transformer T from=A to=B mva=1 z_pct=5 xr=6\nload L bus=B mw=0.3 mvar=0.1\npv S bus=B mw=0.2 pf=0.98 harmonics=1\n"
                      "analysis loadflow\nanalysis shortcircuit\n")
    g = case.system.generators["S"]
    assert g.inverter_based and g.p_mw == 0.2 and case.system.harmonic_sources


# ---------------------------------------------------------------- command line
def test_cli_pv(capsys, tmp_path):
    from openpe.__main__ import main
    assert main(["pv", "--library"]) == 0
    assert "Generic 550 W bifacial" in capsys.readouterr().out
    rep, png = tmp_path / "r.html", tmp_path / "t.png"
    assert main(["pv", "--kwp", "120", "--module", "550 W bifacial", "--inverter", "100 kW", "--lat", "40", "--lon", "-3", "--tz", "1",
                 "--report", str(rep), "--plot", str(png), "--finance", "--battery-kwh", "50"]) == 0
    out = capsys.readouterr().out
    assert "loss tree" in out and "P90" in out and "bill of materials" in out and "LCOE" in out and rep.exists() and png.exists()
    assert main(["pv", "--module", "nothing"]) == 2
    f = tmp_path / "w.epw"
    weather.write_epw(weather.synthetic(35, 139, 9, "sunny"), str(f))
    assert main(["pv", "--weather", str(f), "--kwp", "30", "--inverter", "25 kW", "--no-design", "--tracking", "single_axis"]) == 0
    assert "single-axis tracker" in capsys.readouterr().out
