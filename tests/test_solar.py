"""Solar power: the single-diode PV module, sun position and yield, the circuit-level panel and the MPPT block."""
import math
import os

import numpy as np
import pytest

from openpe import netlist
from openpe.pv import PVModule
from openpe.solar import (PVSystem, clear_sky_ghi, day_length_hours, optimize_tilt, sun_position, tracker_angles)

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODULE = dict(voc=37.8, isc=8.9, vmp=30.5, imp=8.2, cells=60)


@pytest.fixture(scope="module")
def mod():
    return PVModule.from_datasheet(**MODULE)


# ---------------------------------------------------------------- module model
@pytest.mark.parametrize("data", [(37.8, 8.9, 30.5, 8.2, 60), (45.6, 9.5, 37.0, 8.9, 72), (21.8, 3.5, 17.6, 3.1, 36), (64.8, 6.5, 54.7, 5.9, 96)])
def test_datasheet_fit_reproduces_the_four_points(data):
    voc, isc, vmp, imp, cells = data
    m = PVModule.from_datasheet(voc, isc, vmp, imp, cells=cells)
    assert m.current(0.0) == pytest.approx(isc, rel=1e-6)
    assert m.current(voc) == pytest.approx(0.0, abs=1e-6)
    assert m.current(vmp) == pytest.approx(imp, rel=1e-6)
    v, i, p = m.mpp()
    assert v == pytest.approx(vmp, rel=2e-3) and p == pytest.approx(vmp * imp, rel=2e-3)


def test_inconsistent_datasheet_is_rejected():
    with pytest.raises(ValueError):
        PVModule.from_datasheet(44.5, 9.6, 36.2, 9.1, cells=72)                         # a fill factor no single diode can give


def test_irradiance_and_temperature_dependence(mod):
    p1000 = mod.mpp(1000, 25)[2]
    assert mod.isc_at(500, 25) == pytest.approx(0.5 * mod.isc_at(1000, 25), rel=0.01)       # Isc is proportional to G
    assert mod.mpp(500, 25)[2] == pytest.approx(0.5 * p1000, rel=0.06)
    assert mod.voc_at(200, 25) < mod.voc_at(1000, 25)                                       # Voc falls with the log of G
    gamma = (mod.mpp(1000, 45)[2] / p1000 - 1) / 20
    assert -0.0065 < gamma < -0.003                                                         # silicon: about -0.4 %/K
    assert mod.voc_at(1000, 45) < mod.voc_at(1000, 25) and mod.isc_at(1000, 45) > mod.isc_at(1000, 25)


def test_voc_temperature_coefficient_calibration():
    m = PVModule.from_datasheet(**MODULE, kv=-0.003)
    d = (m.voc_at(1000, 35) - m.voc_at(1000, 15)) / 20 / m.voc_at(1000, 25)
    assert d == pytest.approx(-0.003, rel=0.02)


def test_series_parallel_scaling(mod):
    big = mod.scaled(3, 2)
    assert big.mpp()[2] == pytest.approx(6 * mod.mpp()[2], rel=1e-3)
    assert big.voc_at() == pytest.approx(3 * mod.voc_at(), rel=1e-6)


def test_partial_shading_gives_two_peaks_and_bypass_diodes_help(mod):
    big = mod                                                                               # one substring per entry of g: 4 modules in series
    ns = 4 * mod.substrings
    g = [1000.0] * ns
    g[0] = g[1] = 300.0
    v, i, p, pk = big.string_mpp(g)
    assert len(pk) >= 2                                                                     # a local and a global maximum
    clear = big.string_mpp([1000.0] * ns)
    assert len(clear[3]) == 1 and clear[2] == pytest.approx(4 * 250, rel=0.01)
    assert p < clear[2] and p > 0.6 * clear[2]
    assert p > big.string_mpp(g, bypass=False)[2]


# ---------------------------------------------------------------- sun and yield
def test_sun_position_geometry():
    z, a, d = sun_position(40.0, 0.0, 80, 12.0, 0.0)                                        # near the March equinox, solar noon
    assert z == pytest.approx(40.0, abs=1.0) and abs(float(a) - 180) < 5 and abs(float(d)) < 2.0
    # solstice: noon elevation = 90 - lat + 23.44
    z, _, d = sun_position(40.0, 0.0, 172, 12.0, 0.0)
    assert float(z) == pytest.approx(40.0 - 23.44, abs=0.8)
    # sunrise equation
    for lat, day in ((40.0, 172), (40.0, 355), (0.0, 80), (60.0, 172)):
        _, _, dec = sun_position(lat, 0.0, day, 12.0)
        x = -math.tan(math.radians(lat)) * math.tan(math.radians(float(dec)))
        want = 24.0 if x <= -1 else 0.0 if x >= 1 else 2 * math.degrees(math.acos(x)) / 15
        assert day_length_hours(lat, day) == pytest.approx(want, rel=1e-6)
    assert day_length_hours(0.0, 80) == pytest.approx(12.0, abs=0.1)


def test_clear_sky_peak_and_night():
    assert 950 < float(clear_sky_ghi(0.0)) < 1150
    assert float(clear_sky_ghi(95.0)) == 0.0


def test_day_yield_physics():
    s = PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35)
    clear, cloudy = s.day(172, 10, 1.0), s.day(172, 10, 0.4)
    assert 55 < clear.energy_ac_kwh < 80 and cloudy.energy_ac_kwh < 0.6 * clear.energy_ac_kwh
    assert 0.75 < clear.performance_ratio < 0.95
    assert clear.p_ac.max() <= s.inverter_kw + 1e-9
    assert np.all(clear.p_ac[clear.irradiance["zenith"] > 90] == 0)
    assert s.day(355, 10, 1.0).energy_ac_kwh < 0.55 * clear.energy_ac_kwh                    # a clear winter day
    # hot cells lose power
    hot = PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35, wind=0.0)
    assert hot.day(172, 10, 1.0).energy_ac_kwh < clear.energy_ac_kwh


def test_annual_yield_and_orientation():
    s = PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35)
    y = s.year("temperate")
    assert 850 < y.specific_yield < 1300 and 0.7 < y.performance_ratio < 0.95
    assert y.monthly_kwh[5:8].min() > 2.5 * y.monthly_kwh[[0, 11]].max()                       # summer vs winter
    assert y.annual_kwh == pytest.approx(y.monthly_kwh.sum())
    assert PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35).year("sunny").specific_yield > y.specific_yield
    east = PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35, azimuth=90).year("temperate").specific_yield
    flat = PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=0).year("temperate").specific_yield
    assert east < y.specific_yield and flat < y.specific_yield
    trk = PVSystem(kwp=10, lat=48, lon=11, tz=1, tracking="single_axis").year("sunny").specific_yield
    assert trk > PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35).year("sunny").specific_yield


def test_tilt_optimisation_follows_latitude():
    s = PVSystem(kwp=5, lat=48, lon=11, tz=1)
    best, _, table = optimize_tilt(s, tilts=list(range(0, 91, 10)))
    assert 20 <= best <= 50 and len(table) == 10
    south = PVSystem(kwp=5, lat=-34, lon=18, tz=2, azimuth=0.0)                              # southern hemisphere faces north
    assert 15 <= optimize_tilt(south, tilts=list(range(0, 91, 10)))[0] <= 50


def test_tracker_follows_the_sun():
    tilt, az = tracker_angles(np.array([60.0, 30.0]), np.array([90.0, 180.0]))
    assert tilt[0] == pytest.approx(60.0) and az[0] == 90.0 and tilt[1] == pytest.approx(0.0, abs=1e-6)


def test_exact_module_model_in_the_system(mod):
    lin = PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35).year("temperate").specific_yield
    exact = PVSystem(kwp=10, lat=48, lon=11, tz=1, tilt=35, module=mod).year("temperate").specific_yield
    assert exact == pytest.approx(lin, rel=0.06)


# ---------------------------------------------------------------- circuit level
def test_panel_in_a_circuit_matches_the_model(mod):
    nl = netlist.parse("V1 a 0 0\nP1 a 0 voc=37.8 isc=8.9 vmp=30.5 imp=8.2 ns=60 g=1000 t=25\n.dc V1 0 36 3\n")
    res = nl.dc()
    v, i = res.data["V(a)"], -res.data["I(P1)"]
    for vk, ik in zip(v, i):
        assert ik == pytest.approx(mod.current(float(vk)), abs=1e-4)
    assert res.data["power(P1)"][0] == pytest.approx(0.0, abs=1e-9)


def test_panel_open_circuit_and_irradiance_scaling(mod):
    op = netlist.parse("P1 a 0 voc=37.8 isc=8.9 vmp=30.5 imp=8.2 ns=60 g=1000 t=25\nR1 a 0 1meg\n.op\n").op()
    assert op.voltages["a"] == pytest.approx(mod.voc_at(1000, 25), rel=2e-3)
    sc = netlist.parse("P1 a 0 voc=37.8 isc=8.9 vmp=30.5 imp=8.2 ns=60 g=500 t=25\nR1 a 0 1m\n.op\n").op()
    assert sc.voltages["a"] / 1e-3 == pytest.approx(0.5 * 8.9, rel=0.01)


def test_panel_irradiance_from_a_signal_and_noct():
    txt = ("P1 a 0 voc=37.8 isc=8.9 vmp=30.5 imp=8.2 ns=60 g=gsig t=20 noct=45\nR1 a 0 3\nB1 CONST gsig value=800\n"
           ".tran 1u 20u\n")
    r = netlist.parse(txt).run()
    r = r if hasattr(r, "data") else r[0]
    assert r.data["irr(P1)"][-1] == pytest.approx(800)
    assert r.data["tcell(P1)"][-1] == pytest.approx(20 + 25 * 800 / 800)
    assert r.data["power(P1)"][-1] > 100


def test_change_command_steps_the_irradiance():
    txt = "P1 a 0 voc=37.8 isc=8.9 vmp=30.5 imp=8.2 ns=60 g=1000 t=25\nR1 a 0 3\n.change 10u P1 g=500\n.tran 1u 20u\n"
    r = netlist.parse(txt).run()
    r = r if hasattr(r, "data") else r[0]
    assert r.data["irr(P1)"][0] == 1000 and r.data["irr(P1)"][-1] == 500
    assert r.data["power(P1)"][-1] < 0.6 * r.data["power(P1)"][2]


def _tracked(path):
    r = netlist.load(os.path.join(ROOT, "circuits", path)).run()
    r = r if hasattr(r, "data") else r[0]
    return r


def test_boost_mppt_finds_and_follows_the_maximum_power_point():
    m = PVModule.from_datasheet(**MODULE).scaled(2, 1)
    r = _tracked("pv_boost_mppt.net")
    p, n = r.data["ppv"], len(r.data["ppv"])
    t_end = 0.26
    k = lambda t: int(t / t_end * (n - 1))                                                    # noqa: E731
    full = p[k(0.08):k(0.13)].mean()
    assert full > 0.97 * m.mpp(1000, 25)[2]
    dim = p[k(0.23):k(0.26)].mean()
    assert dim > 0.93 * m.mpp(600, 25)[2] and dim < 1.01 * m.mpp(600, 25)[2]
    assert r.data["duty"][k(0.01)] < r.data["duty"][k(0.10)]


def test_buck_charge_controller_with_incremental_conductance():
    m = PVModule.from_datasheet(**MODULE).scaled(4, 1)
    r = _tracked("pv_charge_controller.net")
    p = r.data["ppv"]
    ref = m.mpp(1000, 25 + 25 * 1000 / 800)[2]
    assert p[-20000:].mean() > 0.93 * ref
    soc = r.data["soc(Y1)"]
    assert soc[-1] > soc[len(soc) // 2]                                                      # the battery is charging


def test_mppt_block_algorithms_on_a_static_curve(mod):
    """Drive both algorithms with a quasi-static model of a boost stage: V falls as the duty rises."""
    from openpe.control import MPPT

    class Ctx:
        t = 0.0

    for algo in ("po", "inc"):
        blk = MPPT("d", "v", "i", algo=algo, step=0.005, ts=1.0, d0=0.25)
        ctx = Ctx()
        blk.init(ctx)
        d = 0.25
        for k in range(300):
            ctx.t = float(k)
            vpv = 38.0 * (1.0 - 1.4 * (d - 0.2))             # duty 0.2 -> 38 V (near Voc) ... falling toward short circuit
            vpv = min(max(vpv, 1.0), mod.voc_at() - 0.5)
            ipv = mod.current(vpv)
            d = blk.step([vpv, ipv], ctx)
        v, i, pmp = mod.mpp()
        vend = min(max(38.0 * (1.0 - 1.4 * (d - 0.2)), 1.0), mod.voc_at() - 0.5)
        assert vend * mod.current(vend) > 0.97 * pmp, algo
    with pytest.raises(ValueError):
        MPPT("d", "v", "i", algo="x")


def test_mppt_netlist_needs_two_inputs():
    with pytest.raises(ValueError, match="expects 2"):
        netlist.parse("B1 MPPT d v\n.tran 1u 2u\n")


# ---------------------------------------------------------------- EV station and CLI
def test_station_with_the_physical_solar_model():
    import openpe.ev as ev
    case = ev.load_evs(os.path.join(ROOT, "evstations", "solar_carport.evs"))
    spec = [cl.pv for cl in case.station.clusters if cl.pv][0]
    assert spec.lat == 41.0 and spec.tilt == 20.0 and spec.day == 80
    from openpe.ev.station import pv_series
    p = pv_series(spec, 1440, 1.0, seed=3)
    e = p.sum() / 60
    assert 150 < e < 700 and p.max() <= 100 + 1e-9 and p[:240].max() == 0                    # 100 kWp: a day in March
    simple = ev.station.pv_profile(1440, 1.0, 100, 0.8, 0.15, 3)
    assert simple.sum() / 60 > 100                                                          # the old profile still works


def test_evs_tracking_keyword_is_checked(tmp_path):
    import openpe.ev as ev
    from openpe.power import PowerSystemError
    f = tmp_path / "s.evs"
    f.write_text("station name=x\ngrid kv=11 mva_sc=250\ncluster A feeder_m=50\ncharger A type=AC22 count=1\npv A kwp=10 lat=40 tracking=dual\n")
    with pytest.raises(PowerSystemError, match="tracking"):
        ev.load_evs(str(f))


def test_cli_solar(capsys, tmp_path):
    from openpe.__main__ import main
    assert main(["solar", "--lat", "40", "--kwp", "5", "--day", "172"]) == 0
    assert "AC energy" in capsys.readouterr().out
    assert main(["solar", "--lat", "40", "--kwp", "5", "--annual", "--plot", str(tmp_path / "y.png")]) == 0
    out = capsys.readouterr().out
    assert "kWh/kWp" in out and (tmp_path / "y.png").exists()
    assert main(["solar", "--curves", "--plot", str(tmp_path / "c.png")]) == 0
    out = capsys.readouterr().out
    assert "power peak" in out and (tmp_path / "c.png").exists()
    assert main(["solar", "--lat", "48", "--optimize"]) == 0
    assert "best tilt" in capsys.readouterr().out
