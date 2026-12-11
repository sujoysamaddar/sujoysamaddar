"""Power-system studies (openpe.power): checked against closed-form results."""
import cmath
import math
import os

import numpy as np
import pytest

import openpe.power as P
from openpe.power import PowerSystem, PowerSystemError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------ helpers
def two_bus(r=0.02, x=0.06, mw=50.0, mvar=20.0):
    ps = PowerSystem("two", base_mva=100.0)
    ps.add_bus("A", 13.8)
    ps.add_bus("B", 13.8)
    ps.add_utility("GRID", "A", 5000.0)
    ps.add_line("L", "A", "B", r, x)
    ps.add_load("LD", "B", mw, mvar)
    return ps


def plant(motor=True):
    ps = PowerSystem("plant", base_mva=10.0)
    ps.add_bus("U", 13.8)
    ps.add_bus("MV", 4.16)
    ps.add_bus("LV", 0.48)
    ps.add_utility("GRID", "U", 500.0, xr=10.0)
    ps.add_transformer("T1", "U", "MV", 5.0, 6.0, conn=("D", "YG"))
    ps.add_transformer("T2", "MV", "LV", 1.5, 5.75, conn=("D", "YG"))
    ps.add_motor("M1", "MV", kw=1500, lrc=6.0)
    ps.add_load("L1", "LV", 0.8, 0.4)
    if not motor:
        ps.motors["M1"].in_service = False
    return ps


# ------------------------------------------------------------------------------------ load flow
def test_load_flow_matches_closed_form():
    ps = two_bus()
    z = complex(0.02, 0.06)
    s = complex(0.5, 0.2)
    v = 1 + 0j
    for _ in range(200):                                  # independent fixed-point solution
        v = 1 - z * np.conj(s / v)
    lf = P.load_flow(ps)
    assert lf.converged
    assert lf.bus("B").vm == pytest.approx(abs(v), abs=1e-9)
    assert lf.bus("B").va == pytest.approx(math.degrees(cmath.phase(v)), abs=1e-7)


@pytest.mark.parametrize("method", ["gauss-seidel", "fast-decoupled"])
def test_load_flow_methods_agree(method):
    ps = two_bus()
    ref = P.load_flow(ps, "newton")
    other = P.load_flow(ps, method, tol=1e-9, max_iter=500)
    assert other.converged
    assert other.bus("B").vm == pytest.approx(ref.bus("B").vm, abs=1e-6)
    assert other.bus("B").va == pytest.approx(ref.bus("B").va, abs=1e-4)


def test_load_flow_power_balance_and_losses():
    lf = P.load_flow(two_bus())
    pg, qg = lf.total_gen
    pl, ql = lf.total_load
    lp, lq = lf.total_loss
    assert pg == pytest.approx(pl + lp, abs=1e-6)
    assert qg == pytest.approx(ql + lq, abs=1e-6)
    assert lp > 0


def test_generator_q_limit_switches_to_pq():
    ps = two_bus(mw=60.0, mvar=40.0)
    ps.add_bus("G", 13.8)
    ps.add_line("LG", "G", "B", 0.01, 0.05)
    ps.add_generator("G1", "G", 20.0, vset=1.03, qmin=-5.0, qmax=5.0)
    lf = P.load_flow(ps)
    assert lf.converged and lf.q_limited
    assert lf.bus("G").q_gen == pytest.approx(5.0, abs=1e-4)
    assert lf.bus("G").vm < 1.03


def test_unknown_bus_and_validation_errors():
    ps = PowerSystem("bad")
    ps.add_bus("A", 13.8)
    with pytest.raises(PowerSystemError):
        ps.add_line("L", "A", "NOPE", 0.1, 0.1)
    with pytest.raises(PowerSystemError):                      # no slack source
        P.load_flow(ps)


# ------------------------------------------------------------------------------------ short circuit
def test_three_phase_fault_utility_and_transformer():
    ps = plant(motor=False)
    sc = P.ShortCircuit(ps)
    i_u = 500.0 / (math.sqrt(3) * 13.8)
    assert sc.fault("U", "3ph").i_ka == pytest.approx(i_u, rel=1e-9)
    # transformer in series with the utility, referred to the MV side
    z_u = 10.0 / 500.0
    z_t = 0.06 * 10.0 / 5.0
    xr = 10.0
    zt = complex(z_t / math.hypot(1, xr), z_t * xr / math.hypot(1, xr))
    zu = complex(z_u / math.hypot(1, 10.0), z_u * 10.0 / math.hypot(1, 10.0))
    i_mv = 1.0 / abs(zu + zt) * 10.0 / (math.sqrt(3) * 4.16)
    got = sc.fault("MV", "3ph")
    assert got.i_ka == pytest.approx(i_mv, rel=1e-6)
    assert got.mva == pytest.approx(math.sqrt(3) * 4.16 * got.i_ka, rel=1e-9)
    assert got.peak_ka > math.sqrt(2) * got.i_ka


def test_unsymmetrical_faults_follow_sequence_theory():
    sc = P.ShortCircuit(plant(motor=False))
    f3 = sc.fault("LV", "3ph")
    ll = sc.fault("LV", "ll")
    assert ll.i_ka == pytest.approx(math.sqrt(3) * f3.i_ka * abs(f3.z1) / abs(f3.z1 + f3.z2), rel=1e-6)
    lg = sc.fault("LV", "lg")
    assert lg.i_ka == pytest.approx(3.0 / abs(f3.z1 + f3.z2 + f3.z0) * sc.ps.ibase_ka(0.48), rel=1e-6)
    assert lg.ground_ka == pytest.approx(lg.i_ka, rel=1e-9)        # ground current is 3 I0 = Ia
    assert sc.fault("LV", "llg").ground_ka > 0


def test_zero_sequence_depends_on_transformer_connection():
    ps = plant()
    # delta-grounded wye: zero-sequence current on the LV side sees only the transformer
    lg_dyg = P.ShortCircuit(ps).fault("LV", "lg").i_ka
    ps2 = plant()
    ps2.branches["T2"].conn_to = "Y"                           # ungrounded wye: no zero-sequence path
    lg_y = P.ShortCircuit(ps2).fault("LV", "lg").i_ka
    assert lg_dyg > 0
    assert lg_y < 0.05 * lg_dyg


def test_fault_impedance_reduces_current():
    sc = P.ShortCircuit(plant())
    assert sc.fault("MV", "3ph", zf=0.5).i_ka < sc.fault("MV", "3ph").i_ka


def test_fault_detail_contributions_sum():
    ps = plant()
    d = P.ShortCircuit(ps).detail("MV")
    assert d.source_ka["GRID"] > 0
    assert any(v > 0 for v in d.branch_ka.values())


# ------------------------------------------------------------------------------------ protection
def test_relay_curve_equations():
    r = P.OvercurrentRelay("R", pickup=100, tms=0.5, curve="IEC-NI")
    m = 5.0
    assert r.time(500) == pytest.approx(0.5 * 0.14 / (m ** 0.02 - 1), rel=1e-9)
    assert math.isinf(r.time(90))
    vi = P.OvercurrentRelay("V", 100, 1.0, "IEC-VI")
    assert vi.time(1000) == pytest.approx(13.5 / (10 - 1), rel=1e-9)
    inst = P.OvercurrentRelay("I", 100, 1.0, "IEC-NI", inst_pickup=800, inst_delay=0.03)
    assert inst.time(1000) == pytest.approx(0.03)
    dt = P.OvercurrentRelay("D", 100, curve="DT", delay=0.4)
    assert dt.time(300) == pytest.approx(0.4)
    with pytest.raises(PowerSystemError):
        P.OvercurrentRelay("X", 100, curve="NOPE")


def test_coordination_and_suggested_tms():
    down = P.OvercurrentRelay("down", 100, 0.1)
    up = P.OvercurrentRelay("up", 200, 1.0)
    chk = P.check_coordination(down, up, 500, 5000, cti=0.3)
    assert chk.ok
    bad = P.OvercurrentRelay("up2", 200, 0.05)
    assert not P.check_coordination(down, bad, 500, 5000, cti=0.3).ok
    tms = P.suggest_tms(bad, down, 5000, cti=0.3)
    bad.tms = tms
    assert bad.time(5000) - down.time(5000) == pytest.approx(0.3, abs=1e-6)


def test_breaker_and_tcc_plot(tmp_path):
    br = P.ThermalMagneticBreaker("CB", 100)
    assert br.time(100) > br.time(500) > br.time(2000)
    out = tmp_path / "tcc.png"
    P.plot_tcc([br, P.OvercurrentRelay("R", 100, 0.2)], faults={"Isc": 5000}, save=str(out))
    assert out.stat().st_size > 5000


# ------------------------------------------------------------------------------------ arc flash
def test_arc_flash_reference_case_and_boundary():
    r = P.arc_flash(30.0, 0.48, 0.5, equipment="switchgear")
    assert r.ia_ka == pytest.approx(15.72, abs=0.02)
    assert r.energy_cal_cm2 == pytest.approx(17.17, abs=0.05)
    assert r.ppe_category == 3
    # incident energy at the arc-flash boundary is 5 J/cm2 (1.2 cal/cm2)
    far = P.arc_flash(30.0, 0.48, 0.5, working_distance_mm=r.boundary_mm)
    assert far.energy_j_cm2 == pytest.approx(5.0, rel=1e-3)


def test_arc_flash_scales_with_time_and_current():
    a = P.arc_flash(30.0, 0.48, 0.2)
    b = P.arc_flash(30.0, 0.48, 0.4)
    assert b.energy_j_cm2 == pytest.approx(2 * a.energy_j_cm2, rel=1e-9)
    assert P.arc_flash(40.0, 0.48, 0.2).energy_j_cm2 > a.energy_j_cm2
    with pytest.raises(PowerSystemError):
        P.arc_flash(30.0, 0.48, 0.0)
    assert any("range" in w for w in P.arc_flash(300.0, 0.48, 0.2).warnings)


def test_arc_flash_study_uses_device_curve():
    ps = plant()
    relay = P.OvercurrentRelay("R", pickup=800, tms=0.1, curve="IEC-VI")
    res = P.arc_flash_study(ps, {"LV": {"equipment": "switchgear", "device": relay, "device_kv": 0.48}})
    assert len(res) == 1
    assert 0 < res[0].clearing_time <= 2.0
    capped = P.arc_flash_study(ps, {"LV": {"device": P.OvercurrentRelay("slow", 1e9)}}, max_time=1.0)[0]
    assert capped.clearing_time == pytest.approx(1.0) and capped.warnings


# ------------------------------------------------------------------------------------ motor starting
def test_static_start_dips_voltage():
    ps = plant()
    st = P.motor_start_static(ps, "M1")
    assert st.v_start["MV"] < st.v_before["MV"]
    assert st.start_current_ka > 0
    assert st.dips["MV"] > st.dips["LV"] * 0.5
    big = PowerSystem("weak", base_mva=10.0)
    big.add_bus("B", 4.16)
    big.add_utility("G", "B", 30.0)
    big.add_motor("M", "B", kw=3000, lrc=6.5)
    assert not P.motor_start_static(big, "M", v_min=0.9).ok


def test_dynamic_start_accelerates_and_stalls():
    ps = plant()
    ok = P.motor_start_dynamic(ps, "M1")
    assert not ok.stalled and ok.final_slip < 0.05
    assert ok.speed[0] == pytest.approx(0.0, abs=1e-6)
    assert ok.speed[-1] > 0.95
    assert ok.inrush_ka > 0 and ok.min_voltage < 1.0
    stall = P.motor_start_dynamic(ps, "M1", load_torque=lambda w: 2.0)
    assert stall.stalled


# ------------------------------------------------------------------------------------ stability
def smib(h=4.0):
    ps = PowerSystem("smib", base_mva=100.0)
    ps.add_bus("INF", 13.8)
    ps.add_bus("G", 13.8)
    ps.add_utility("GRID", "INF", 1000.0)
    ps.add_line("L", "G", "INF", 0.0, 0.1)
    ps.add_generator("G1", "G", 60.0, vset=1.0, mva=70.0, xd1=0.3, H=h)
    return ps


def test_no_fault_keeps_equilibrium():
    ts = P.TransientStability(smib())
    run = ts.simulate(None, t_end=1.0)
    assert run.stable
    assert np.ptp(run.rel_deg[:, 0]) < 1e-3
    assert np.ptp(run.rel_deg[:, 1]) < 1e-3


def test_critical_clearing_time_matches_equal_area():
    ps = smib()
    ts = P.TransientStability(ps)
    base = ps.base_mva
    lf = ts.lf
    vg, vu = lf.V[ps.index()["G"]], lf.V[ps.index()["INF"]]
    xg = 0.3 * base / 70.0
    xu = base / 1000.0
    pg, qg = lf.generation["G1"]
    pu, qu = lf.generation["GRID"]
    eg = vg + 1j * xg * np.conj(complex(pg, qg) / base / vg)
    eu = vu + 1j * xu * np.conj(complex(pu, qu) / base / vu)
    xt = xg + 0.1 + xu
    pmax = abs(eg) * abs(eu) / xt
    pm = pg / base
    d0 = math.asin(pm / pmax)
    dc = math.acos((math.pi - 2 * d0) * math.sin(d0) - math.cos(d0))
    hs = 4.0 * 70.0 / base
    tc = math.sqrt(4 * hs * (dc - d0) / (2 * math.pi * ps.freq * pm))
    fault = P.Fault("G", t_on=0.1)
    cct = ts.critical_clearing_time(fault)
    assert cct == pytest.approx(tc, rel=0.03)
    assert ts.simulate(P.Fault("G", 0.1, 0.1 + 0.8 * cct)).stable
    assert not ts.simulate(P.Fault("G", 0.1, 0.1 + 1.25 * cct)).stable


def test_more_inertia_gives_longer_cct():
    f = P.Fault("G", t_on=0.1)
    slow = P.TransientStability(smib(h=2.0)).critical_clearing_time(f)
    fast = P.TransientStability(smib(h=8.0)).critical_clearing_time(f)
    assert fast > slow


# ------------------------------------------------------------------------------------ harmonics
def harmonic_system(filtered=False):
    ps = PowerSystem("h", base_mva=10.0)
    ps.add_bus("PCC", 4.16)
    ps.add_utility("GRID", "PCC", 500.0)
    ps.add_shunt("CAP", "PCC", 5.0)
    ps.add_harmonic_source("VFD", "PCC", 2.0, {5: 20.0, 7: 14.0})
    if filtered:
        ps.shunts.pop("CAP")
        ps.add_filter("F5", "PCC", 5.0, 4.7)
    return ps


def test_parallel_resonance_at_sqrt_msc_over_mvar():
    scan = P.frequency_scan(harmonic_system(), "PCC", h_max=20.0)
    assert scan.parallel_resonances
    assert scan.parallel_resonances[0] == pytest.approx(math.sqrt(500.0 / 5.0), abs=0.15)


def test_filter_gives_series_dip_and_lowers_thd():
    ps = harmonic_system(filtered=True)
    scan = P.frequency_scan(ps, "PCC", h_max=12.0)
    assert any(abs(h - 4.7) < 0.15 for h in scan.series_resonances)
    unf = P.harmonic_analysis(harmonic_system())
    fil = P.harmonic_analysis(ps)
    assert fil.thd["PCC"] < unf.thd["PCC"]
    assert "THD" in unf.to_text() or "PCC" in unf.to_text()


def test_ieee519_limits_tighten_with_voltage():
    assert P.ieee519_limits(0.48)[0] > P.ieee519_limits(69.0)[0]


# ------------------------------------------------------------------------------------ economics
def test_economic_dispatch_equal_incremental_cost():
    units = [P.CostCurve("A", 0, 10.0, 0.05, 0, 200), P.CostCurve("B", 0, 12.0, 0.10, 0, 200)]
    r = P.economic_dispatch(units, 250.0)
    assert sum(r.dispatch.values()) == pytest.approx(250.0, abs=1e-6)
    assert units[0].incremental(r.dispatch["A"]) == pytest.approx(units[1].incremental(r.dispatch["B"]), abs=1e-6)
    assert r.dispatch["A"] == pytest.approx(520.0 / 3, abs=1e-4) and r.dispatch["B"] == pytest.approx(230.0 / 3, abs=1e-4)
    lim = P.economic_dispatch([P.CostCurve("A", 0, 10.0, 0.05, 0, 100), units[1]], 250.0)
    assert lim.dispatch["A"] == pytest.approx(100.0) and lim.at_limit
    with pytest.raises(PowerSystemError):
        P.economic_dispatch(units, 1000.0)


def test_radial_reliability_indices():
    a, b = P.Component("feeder", 0.1, 4.0), P.Component("tx", 0.02, 24.0)
    res = P.radial_reliability([P.LoadPoint("L1", [a], 100, 500.0), P.LoadPoint("L2", [a, b], 100, 300.0)])
    assert res.points[1].lam == pytest.approx(0.12)
    assert res.points[1].unavailability == pytest.approx(0.1 * 4 + 0.02 * 24)
    assert res.saifi == pytest.approx((0.1 + 0.12) / 2)
    assert res.asai == pytest.approx(1 - res.saidi / 8760)
    pair = P.parallel_pair(P.Component("a", 0.5, 10.0), P.Component("b", 0.5, 10.0))
    assert pair.failure_rate == pytest.approx(0.25 * 20 / 8760)
    assert pair.repair_hours == pytest.approx(5.0)


def test_cable_checks():
    assert P.min_area_for_fault(20.0, 0.5, "Cu", "XLPE") == pytest.approx(20000 * math.sqrt(0.5) / 143.0)
    assert P.conductor_resistance(100.0, "Cu", 20.0) == pytest.approx(0.172, rel=1e-3)
    drop = P.voltage_drop_percent(100.0, 0.2, 0.2, 0.08, 480.0, pf=0.9)
    assert drop == pytest.approx(100 * math.sqrt(3) * 100 * (0.2 * 0.9 + 0.08 * math.sqrt(1 - 0.81)) * 0.2 / 480.0)
    cands = [P.CableType("25", 25, 100), P.CableType("70", 70, 200), P.CableType("150", 150, 300)]
    sel = P.select_cable(cands, 150, 0.15, 480.0, 10.0, 0.2)
    chosen = sel[0] if isinstance(sel, tuple) else sel
    assert getattr(chosen, "name", None) == "70"


# ------------------------------------------------------------------------------------ files and drawing
PSYS = '''
# demo
system name="Demo plant" base_mva=10 freq=60
bus MAIN kv=13.8
bus MV kv=4.16
utility GRID bus=MAIN mva_sc=500 xr=10
transformer T1 from=MAIN to=MV mva=5 z_pct=6
motor M1 bus=MV kw=1500
load L1 bus=MV mw=1.0 mvar=0.4
relay R1 pickup=300 tms=0.2 curve=IEC-VI
analysis loadflow
analysis shortcircuit
analysis arcflash bus=MV relay=R1 equipment=switchgear
analysis motorstart motor=M1
'''


def test_psys_parser_and_runner():
    case = P.parse_psys(PSYS, "demo")
    assert case.system.name == "Demo plant"
    assert set(case.system.buses) == {"MAIN", "MV"}
    assert "R1" in case.relays
    text, res = P.run_case(case)
    assert {"loadflow", "shortcircuit", "arcflash", "motorstart"} <= set(res)
    assert "Load flow" in text and "Short circuit" in text
    only, res2 = P.run_case(case, only=["loadflow"])
    assert list(res2) == ["loadflow"]


@pytest.mark.parametrize("bad, msg", [
    ("bus A\n", "kv"),
    ("bogus X\n", "unknown"),
    ("bus A kv=13.8\nline L from=A to=Z r=1 x=1\n", "Z"),
    ("bus A kv=abc\n", "number"),
    ('bus "A kv=1\n', "line 1"),
])
def test_psys_errors_name_the_line(bad, msg):
    with pytest.raises(PowerSystemError) as e:
        P.parse_psys(bad)
    assert msg in str(e.value)


def test_looks_like_psys_and_example_file():
    assert P.looks_like_psys(PSYS)
    assert not P.looks_like_psys("R1 a b 1k\n.tran 1u 1m\n")
    case = P.load_psys(os.path.join(ROOT, "powersystems", "industrial_plant.psys"))
    text, res = P.run_case(case)
    assert res["loadflow"].converged
    assert "Arc" in text or "PPE" in text


def test_one_line_diagram_and_cli(tmp_path, capsys):
    case = P.parse_psys(PSYS, "demo")
    _, res = P.run_case(case, only=["loadflow", "shortcircuit"])
    png = tmp_path / "sld.png"
    P.plot_sld(case.system, res["loadflow"], res["shortcircuit"], save=str(png))
    assert png.stat().st_size > 5000
    f = tmp_path / "demo.psys"
    f.write_text(PSYS)
    from openpe.__main__ import main
    assert main(["power", str(f), "--only", "loadflow", "--plot", str(tmp_path / "cli.png")]) == 0
    assert (tmp_path / "cli.png").exists()
    assert main(["run", str(f)]) == 0                       # 'run' recognises power-system files
    assert "Short circuit" in capsys.readouterr().out
    f.write_text("bogus X\n")
    assert main(["power", str(f)]) == 2


# ------------------------------------------------------------------------------------ current meters in a line
def test_line_current_matches_power_over_voltage():
    from openpe.power import line_current
    ps = two_bus(mw=50.0, mvar=20.0)
    ps.branches["L"].rating_mva = 60.0
    lf = P.load_flow(ps)
    lc = line_current(ps, lf, "L")
    # the 'from' end carries the power that reaches the load plus the line losses
    s_from = math.hypot(lf.branch("L").p_from, lf.branch("L").q_from)
    assert lc.i_from_a == pytest.approx(s_from * 1e6 / (math.sqrt(3) * 13.8e3), rel=1e-6)
    assert lc.p_from_mw == pytest.approx(lf.branch("L").p_from, abs=1e-9)
    assert lc.loading_pct == pytest.approx(100 * s_from / 60.0, rel=1e-6)
    # no charging susceptance: a series element carries the same current magnitude at both ends
    assert lc.i_to_a == pytest.approx(lc.i_from_a, rel=1e-9)
    assert lc.angle_to_deg != pytest.approx(lc.angle_from_deg)


def test_line_current_on_transformer_refers_to_both_voltages():
    from openpe.power import line_current
    ps = plant(motor=False)
    lf = P.load_flow(ps)
    lc = line_current(ps, lf, "T2", fault="LV")
    assert lc.kv_from == pytest.approx(4.16) and lc.kv_to == pytest.approx(0.48)   # T2 runs MV -> LV
    # current ratio follows the voltage ratio (ideal transformer, small losses)
    assert lc.i_to_a / lc.i_from_a == pytest.approx(lc.kv_from / lc.kv_to, rel=0.02)   # 13.8/0.48 turns
    assert lc.fault_a > 0 and lc.fault_bus == "LV"


def test_psys_meter_lines_and_errors():
    text = """system name=M base_mva=10
bus A kv=13.8
bus B kv=13.8
utility G bus=A mva_sc=300
line FEED from=A to=B r=0.1 x=0.3 unit=ohm rating_a=300
load L bus=B mw=2 mvar=1
meter AM1 line=FEED fault=B
analysis loadflow
"""
    case = P.parse_psys(text)
    _, res = P.run_case(case)
    assert res["meters"][0].name == "AM1" and res["meters"][0].fault_a > 0
    _, res2 = P.run_case(case, only=["loadflow"])
    assert res2["meters"]
    with pytest.raises(PowerSystemError):
        P.parse_psys("meter AM1\n")                                 # needs line=
    bad = P.parse_psys(text.replace("line=FEED", "line=NOPE"))
    out, _ = P.run_case(bad)
    assert "unknown line or transformer" in out


def test_bundled_plant_meter_matches_hand_value():
    case = P.load_psys(os.path.join(ROOT, "powersystems", "industrial_plant.psys"))
    text, res = P.run_case(case, only=["loadflow"])
    am = next(m for m in res["meters"] if m.name == "AM_FEED")
    # 3.184 MVA at 13.8 kV: 133 A, 33 % of the 400 A rating
    assert am.i_from_a == pytest.approx(133.2, abs=0.2)
    assert am.loading_pct == pytest.approx(33.3, abs=0.2)
    assert "current meter AM_FEED" in text
