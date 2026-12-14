"""EV charging-station simulator: the circuit-level battery, the pack model, vehicles, chargers, smart-charging policies,
the station simulation (energy balance, limits, behaviours), the distribution study and the .evs format."""
import math
import os

import numpy as np
import pytest

import openpe as pe
import openpe.ev as ev
from openpe.batterymodel import cell_ocv
from openpe.ev.components import CHARGERS as C
from openpe.ev.components import TRANSFORMERS
from openpe.ev.policies import Demand
from openpe.power import PowerSystemError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------ circuit-level battery
def test_battery_element_charge_matches_coulomb_counting():
    nl = pe.parse_netlist("""* constant-current charge
I1 0 bat DC 30
Y1 bat 0 cells=96 ah=60 soc=0.2 accel=3600
.tran 1m 1
.plot V(bat) soc(Y1)
.end
""")
    r = nl.run()
    assert r["soc(Y1)"][0] == pytest.approx(0.2, abs=1e-3)
    assert r["soc(Y1)"][-1] == pytest.approx(0.2 + 30 * 1.0 * 0.99 / 60, abs=2e-3)       # 1 simulated s = 1 h at accel 3600
    y = nl.circuit.elements[1] if hasattr(nl.circuit, "elements") else None
    r_int = 96 * 0.0008 * 60 / 60
    assert r["V(bat)"][-1] == pytest.approx(96 * cell_ocv(r["soc(Y1)"][-1]) + 30 * r_int, abs=0.6)
    assert y is None or y.name in ("I1", "Y1")


def test_battery_discharge_has_no_coulombic_loss_and_signs():
    r = pe.parse_netlist("""* discharge into a resistor
Y1 bat 0 cells=96 ah=60 soc=0.9 accel=3600
R1 bat 0 10
.tran 1m 0.5
.plot V(bat) soc(Y1) I(Y1)
.end
""").run()
    assert r["I(Y1)"][-1] < 0                                                    # current leaves the + terminal
    assert r["soc(Y1)"][-1] < 0.9
    assert r["V(bat)"][-1] < 96 * cell_ocv(0.9)


def test_battery_python_api_and_netlist_parameters():
    c = pe.Circuit("api")
    c.Battery("B1", "p", "0", cells=12, capacity_ah=5, soc0=0.5, accel=1e5)
    c.R("R1", "p", "0", 100.0)
    c.add(pe.Constant("x", 0.0))
    r = c.simulate(1e-4, 5e-3)
    assert 12 * cell_ocv(0.5) * 0.99 < r["V(p)"][-1] < 12 * cell_ocv(0.5) * 1.001
    with pytest.raises(ValueError):
        pe.Battery("B", "a", "b", cells=0)


def test_dc_fast_charger_netlist_does_cc_then_cv():
    r = pe.load_netlist(os.path.join(ROOT, "circuits", "ev_dc_fast_charger.net")).run()
    t = r.t
    k = np.searchsorted(t, 4e-3)
    il = r["I(L1)"][k - 400:k].mean()
    assert il == pytest.approx(60.0, abs=4.0)                                    # constant-current stage
    assert r["V(bat)"][-1] == pytest.approx(398.0, abs=2.0)                       # constant-voltage ceiling
    assert r["I(L1)"][-400:].mean() < 5.0                                         # current has tapered away
    soc = r["soc(Y1)"]
    assert soc[-1] > soc[0] + 0.3 and np.all(np.diff(soc) > -1e-6)                # state of charge only rises


def test_design_parameters_ignore_the_battery_line():
    from openpe.designparams import extract_params
    text = open(os.path.join(ROOT, "circuits", "ev_dc_fast_charger.net")).read()
    labels = {p.label for p in extract_params(text)}
    assert "L1.value" in labels


# ------------------------------------------------------------------------------------ pack model
def test_pack_power_current_relation_and_soc():
    b = ev.BatteryPack(75, 96, soc=0.3, c_rate=1.8)
    p = 50.0
    i = b.current_for_power(p)
    assert (b.ocv() + i * b.r) * i == pytest.approx(p * 1000.0, rel=1e-9)         # P = (E + I R) I
    soc0, dt_h = b.soc, 1 / 60
    got = b.charge(p, dt_h)
    assert got == pytest.approx(p, rel=1e-6)
    assert b.soc == pytest.approx(soc0 + i * b.eta_charge * dt_h / b.q_ah, rel=1e-6)
    assert b.heat_kwh == pytest.approx(i * i * b.r * dt_h / 1000.0, rel=1e-6)


def test_pack_acceptance_tapers_and_derates():
    b = ev.BatteryPack(75, 96, soc=0.5, c_rate=1.8)
    mid = b.max_charge_power()
    assert mid == pytest.approx(1.8 * b.q_ah * (b.ocv() + 1.8 * b.q_ah * b.r) / 1000.0, rel=1e-6)    # C-rate limited
    powers = []
    for soc in (0.8, 0.9, 0.95, 0.99):
        b.soc = soc
        powers.append(b.max_charge_power())
    assert all(a > c for a, c in zip(powers, powers[1:]))                          # taper above 80 %
    b.soc, b.temp = 0.5, -5.0
    assert b.max_charge_power() < 0.7 * mid                                        # cold pack
    b.temp = 55.0
    assert b.max_charge_power() < 0.4 * mid                                        # hot pack
    b.temp, b.soc = 25.0, 1.0
    assert b.charge(50.0, 1 / 60) < 1.0 and b.soc <= 1.0                           # a full pack takes nothing


def test_pack_fast_charge_time_is_realistic_and_discharge_works():
    b = ev.BatteryPack(75, 96, soc=0.1, c_rate=1.8)
    assert 18 <= 60 * b.time_to_reach(0.8) <= 30                                   # 10 -> 80 % in about 24 minutes
    b2 = ev.BatteryPack(200, 96, soc=0.8)
    p = b2.charge(-100.0, 1 / 60)
    assert p == pytest.approx(-100.0, rel=1e-6) and b2.soc < 0.8
    assert b2.max_discharge_power() > 100


def test_pack_heats_during_fast_charge_and_cools_after():
    b = ev.BatteryPack(75, 96, soc=0.1, c_rate=1.8)
    for _ in range(20):
        b.charge(b.max_charge_power(), 1 / 60)
    hot = b.temp
    assert hot > b.t_amb + 2
    for _ in range(120):
        b.charge(0.0, 1 / 60)
    assert b.t_amb < b.temp < hot


# ------------------------------------------------------------------------------------ catalog
def test_component_selection_picks_the_smallest_standard_size():
    assert ev.select_transformer(820).kva == 1000
    assert ev.select_transformer(500, loading_limit=0.8).kva == 630
    with pytest.raises(ValueError):
        ev.select_transformer(9000)
    cable, runs = ev.select_feeder(300, 0.12, 400.0)
    assert cable.area_mm2 == 150 and runs == 1
    big, runs2 = ev.select_feeder(1200, 0.1, 400.0)
    assert runs2 >= 2
    assert ev.select_breaker(300, 20).frame_a == 400
    assert ev.select_breaker(300, 60).icu_ka >= 60
    assert ev.select_busbar(900)[0] == 1000
    t = TRANSFORMERS[1000]
    assert t.losses_w(0) == t.no_load_w and t.losses_w(1000) == t.no_load_w + t.load_loss_w


def test_charger_efficiency_and_grid_power():
    c = C["DC150"]
    effs = [c.efficiency(x) for x in (15, 75, 150)]
    assert effs[0] < effs[1] < effs[2] and effs[2] == pytest.approx(c.eff_peak, abs=1e-6)
    assert c.grid_kw(150) == pytest.approx(150 / effs[2] + 0.09, rel=1e-9)
    assert c.grid_kw(0) == pytest.approx(0.09)
    assert C["DC60OLD"].spectrum[5] > 5 * C["DC150"].spectrum[5]                    # old diode front end is dirtier


# ------------------------------------------------------------------------------------ vehicles and fleet
def test_fleet_is_seeded_and_shaped():
    a = ev.generate_fleet(200, seed=5)
    b = ev.generate_fleet(200, seed=5)
    assert [(v.arrive_min, v.vtype.name) for v in a] == [(v.arrive_min, v.vtype.name) for v in b]
    assert 160 <= len(a) <= 240
    fast = [v for v in a if v.fast]
    assert all(v.soc_target == 0.8 for v in fast) and all(v.soc_target == 0.95 for v in a if not v.fast)
    assert np.mean([v.dwell_min for v in a if not v.fast]) > 3 * np.mean([v.dwell_min for v in fast])
    ev_fleet = ev.generate_fleet(300, shape="evening", seed=1)
    assert np.mean([v.arrive_min for v in ev_fleet]) > 15 * 60
    with pytest.raises(KeyError):
        ev.generate_fleet(10, shape="nope")


def test_fleet_csv(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("arrive_min,dwell_min,type,soc_arrival,soc_target\n60,30,sedan,0.2,0.8\n10,500,van,0.3,0.95\n")
    fleet = ev.load_fleet_csv(str(f))
    assert [v.arrive_min for v in fleet] == [10, 60] and fleet[1].fast and not fleet[0].fast


# ------------------------------------------------------------------------------------ policies
def _dem(slot, want, connect=0.0, lax=2.0, cluster=0, level="shoulder"):
    return Demand(slot, cluster, want, connect, lax, level)


def test_policies_respect_caps_and_ordering():
    d = [_dem(0, 50, connect=5), _dem(1, 50, connect=1), _dem(2, 50, connect=3)]
    g = ev.allocate(d, 80, [1000], "fcfs")
    assert g[1] == 50 and g[2] == 30 and g[0] == 0                                  # earliest connection first
    assert sum(ev.allocate(d, 80, [1000], "equal").values()) == pytest.approx(80)
    eq = ev.allocate(d, 90, [1000], "equal")
    assert eq[0] == pytest.approx(30) and eq[1] == pytest.approx(30) and eq[2] == pytest.approx(30)
    capped = ev.allocate([_dem(0, 50), _dem(1, 50, cluster=1)], 1000, [20, 100], "equal")
    assert capped[0] == pytest.approx(20) and capped[1] == pytest.approx(50)         # per-cluster cap
    urgent = ev.allocate([_dem(0, 50, lax=3.0), _dem(1, 50, lax=0.1)], 60, [1000], "urgency")
    assert urgent[1] == 50 and urgent[0] == 10                                       # least laxity first
    small = ev.allocate([_dem(0, 10), _dem(1, 50)], 40, [1000], "equal")
    assert small[0] == pytest.approx(10) and small[1] == pytest.approx(30)            # water-filling
    with pytest.raises(ValueError):
        ev.allocate(d, 10, [100], "nope")


def test_tou_defers_only_vehicles_with_spare_time_in_the_peak():
    d = [_dem(0, 50, lax=5.0, level="peak"), _dem(1, 50, lax=0.2, level="peak")]
    g = ev.allocate(d, 200, [1000], "tou")
    assert g[0] == 0 and g[1] == 50
    assert ev.allocate([_dem(0, 50, lax=5.0, level="off")], 200, [1000], "tou")[0] == 50


# ------------------------------------------------------------------------------------ station
def station(limit=600, ess=None, pv=None, policy="urgency", per_day=150, seed=3, kinds=("DC150", "AC22")):
    return ev.Station("t", ev.GridSpec(limit_kw=limit), TRANSFORMERS[1000], clusters=[
        ev.Cluster("A", [C[kinds[0]]] * 2 + [C[kinds[1]]] * 3, 100, ev.cable_by_area(185), ess=ess, pv=pv),
        ev.Cluster("B", [C["DC50"]] * 2 + [C["AC11"]] * 4, 150, ev.cable_by_area(150))],
        policy=policy, vehicles_per_day=per_day, seed=seed)


def test_energy_balance_closes_every_step():
    r = ev.simulate(station(ess=ev.EssSpec(200, 100), pv=ev.PvSpec(80)))
    assert np.abs(r.balance_residual_kw()).max() < 1e-9
    assert r.p_pv_used.max() <= r.p_pv_avail.max() + 1e-9 and np.all(r.p_pv_used <= r.p_pv_avail + 1e-9)
    assert r.p_import_lv.min() > -1e-6                                             # no export: surplus solar is curtailed
    assert np.all(r.p_chargers >= r.p_out - 1e-9)                                  # chargers draw at least what they deliver
    assert np.all(np.abs(r.p_import - (r.p_import_lv + r.p_tx_loss)) < 1e-9)
    s = r.summary()
    assert s["charger losses (kWh)"] > 0 and s["transformer losses (kWh)"] > 0 and s["feeder losses (kWh)"] > 0


def test_delivered_energy_equals_charger_output_for_dc():
    st = ev.Station("dc", ev.GridSpec(limit_kw=2000), TRANSFORMERS[2500], clusters=[
        ev.Cluster("A", [C["DC150"]] * 4, 50, ev.cable_by_area(300), runs=2)], vehicles_per_day=80, dc_share=1.0, seed=2)
    r = ev.simulate(st)
    delivered = sum(s.energy_kwh for s in r.sessions)
    assert delivered == pytest.approx(r.energy(r.p_out), rel=1e-6)
    assert all(0.05 <= s.soc_in <= 0.76 and s.soc_out <= 1.0 for s in r.sessions)
    assert all(s.end_min >= s.start_min >= s.arrive_min for s in r.sessions)


def test_import_limit_is_respected_and_storage_helps():
    tight = station(limit=180)
    base = ev.simulate(tight)
    assert base.p_import.max() <= 180 + 1e-6
    shaved = ev.simulate(station(limit=180, ess=ev.EssSpec(400, 200, soc0=0.9)))
    assert shaved.p_import.max() <= 180 + 1e-6
    assert shaved.summary()["energy delivered to batteries (kWh)"] > base.summary()["energy delivered to batteries (kWh)"]
    assert shaved.p_ess.min() < 0 < shaved.p_ess.max() or shaved.p_ess.min() < 0          # the battery discharged at peaks
    soc = shaved.ess_soc[:, 0]
    assert np.nanmin(soc) >= 0.10 - 1e-9 and np.nanmax(soc) <= 0.95 + 1e-9


def test_feeder_rating_limits_cluster_power():
    st = ev.Station("f", ev.GridSpec(limit_kw=5000), TRANSFORMERS[2500], clusters=[
        ev.Cluster("A", [C["DC150"]] * 6, 100, ev.cable_by_area(70))], vehicles_per_day=200, dc_share=1.0, seed=4)
    r = ev.simulate(st)
    assert r.cluster_net[:, 0].max() <= st.clusters[0].feeder_limit_kw() + 1e-3
    assert r.cluster_net[:, 0].max() > 0.9 * st.clusters[0].feeder_limit_kw()               # and the limit is really reached


def test_solar_is_used_first_and_profile_has_the_right_shape():
    p = ev.pv_profile(1440, 1.0, 100.0, cloud=0.0)
    assert p[0] == 0 and p[:300].max() == 0 and p[1100:].max() == 0
    assert p.max() == pytest.approx(80.0, rel=0.02) and np.argmax(p) == pytest.approx(720, abs=5)
    r = ev.simulate(station(pv=ev.PvSpec(200, cloud=0.0)))
    demand_exceeds = r.p_chargers > r.p_pv_avail + 1e-9            # whenever the chargers want more than the panels give ...
    assert demand_exceeds.sum() > 100
    assert np.allclose(r.p_pv_used[demand_exceeds], r.p_pv_avail[demand_exceeds])                 # ... every watt is used
    s = r.summary()
    assert 0.7 * s["solar available (kWh)"] < s["solar used (kWh)"] <= s["solar available (kWh)"]    # only surplus is curtailed


def test_runs_are_reproducible_and_seed_matters():
    a, b = ev.simulate(station(seed=7)), ev.simulate(station(seed=7))
    assert np.array_equal(a.p_import, b.p_import)
    assert not np.array_equal(a.p_import, ev.simulate(station(seed=8)).p_import)


def test_too_few_outlets_lose_vehicles_in_the_queue():
    st = ev.Station("small", ev.GridSpec(limit_kw=500), TRANSFORMERS[1000], clusters=[
        ev.Cluster("A", [C["AC7"]] * 2, 20, ev.cable_by_area(50))], vehicles_per_day=120, dc_share=0.0, seed=1)
    r = ev.simulate(st)
    assert len(r.balked) > 20 and r.n_queue.max() >= 1
    assert r.meta["lost_kwh"] > 0


def test_equal_policy_gives_identical_vehicles_identical_power():
    mk = lambda i: ev.Vehicle(i, ev.CATALOG["sedan"], 0.0, 600.0, 0.2, 0.9, False, 60.0)       # noqa: E731
    st = ev.Station("e", ev.GridSpec(limit_kw=30), TRANSFORMERS[400], clusters=[
        ev.Cluster("A", [C["AC22"]] * 2, 20, ev.cable_by_area(50))], policy="equal")
    r = ev.simulate(st, [mk(1), mk(2)], hours=1.0)
    assert np.allclose(r.slot_kw[10, 0], r.slot_kw[10, 1], rtol=1e-6)
    assert r.slot_kw[10].sum() > 10                                                       # sharing the limit, not idling


def test_time_of_use_policy_moves_energy_out_of_the_peak():
    case = ev.load_evs(os.path.join(ROOT, "evstations", "depot_overnight.evs"))
    rows, table = ev.compare_policies(case)
    by = {r["policy"]: r for r in rows}
    assert by["tou"]["peak-price kWh"] < 0.1 * by["urgency"]["peak-price kWh"]
    assert by["tou"]["energy cost"] < by["urgency"]["energy cost"]
    assert by["tou"]["met %"] == 100.0 and by["tou"]["lost"] == 0
    assert "tou" in table and "fcfs" in table


# ------------------------------------------------------------------------------------ distribution
def test_power_system_matches_the_station_and_hand_fault_level():
    st = station()
    ps = ev.build_power_system(st)
    assert set(ps.buses) == {"GRID", "LV", "CL_A", "CL_B"}
    z_g = complex(1 / 250 / math.hypot(1, 8), 8 / 250 / math.hypot(1, 8))                  # grid on a 1 MVA base
    z_t = 0.06 * complex(1, 8) / math.hypot(1, 8)
    isc = 1.0 / abs(z_g + z_t) * 1.0 / (math.sqrt(3) * 0.4)
    from openpe.power import ShortCircuit
    assert ShortCircuit(ps).fault("LV", "3ph").i_ka == pytest.approx(isc, rel=2e-3)


def test_voltage_profile_and_analysis_at_the_peak():
    r = ev.simulate(station(ess=ev.EssSpec(200, 100), pv=ev.PvSpec(80)))
    vp = ev.voltage_profile(r, 30)
    assert vp["v"].shape == (48, 4) and 0.9 < np.nanmin(vp["vmin"]) <= 1.0
    assert vp["feeder_loading"].max() <= 105.0
    rep = ev.analyze(r)
    assert rep.peak_step == int(np.argmax(r.p_import))
    assert rep.loadflow.bus("CL_A").vm < rep.loadflow.bus("LV").vm < 1.0001
    assert rep.main["breaker"].frame_a >= 1.25 * rep.main["i_a"] and rep.main["breaker"].icu_ka >= rep.main["isc_ka"]
    assert len(rep.feeders) == 2 and all(f["i_a"] > 0 for f in rep.feeders)
    assert rep.harmonics is not None and rep.harmonics.thd["LV"] < 8.0
    text = rep.to_text()
    assert "arc flash at LV" in text and "feeder" in text


def test_dirty_chargers_raise_distortion():
    clean = ev.simulate(station(kinds=("DC150", "AC22")))
    st = station()
    st.clusters[0].chargers = [C["DC60OLD"]] * 5
    dirty = ev.simulate(st)
    assert ev.analyze(dirty).harmonics.thd["LV"] > 3 * ev.analyze(clean).harmonics.thd["LV"]


def test_overloaded_feeder_is_flagged():
    st = ev.Station("w", ev.GridSpec(limit_kw=5000), TRANSFORMERS[2500], clusters=[
        ev.Cluster("A", [C["DC150"]] * 4, 400, ev.cable_by_area(35))], vehicles_per_day=150, dc_share=1.0, seed=1)
    rep = ev.analyze(ev.simulate(st))
    assert any("voltage drop" in w or "overloaded" in w for w in rep.warnings)


def test_bill_of_materials_and_psys_roundtrip():
    st = station(ess=ev.EssSpec(200, 100), pv=ev.PvSpec(80))
    r = ev.simulate(st)
    rows = ev.bill_of_materials(st, r)
    items = {x[0]: x for x in rows}
    assert items["Distribution transformer Dyn11"][2].startswith("1000 kVA")
    assert any("battery energy storage" in k for k in items) and any("solar array" in k for k in items)
    assert sum(1 for k in items if "charger" in k) == 4
    assert "component" in ev.bom_text(rows)
    import openpe.power as P
    text = ev.to_psys(st, r)
    case = P.parse_psys(text, "roundtrip")
    out, res = P.run_case(case)
    assert res["loadflow"].converged and res["shortcircuit"].fault("LV", "3ph").i_ka > 10
    assert "arcflash" in res and "harmonics" in res


# ------------------------------------------------------------------------------------ file format
def test_station_files_parse_and_run():
    for name in ("downtown_hub", "highway_fast", "depot_overnight"):
        case = ev.load_evs(os.path.join(ROOT, "evstations", name + ".evs"))
        text, out = ev.run_evs(case)
        assert "EV charging station" in text and "Components" in text
        assert np.abs(out["result"].balance_residual_kw()).max() < 1e-9
        assert out["result"].voltage is not None


def test_transformer_auto_sizing_note():
    case = ev.load_evs(os.path.join(ROOT, "evstations", "highway_fast.evs"))
    assert case.station.transformer.kva == 1600 and "sized automatically" in case.notes[0]


@pytest.mark.parametrize("bad, msg", [
    ("bogus x=1\n", "unknown keyword"),
    ("cluster A\ncharger B type=DC150\n", "unknown cluster"),
    ("cluster A\ncharger A type=NOPE\n", "unknown charger type"),
    ("cluster A cable_mm2=1234\ncharger A type=AC7\n", "no catalog cable"),
    ("cluster A\ncharger A type=AC7 count=x\n", "not a number"),
    ("station name=x\n", "at least one cluster"),
    ("cluster A\ncharger A type=AC7\ntariff peak_hours=17\n", "hours must look like"),
    ("cluster A\ncharger A type=AC7\nfleet shape=nope\n", "unknown arrival shape"),
    ('cluster A\ncharger A type="AC7\n', "line 2"),
])
def test_evs_errors_name_the_line(bad, msg):
    with pytest.raises(PowerSystemError) as e:
        ev.parse_evs(bad)
    assert msg in str(e.value)


def test_looks_like_evs_and_cli(tmp_path, capsys):
    assert ev.looks_like_evs("# c\nstation name=x\n") and not ev.looks_like_evs("bus A kv=1\n")
    assert not ev.looks_like_evs("R1 a b 1k\n")
    from openpe.__main__ import main
    f = os.path.join(ROOT, "evstations", "downtown_hub.evs")
    assert main(["ev", f, "--plot", str(tmp_path / "d.png"), "--sld", str(tmp_path / "s.png"), "--psys", str(tmp_path / "x.psys"),
                 "--policy", "fcfs", "--seed", "4"]) == 0
    out = capsys.readouterr().out
    assert "policy fcfs" in out and "Components" in out
    assert (tmp_path / "d.png").stat().st_size > 8000 and (tmp_path / "s.png").stat().st_size > 5000
    assert "transformer TX" in (tmp_path / "x.psys").read_text() or "transformer TX" in open(tmp_path / "x.psys").read()
    assert main(["ev", f, "--compare"]) == 0
    assert "urgency" in capsys.readouterr().out
    assert main(["run", f]) == 0                                       # `run` recognises station files
    capsys.readouterr()
    assert main(["ev", str(tmp_path / "missing.evs")]) == 2
    bad = tmp_path / "bad.evs"
    bad.write_text("bogus\n")
    assert main(["ev", str(bad)]) == 2


def test_dashboard_and_charge_curve_plots(tmp_path):
    r = ev.simulate(station(ess=ev.EssSpec(200, 100), pv=ev.PvSpec(80)))
    ev.voltage_profile(r)
    fig = ev.plot_dashboard(r, save=str(tmp_path / "dash.png"))
    assert len(fig.axes) >= 4 and (tmp_path / "dash.png").stat().st_size > 20000
    ev.plot_charge_curve(ev.BatteryPack(75, 96, 0.1, 1.8), save=str(tmp_path / "curve.png"))
    assert (tmp_path / "curve.png").stat().st_size > 5000
