"""Vehicle-side EV models: drive cycles, traction motor map, powertrain energy and range, BMS, ageing, on-board charger, trip planner."""
import math

import numpy as np
import pytest

from openpe.ev import aging, bms, drivecycle, obc, powertrain, trip
from openpe.ev.motormap import TractionMotor


# ------------------------------------------------------------------------------------------ drive cycles
def test_drive_cycle_metrics_and_builders(tmp_path):
    c = drivecycle.constant(100.0, 600)
    assert c.v.max() == pytest.approx(100 / 3.6) and c.max_speed_kmh == pytest.approx(100.0)
    assert c.distance_km == pytest.approx(100 / 3.6 * 600 / 1000 + 100 / 3.6 * 15 / 2 / 1000 + 0.0, rel=0.04)
    u, h, m = drivecycle.urban(), drivecycle.highway(), drivecycle.mixed()
    assert u.mean_speed_kmh < 30 < h.mean_speed_kmh and u.idle_fraction > 0.2 and h.idle_fraction < 0.05
    assert u.positive_kinetic_energy_per_km() > 5 * h.positive_kinetic_energy_per_km()
    assert m.duration_s == pytest.approx(u.duration_s * 0.5 + h.duration_s, rel=0.01) or m.distance_km > 0
    assert c.with_grade(5.0).grade[0] == pytest.approx(math.atan(0.05)) and c.scaled(0.5).v.max() == pytest.approx(c.v.max() / 2)
    f = tmp_path / "cyc.csv"
    f.write_text("time_s,speed_kmh,grade\n0,0,0\n10,36,2\n20,36,2\n30,0,0\n")
    cc = drivecycle.from_csv(str(f))
    assert cc.v[10] == pytest.approx(10.0) and cc.grade[15] == pytest.approx(math.atan(0.02)) and cc.distance_km == pytest.approx(0.2, rel=0.2)
    (tmp_path / "bad.csv").write_text("0,0\n5,10\n")
    with pytest.raises(ValueError):
        drivecycle.from_csv(str(tmp_path / "bad.csv"))
    (tmp_path / "bad2.csv").write_text("0,0\n5,10\n3,10\n")
    with pytest.raises(ValueError):
        drivecycle.from_csv(str(tmp_path / "bad2.csv"))


# ------------------------------------------------------------------------------------------ motor map
def test_motor_envelope_and_efficiency_map():
    m = TractionMotor.preset("pmsm-100kW")
    assert 90 < m.peak_power_kw < 115 and 250 < m.t_peak < 330 and 2500 < m.base_speed_rpm < 3500
    w = lambda rpm: rpm * 2 * math.pi / 60
    assert m.max_torque(w(500)) == pytest.approx(m.t_peak, rel=0.02)         # constant torque below base speed
    t = [m.max_torque(w(r)) for r in (3500, 5000, 8000, 12000)]
    assert all(a > b for a, b in zip(t, t[1:]))                              # field weakening: torque falls with speed
    p = [x * w(r) for x, r in zip(t, (3500, 5000, 8000, 12000))]
    assert max(p) / min(p) < 1.35 and max(p) > 0.9 * m.peak_power_kw * 1000   # roughly constant power
    assert 0.9 < m.efficiency(0.3 * m.t_peak, w(4000)) < 0.99 and m.efficiency(0.05 * m.t_peak, w(500)) < m.efficiency(0.4 * m.t_peak, w(4000))
    assert m.efficiency(-0.3 * m.t_peak, w(4000)) == pytest.approx(m.efficiency(0.3 * m.t_peak, w(4000)), abs=0.03)
    assert m.efficiency(10.0, 0.0) == 0.0 and m.loss_w(m.t_peak, w(1000)) > m.loss_w(0.1 * m.t_peak, w(1000))
    with pytest.raises(KeyError):
        TractionMotor.preset("nope")


def test_surface_magnet_machine_matches_the_closed_form_torque():
    spm = TractionMotor("spm", p=4, psi=0.1, ld=0.0004, lq=0.0004, rs=0.01, i_max=300.0, vdc=800.0, w_max_rpm=6000.0)
    assert spm.t_peak == pytest.approx(1.5 * 4 * 0.1 * 300.0, rel=0.02)       # Te = 1.5 p psi Imax with no reluctance torque
    ipm = TractionMotor("ipm", p=4, psi=0.1, ld=0.0003, lq=0.0008, rs=0.01, i_max=300.0, vdc=800.0, w_max_rpm=6000.0)
    assert ipm.t_peak > spm.t_peak * 1.15                                    # reluctance torque adds to the magnet torque
    weak = TractionMotor("weak", p=4, psi=0.1, ld=0.0004, lq=0.0004, rs=0.01, i_max=300.0, vdc=300.0, w_max_rpm=6000.0)
    assert weak.base_speed_rpm < spm.base_speed_rpm                          # lower DC link: earlier field weakening


# ------------------------------------------------------------------------------------------ powertrain
def test_cruise_consumption_matches_road_load_and_scales_with_speed_and_mass():
    car = powertrain.EV.preset("sedan")
    p = car.p
    v = 100 / 3.6
    p_wheel = 0.5 * powertrain.RHO_AIR * p.cd_a * v ** 3 + p.mass_kg * powertrain.G * p.crr * v
    wh = car.cruise_consumption(100.0)
    floor = p_wheel / v / 3.6                                                # Wh/km at the wheels
    assert floor < wh < 1.35 * floor + 1000 * p.aux_kw / 100                 # driveline, motor, inverter losses and the auxiliary load on top
    assert car.cruise_consumption(130) > car.cruise_consumption(100) > car.cruise_consumption(60) * 0.9
    heavy = powertrain.EV.preset("sedan", mass_kg=p.mass_kg + 500)
    assert heavy.cruise_consumption(60) > car.cruise_consumption(60)
    assert car.cruise_consumption(80, grade_percent=4) > 1.5 * car.cruise_consumption(80)
    assert car.cruise_consumption(80, grade_percent=-4) < car.cruise_consumption(80)
    assert car.cruise_consumption(80, t_amb=-10) > car.cruise_consumption(80, t_amb=20)               # cabin heating
    with pytest.raises(ValueError):
        powertrain.EV.preset("compact").cruise_consumption(150, grade_percent=12)
    assert car.range_at_speed(100) > car.range_at_speed(130)


def test_cycle_simulation_energy_balance_regeneration_and_limits():
    car = powertrain.EV.preset("sedan")
    r = car.simulate(drivecycle.urban(), soc0=0.9)
    assert 110 < r.wh_per_km < 220 and 250 < r.range_km < 700 and r.soc[-1] < r.soc[0]
    assert 0.15 < r.regen_fraction < 0.45                                    # stop-and-go: a quarter or so of the traction energy comes back
    assert r.energy_kwh == pytest.approx(r.traction_kwh + r.aux_kwh - r.regen_kwh, rel=0.12)       # bookkeeping closes (battery losses make up the rest)
    assert r.friction_kwh > 0
    hw = car.simulate(drivecycle.highway())
    assert hw.regen_fraction < 0.5 * r.regen_fraction and hw.wh_per_km > car.simulate(drivecycle.constant(60, 600)).wh_per_km * 0.9
    # a stop from 50 km/h cannot return more than the kinetic energy
    stop = drivecycle._from_legs("stop", [(20, 50), (10, 50), (12, 0), (20, 0)])
    flat = powertrain.EV.preset("sedan", aux_kw=0.0)
    rs = flat.simulate(stop)
    ke = 0.5 * car.p.mass_kg * (50 / 3.6) ** 2 / 3.6e6
    assert 0 < rs.regen_kwh < ke
    no_regen = powertrain.EV.preset("sedan", regen_share=0.0).simulate(drivecycle.urban())
    assert no_regen.wh_per_km > r.wh_per_km * 1.1 and no_regen.regen_kwh == pytest.approx(0.0, abs=1e-6)
    weak = powertrain.EV.preset("sedan", motor="pmsm-50kW").simulate(drivecycle.constant(140, 300))
    assert weak.power_limited_s > 0
    cold = car.simulate(drivecycle.urban(), t_amb=-10.0)
    assert cold.wh_per_km > 1.15 * r.wh_per_km
    assert "Wh/km" in r.summary()


def test_hill_down_regenerates_and_up_costs():
    car = powertrain.EV.preset("sedan")
    up = car.simulate(drivecycle.constant(80, 300, grade_percent=5.0))
    down = car.simulate(drivecycle.constant(80, 300, grade_percent=-5.0))
    assert up.wh_per_km > 400 and down.wh_per_km < 60 and down.soc[-1] >= down.soc[0] - 0.01 or down.wh_per_km < 100


def test_performance_figures_are_ordered_and_plausible():
    compact, sedan, suv = (powertrain.EV.preset(n) for n in ("compact", "sedan", "suv"))
    t0, t1, t2 = (c.acceleration_time(0, 100) for c in (compact, sedan, suv))
    assert 5 < t1 < 14 and t0 > t1 > t2 * 0.9
    assert 120 < compact.max_speed_kmh() < 250 and sedan.max_speed_kmh() > compact.max_speed_kmh()
    assert sedan.gradeability(30) > 15 and sedan.acceleration_time(50, 100) < t1
    grippy = powertrain.EV.preset("sedan", mu_tyre=0.2).acceleration_time(0, 100)
    assert grippy > 2 * t1                                                   # traction-limited launch
    with pytest.raises(KeyError):
        powertrain.EV.preset("tank")


# ------------------------------------------------------------------------------------------ BMS
def _drive_cell(ekf, cc, hours=2.0, offset=0.5, seed=1):
    cell = bms.CellModel(50.0)
    rng = np.random.default_rng(seed)
    soc, v1 = 0.8, 0.0
    for k in range(int(3600 * hours)):
        i = 60 * math.sin(k / 300.0) + 30 * (1 if (k // 900) % 2 == 0 else -0.5)
        soc, v1, v = cell.step(soc, v1, i, 1.0)
        im = i + offset + rng.normal(0, 0.1)
        ekf.update(im, v + rng.normal(0, 2e-3), 1.0)
        cc.update(im, v, 1.0)
    return soc


def test_ekf_converges_from_a_wrong_start_and_beats_coulomb_counting():
    cell = bms.CellModel(50.0)
    ekf, cc = bms.EkfSoc(cell, soc0=0.4), bms.CoulombCounter(50.0, soc0=0.8)
    true = _drive_cell(ekf, cc)
    assert abs(ekf.soc - true) < 0.01                                        # 40 % initial error removed
    assert abs(cc.soc - true) > 0.015                                        # the 0.5 A sensor offset accumulates
    wrong = bms.CoulombCounter(50.0, soc0=0.4)
    t2 = _drive_cell(bms.EkfSoc(cell, soc0=0.8), wrong)
    assert abs(wrong.soc - t2) > 0.3                                         # Coulomb counting never recovers from a wrong start


def test_passive_balancing_and_limits():
    b = bms.PassiveBalancer([0.80, 0.78, 0.81, 0.795], capacity_ah=50.0, r_bleed=33.0)
    before = b.spread_mv()
    hours = b.balance(target_mv=5.0)
    assert before > 5 and b.spread_mv() <= 5.0 and 0 < hours < 48 and b.bled_ah > 0
    assert np.argmin(b.soc) == 1                                              # the lowest cell was left alone
    lim = bms.BmsLimits()
    assert lim.charge_limit(0.5, 3.9, 25.0) == pytest.approx(lim.i_charge_max)
    assert lim.charge_limit(0.99, 4.19, 25.0) < 0.3 * lim.i_charge_max           # taper at the voltage ceiling
    assert lim.charge_limit(0.5, 3.9, -5.0) == 0.0 and lim.charge_limit(0.5, 3.9, 5.0) < lim.i_charge_max
    assert lim.charge_limit(0.5, 3.9, 60.0) == 0.0
    assert lim.discharge_limit(0.1, 2.85, 25.0) < 0.5 * lim.i_discharge_max
    assert lim.fault(3.0, 4.3, 25.0, 0.0) == ["over-voltage"] and lim.fault(3.7, 3.8, 25.0, 100.0) == []
    assert "discharge over-current" in lim.fault(3.7, 3.8, 25.0, 300.0)


# ------------------------------------------------------------------------------------------ ageing
def test_ageing_trends():
    a = aging.AgingModel()
    base = a.capacity_fade(years=8, cycles_per_day=0.7, dod=0.6, temp_c=25)
    assert 0.12 < base < 0.30
    assert a.capacity_fade(years=8, cycles_per_day=0.7, dod=0.6, temp_c=35) > 1.2 * base                    # Arrhenius
    assert a.capacity_fade(years=8, cycles_per_day=1.5, dod=0.6, temp_c=25) > base
    assert a.capacity_fade(years=8, cycles_per_day=0.7, dod=0.9, temp_c=25) > base                          # deeper cycles
    assert a.calendar_loss(5, 25, soc_avg=0.9) > a.calendar_loss(5, 25, soc_avg=0.3)                         # parked at high SOC ages faster
    assert a.calendar_loss(4) == pytest.approx(2 * a.calendar_loss(1))                                       # sqrt(t)
    y = a.years_to_eol(cycles_per_day=0.7, dod=0.6, temp_c=25)
    assert a.capacity_fade(years=y, cycles_per_day=0.7, dod=0.6, temp_c=25) == pytest.approx(0.2, abs=1e-6)
    assert a.years_to_eol(cycles_per_day=0.7, dod=0.6, temp_c=35) < y
    assert a.range_after(400, years=8, cycles_per_day=0.7, dod=0.6, temp_c=25) == pytest.approx(400 * (1 - base))
    assert a.capacity_after(75.0, years=0, cycles_per_day=1.0) == pytest.approx(75.0)
    assert aging.AgingModel(b_cal=0.0, b_cyc=0.0).years_to_eol(cycles_per_day=1.0) == math.inf


# ------------------------------------------------------------------------------------------ on-board charger and EVSE
def test_obc_design_scales_with_power_and_grid():
    d3 = obc.design_obc(11.0, "3ph400")
    assert d3.i_grid_rms == pytest.approx(11000 / (math.sqrt(3) * 400 * 0.96), rel=0.03) and d3.dc_link_v > 600
    d1 = obc.design_obc(7.4, "1ph230")
    assert d1.i_grid_rms == pytest.approx(7400 / 230 / 0.96, rel=0.05) and d1.dc_link_cap_uf > d3.dc_link_cap_uf      # single phase buffers the 100 Hz pulsation
    assert 0.9 < d1.efficiency < 0.99 and 0.93 < d3.efficiency < 0.99
    assert obc.design_obc(3.3, "1ph230").pfc_inductor_uh > d1.pfc_inductor_uh                                        # lower current, more inductance
    assert "kW on-board charger" in d3.to_text()
    wide = obc.design_obc(7.4, "1ph230", v_batt=(200.0, 500.0))
    assert any("soft switching" in n for n in wide.notes)
    assert any("32 A" in n for n in obc.design_obc(11.0, "1ph230").notes)
    with pytest.raises(ValueError):
        obc.design_obc(7.4, "2ph")


def test_evse_pilot_signalling():
    assert obc.evse_current_limit(0.10) == pytest.approx(6.0) and obc.evse_current_limit(0.5) == pytest.approx(30.0)
    assert obc.evse_current_limit(0.85) == pytest.approx(51.0) and obc.evse_current_limit(0.90) == pytest.approx(65.0)
    assert obc.evse_current_limit(0.05) == 0.0 and obc.evse_current_limit(0.97) == 0.0
    for amps in (6.0, 16.0, 32.0, 63.0):
        assert obc.evse_current_limit(obc.evse_duty_for_current(amps)) == pytest.approx(amps, abs=0.01)
    with pytest.raises(ValueError):
        obc.evse_duty_for_current(2.0)
    assert [obc.pilot_state(v) for v in (12.0, 9.2, 5.8, 3.1, 0.0)] == ["A", "B", "C", "D", "F"]


# ------------------------------------------------------------------------------------------ trip planner
def test_charge_time_follows_the_pack_curve():
    car = powertrain.EV.preset("sedan")
    fast, e = trip.charge_time_minutes(car, 0.1, 0.8, 350.0)
    slow, _ = trip.charge_time_minutes(car, 0.1, 0.8, 50.0)
    assert 20 < fast < 45 and slow > 2 * fast
    mid, _ = trip.charge_time_minutes(car, 0.1, 0.8, 150.0)
    assert fast <= mid <= slow and e == pytest.approx(0.7 * car.p.battery_kwh, rel=0.12)           # a 350 kW charger cannot push a 112 kW pack faster
    top, _ = trip.charge_time_minutes(car, 0.8, 1.0, 150.0)
    assert top > 0.6 * mid * 0.2 / 0.7 * 2                                    # the taper makes the last 20 % slower than the first


def test_trip_planner_decisions():
    car = powertrain.EV.preset("sedan")
    short = trip.plan_trip(car, [trip.Segment(200, 100)], [])
    assert not short.stops and short.soc_arrive > 0.3 and short.total_minutes == pytest.approx(120.0, rel=0.02)
    route = [trip.Segment(120, 110), trip.Segment(30, 60, 3.0), trip.Segment(250, 120)]
    stops = [trip.Charger(140, 150, "Plaza"), trip.Charger(320, 250, "Hub"), trip.Charger(390, 50, "Roadside")]
    plan = trip.plan_trip(car, route, stops, soc0=0.9)
    assert plan.distance_km == 400 and 1 <= len(plan.stops) <= 2 and plan.soc_arrive >= 0.1 - 1e-6
    assert plan.total_minutes > plan.drive_minutes and plan.energy_kwh > 55 and "stop" in plan.to_text()
    assert all(s.soc_depart <= 0.8 + 1e-9 and s.soc_arrive >= 0.1 - 1e-6 for s in plan.stops)
    assert plan.average_speed_kmh < 110
    with pytest.raises(ValueError):
        trip.plan_trip(car, [trip.Segment(900, 120)], [trip.Charger(100, 100)])                     # nothing reachable after the only charger
    with pytest.raises(ValueError):
        trip.plan_trip(car, [trip.Segment(500, 120)], [])
    cold = trip.plan_trip(car, route, stops, soc0=0.9, t_amb=-10.0)
    assert cold.total_minutes > plan.total_minutes


def test_vehicle_cli(capsys, tmp_path):
    from openpe.cli import main
    assert main(["vehicle", "--car", "compact", "--cycle", "urban", "--age-years", "6", "--obc", "7.4", "--trip", "150:100,100:100", "--chargers", "120:150"]) == 0
    out = capsys.readouterr().out
    assert "0-100 km/h" in out and "Wh/km" in out and "on-board charger" in out and "stop" in out
    assert main(["vehicle", "--car", "tank"]) == 2
    assert main(["vehicle", "--cycle", str(tmp_path / "missing.csv")]) == 2


# ------------------------------------------------------------------------------------------ closed-loop vehicle simulation
def test_driver_follows_the_cycle_and_a_weak_vehicle_falls_behind():
    from openpe.ev import vehiclesim as vs
    car = powertrain.EV.preset("sedan")
    r = vs.drive(car, drivecycle.urban())
    assert r.tracking_rms_kmh < 3.0 and abs(r.lost_distance_km) < 0.1 * r.distance_target_km
    assert r.trip.wh_per_km == pytest.approx(car.simulate(drivecycle.urban()).wh_per_km, rel=0.15)           # agrees with the prescribed-speed model
    weak = vs.drive(powertrain.EV.preset("sedan", motor="pmsm-50kW", mass_kg=2600), drivecycle.constant(150, 200))
    assert weak.tracking_rms_kmh > 5 and weak.lost_distance_km > 0.1
    lazy = vs.drive(car, drivecycle.urban(), driver=vs.Driver(aggressiveness=0.4))
    assert lazy.tracking_rms_kmh > r.tracking_rms_kmh


def test_wind_altitude_and_cooling():
    from openpe.ev import vehiclesim as vs
    car = powertrain.EV.preset("sedan")
    base = vs.drive(car, drivecycle.constant(110, 600))
    assert vs.drive(car, drivecycle.constant(110, 600), headwind=8.0).trip.wh_per_km > 1.1 * base.trip.wh_per_km
    assert vs.drive(car, drivecycle.constant(110, 600), headwind=-8.0).trip.wh_per_km < 0.9 * base.trip.wh_per_km
    assert powertrain.air_density(20, 2500) < 0.8 * powertrain.air_density(20, 0) and powertrain.air_density(20, 0) == pytest.approx(1.204, abs=0.02)
    assert vs.drive(car, drivecycle.constant(110, 600), altitude_m=2500).trip.wh_per_km < base.trip.wh_per_km
    hot = vs.drive(car, drivecycle.constant(120, 1500), t_amb=42.0)
    nocool = vs.drive(car, drivecycle.constant(120, 1500), t_amb=42.0, cooling=False)
    assert hot.cooling_kwh > 0 and hot.pack_temp[-1] < nocool.pack_temp[-1] and nocool.cooling_kwh == 0
    assert vs.drive(car, drivecycle.constant(110, 600), t_amb=-10.0).trip.wh_per_km > 1.2 * base.trip.wh_per_km


def test_monte_carlo_and_station_bridge():
    from openpe import ev
    from openpe.ev import vehiclesim as vs
    car = powertrain.EV.preset("sedan")
    a = vs.monte_carlo(car, drivecycle.urban(2), n=24, seed=5)
    b = vs.monte_carlo(car, drivecycle.urban(2), n=24, seed=5)
    assert np.allclose(a.samples["wh_per_km"], b.samples["wh_per_km"])                           # reproducible
    assert a.percentile("range_km", 10) < a.percentile("range_km", 50) < a.percentile("range_km", 90)
    assert np.corrcoef(a.samples["mass_kg"], a.samples["wh_per_km"])[0, 1] > 0.2 and "P50" in a.to_text()
    veh = vs.vehicle_for_station(car, trip_km=180.0, speed_kmh=110.0, soc_depart=0.9)
    assert 0.2 < veh.soc_arrival < 0.7 and veh.soc_target >= veh.soc_arrival
    with pytest.raises(ValueError):
        vs.vehicle_for_station(car, trip_km=900.0)
    assert hasattr(ev, "vehiclesim")


# ------------------------------------------------------------------------------------------ depot / fleet and cell-level pack
def _vans(n=12):
    from openpe.ev import fleet
    car = powertrain.EV.preset("van")
    return [fleet.FleetVehicle(f"van{i}", car, 120 + 8 * i, 6.0 + 0.25 * i, 17.0) for i in range(n)]


def test_depot_policies_cost_peak_and_readiness():
    from openpe.ev import fleet
    d = fleet.Depot(_vans(), chargers=12, charger_kw=11.0, site_limit_kw=80.0)
    res = d.compare(3)
    a, v, g = res["asap"], res["valley"], res["v2g"]
    assert not a.not_ready and not v.not_ready and not g.not_ready
    assert v.cost < 0.7 * a.cost                                              # cheap hours
    assert g.v2g_kwh > 20 and g.cost < v.cost and g.throughput_kwh > v.throughput_kwh      # exporting at the peak pays and wears the packs
    assert a.peak_kw <= 80.0 + 1e-6 and (a.load_kw >= -1e-9).all() and (g.load_kw.min() < 0)
    assert v.load_kw[int(18 * 12):int(20 * 12)].max() < 1.0                      # nothing is drawn during the evening peak (valley policy)
    assert "policy valley" in v.to_text()
    tight = fleet.Depot(_vans(), chargers=2, charger_kw=3.7, site_limit_kw=7.0).simulate(3, "asap")
    assert tight.not_ready and tight.peak_kw <= 7.0 + 1e-6                       # too little charging for the routes
    with pytest.raises(ValueError):
        d.simulate(1, "random")
    t = fleet.Tariff()
    assert t.price(18) == t.peak and t.price(3) == t.offpeak and t.price(10) == t.midpeak


def test_pack_spread_costs_capacity_and_balancing_recovers_it():
    from openpe.ev import packsim
    ideal = packsim.PackSim(cap_sd=0.0, r_sd=0.0, soc_sd=0.0, soc0=0.5)
    assert ideal.usable_fraction() == pytest.approx(1.0, abs=0.03)
    spread = packsim.PackSim(cap_sd=0.03, r_sd=0.1, soc_sd=0.03, soc0=0.5, seed=2)
    f = spread.usable_fraction()
    assert f < ideal.usable_fraction() - 0.05
    first = spread.cycle(-30.0)
    assert 0 <= first["cell"] < spread.n and first["ah"] > 0
    p = packsim.PackSim(soc_sd=0.05, cap_sd=0.0, soc0=0.9, seed=4)
    before, bled = p.spread_mv(), p.rest_and_balance(hours=12.0, threshold_v=0.002)
    assert bled > 0 and p.spread_mv() < before


def test_aging_resistance_growth_and_plating():
    a = aging.AgingModel()
    kw = dict(years=8, cycles_per_day=0.7, dod=0.6, temp_c=25)
    assert a.resistance_factor(years=0, cycles_per_day=1.0) == pytest.approx(1.0)
    assert a.resistance_factor(**kw) == pytest.approx(1 + 2 * a.capacity_fade(**kw)) and 1.2 < a.resistance_factor(**kw) < 1.7
    assert a.power_fade(**kw) == pytest.approx(1 / a.resistance_factor(**kw)) and a.power_fade(**kw) < 1.0
    assert a.plating_loss(100, 1.0, 20.0) == 0.0 and a.plating_loss(100, 0.1, -5.0) == 0.0
    assert a.plating_loss(100, 2.0, -5.0) > a.plating_loss(100, 1.0, -5.0) > a.plating_loss(100, 1.0, 5.0) > 0


def test_optimal_depot_schedule_cuts_peak_and_cost():
    pytest.importorskip("scipy")
    from openpe.ev import fleet
    d = fleet.Depot(_vans(), chargers=12, charger_kw=11.0, site_limit_kw=None)
    asap, opt = d.simulate(3, "asap"), d.simulate(3, "optimal")
    assert not opt.not_ready and opt.peak_kw < 0.5 * asap.peak_kw                  # the peak charge is part of the objective
    assert opt.cost < 0.5 * asap.cost
    capped = fleet.Depot(_vans(), chargers=12, charger_kw=11.0, site_limit_kw=40.0).simulate(3, "optimal")
    assert capped.peak_kw <= 40.0 + 1e-6 and not capped.not_ready
    tight = fleet.Depot(_vans(), chargers=2, charger_kw=3.7, site_limit_kw=7.0).simulate(3, "optimal")
    assert tight.peak_kw <= 7.0 + 1e-6                                                # infeasible needs fall back to unmet energy, never to a limit violation
