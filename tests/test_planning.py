"""EV charging-station design and planning: queueing, cost and economics, the sizing search, the expansion plan, the .evs brief."""
import math
import os
from dataclasses import replace

import numpy as np
import pytest

import openpe.ev as ev
from openpe.ev.components import CHARGERS, TRANSFORMERS
from openpe.power import PowerSystemError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------ queueing and charging time
def test_erlang_b_matches_the_closed_form_and_the_textbook_table():
    for a, n in ((1.0, 1), (2.0, 2), (5.0, 7), (10.0, 18)):
        direct = (a ** n / math.factorial(n)) / sum(a ** k / math.factorial(k) for k in range(n + 1))
        assert ev.erlang_b(a, n) == pytest.approx(direct, rel=1e-12)
    assert ev.erlang_b(1.0, 1) == pytest.approx(0.5) and ev.erlang_b(2.0, 2) == pytest.approx(0.4)
    assert ev.outlets_for(10.0, 0.01) == 18                                   # the classic Erlang-B table: 10 erlangs at 1 % need 18 channels
    assert ev.outlets_for(0.0) == 0
    assert ev.outlets_for(5.0, 0.05) < ev.outlets_for(5.0, 0.01)              # a stricter target needs more outlets
    assert ev.erlang_b(5.0, 3) > ev.erlang_b(5.0, 8)


def test_faster_chargers_shorten_the_time_on_the_outlet():
    sedan = ev.CATALOG["sedan"]
    t50, t150, t350 = (ev.charge_hours(sedan, 0.1, 0.8, p) for p in (50, 150, 350))
    assert t50 > 2 * t150 > 0 and t150 >= t350                                # the car's own limit caps the benefit of 350 kW
    assert t50 == pytest.approx(0.7 * 75 / 50, rel=0.12)                      # 52.5 kWh at about 50 kW
    brief = ev.Brief(mix={"sedan": 1.0})
    assert ev.fast_session_hours(brief, "DC50") > ev.fast_session_hours(brief, "DC150")
    assert ev.peak_hour_fraction("uniform") == pytest.approx(1 / 24)
    assert ev.peak_hour_fraction("retail") > ev.peak_hour_fraction("uniform")


def test_analytic_start_scales_with_demand_and_picks_a_charger():
    small = ev.analytic_start(ev.Brief(vehicles_per_day=60, dc_share=0.5))
    big = ev.analytic_start(ev.Brief(vehicles_per_day=300, dc_share=0.5))
    assert big.n_dc > small.n_dc and big.n_ac > small.n_ac
    assert ev.analytic_start(ev.Brief(dc_share=0.0)).n_dc == 0 and ev.analytic_start(ev.Brief(dc_share=1.0)).n_ac == 0
    assert ev.analytic_start(ev.Brief(dc_type="DC350")).dc_type == "DC350"
    assert ev.analytic_start(ev.Brief(mix={"truck": 1.0})).ac_type == "AC22"
    assert ev.analytic_start(ev.Brief(mix={"sedan": 1.0})).ac_type == "AC11"


# ------------------------------------------------------------------------------------ cost and economics
def test_textbook_economics():
    flows = [-100.0, 60.0, 60.0]
    assert ev.npv(flows, 0.10) == pytest.approx(-100 + 60 / 1.1 + 60 / 1.21, rel=1e-12)
    assert ev.irr(flows) == pytest.approx(0.1306623, abs=1e-6)                 # the root of -100 + 60/(1+r) + 60/(1+r)^2
    assert ev.npv(flows, ev.irr(flows)) == pytest.approx(0.0, abs=1e-6)
    assert ev.payback_years(flows) == pytest.approx(1 + 40 / 60)
    assert ev.payback_years([-100.0, 10.0, 10.0]) is None and ev.irr([-1.0, -1.0]) is None
    assert ev.lcoc([100.0, 10.0], [0.0, 1000.0], 0.0) == pytest.approx(0.11)


def station(n_dc=2, n_ac=3, ess=None, pv=None, tx=1000, cable=150):
    cl = ev.Cluster("A", [CHARGERS["DC150"]] * n_dc + [CHARGERS["AC11"]] * n_ac, 100.0, ev.cable_by_area(cable), 1, ess, pv)
    return ev.Station("t", ev.GridSpec(), TRANSFORMERS[tx], 1, [cl])


def test_capital_cost_items_add_up_and_scale():
    cm = ev.CostModel()
    items = cm.capex_items(station())
    equip = sum(v for k, v in items.items() if k != "Contingency")
    assert items["Contingency"] == pytest.approx(0.10 * equip) and cm.capex(station()) == pytest.approx(equip + items["Contingency"])
    assert items["Transformer"] == 27000.0 and items["Grid connection"] == 1000 * 60.0
    assert items["Chargers (installed)"] == pytest.approx((2 * CHARGERS["DC150"].cost_eur + 3 * CHARGERS["AC11"].cost_eur) * 1.25)
    more = cm.capex_items(station(n_dc=4, n_ac=3))["Chargers (installed)"]
    assert more - items["Chargers (installed)"] == pytest.approx(2 * CHARGERS["DC150"].cost_eur * 1.25)
    ess = cm.capex_items(station(ess=ev.EssSpec(200, 100)))["Stationary storage"]
    assert ess == pytest.approx(200 * 350 + 100 * 120)
    assert cm.capex_items(station(pv=ev.PvSpec(50)))["Solar"] == pytest.approx(50 * 800)
    assert cm.opex_year(station(n_dc=4)) > cm.opex_year(station(n_dc=2))
    cheap = ev.CostModel(ess_eur_per_kwh=100.0)
    assert cheap.capex_items(station(ess=ev.EssSpec(200, 100)))["Stationary storage"] < ess


# ------------------------------------------------------------------------------------ building and evaluating
def brief(**kw):
    kw.setdefault("vehicles_per_day", 80)
    kw.setdefault("dc_share", 0.55)
    kw.setdefault("shape", "retail")
    kw.setdefault("park_hours", 2.0)
    kw.setdefault("park_target", 0.65)
    return ev.Brief("t", **kw)


def test_build_station_matches_the_spec():
    b = brief()
    sp = ev.Spec(n_dc=4, n_ac=10, dc_type="DC150", ac_type="AC11", ess_kwh=200, ess_kw=100, pv_kwp=40, vehicles_per_day=80)
    st = ev.build_station(b, sp)
    assert sum(1 for _, c in st.all_chargers() if c.kind == "dc") == 4 and sum(1 for _, c in st.all_chargers() if c.kind == "ac") == 10
    assert len(st.clusters) == 2                                                  # one cluster per eight outlets
    assert sum(c.ess.kwh for c in st.clusters if c.ess) == pytest.approx(200) and sum(c.pv.kwp for c in st.clusters if c.pv) == 40
    for cl in st.clusters:                                                        # the feeder carries what its cluster can draw
        peak = sum(c.rated_kw / c.efficiency(c.rated_kw) for c in cl.chargers) * 0.8
        assert cl.feeder_limit_kw() * 1.25 >= peak
    limited = ev.build_station(brief(site=ev.Site(import_limit_kw=200)), sp)
    assert limited.transformer.kva <= 400 and limited.import_limit_kw() <= 200 + 1e-9    # storage on the LV side: the transformer carries the net import


def test_evaluation_averages_seeds_and_reports_the_targets():
    b = brief()
    st = ev.build_station(b, ev.analytic_start(b))
    e = ev.evaluate(st, b)
    assert e.seeds == 3 and 0 <= e.lost_pct <= 100 and 0 <= e.met_pct <= 100 and e.revenue > 0
    single = [ev.evaluate(st, b, seeds=(s,)) for s in b.seeds]
    assert e.lost_pct == pytest.approx(np.mean([x.lost_pct for x in single]), rel=1e-9)
    names = [c[0] for c in ev.planning.check_targets(e, b)]
    assert len(names) == 4
    strict = ev.planning.check_targets(e, b, margin=0.5)
    loose = ev.planning.check_targets(e, b)
    assert sum(c[3] for c in strict) <= sum(c[3] for c in loose)


# ------------------------------------------------------------------------------------ the sizing search
def test_design_meets_the_targets_and_is_cheaper_than_the_queueing_start():
    b = brief()
    start_station = ev.build_station(b, ev.analytic_start(b))
    d = ev.design_station(b)
    assert d.feasible and all(c[3] for c in d.checks)
    assert d.capex < ev.CostModel().capex(start_station)                           # the trim step removed over-provision
    assert any("trimmed" in n for n in d.notes)
    assert d.spec.n_dc + d.spec.n_ac < ev.analytic_start(b).n_dc + ev.analytic_start(b).n_ac
    assert sum(d.capex_items.values()) == pytest.approx(d.capex)
    a = d.annual()
    assert a["operating margin"] == pytest.approx(a["revenue"] - a["energy cost"] - a["demand charge"] - a["running cost"])
    text = d.to_text()
    assert "feasible" in text and "Capital cost" in text and "TOTAL" in text


def test_more_demand_needs_more_outlets_and_costs_more():
    lo, hi = ev.design_station(brief(vehicles_per_day=50)), ev.design_station(brief(vehicles_per_day=200))
    assert hi.spec.n_dc + hi.spec.n_ac > lo.spec.n_dc + lo.spec.n_ac and hi.capex > lo.capex


def test_a_grid_limit_makes_the_search_add_storage_and_a_tight_site_stops_it():
    b = brief(vehicles_per_day=150, dc_share=0.9, shape="commuter", park_hours=1.0, dc_type="DC150",
              site=ev.Site(import_limit_kw=400, max_outlets=24))
    d = ev.design_station(b)
    assert d.spec.ess_kwh > 0 and any("storage" in h["action"] for h in d.history)
    assert d.station.import_limit_kw() <= 400 + 1e-9
    nostore = ev.design_station(replace(b, site=replace(b.site, allow_storage=False)))
    assert nostore.spec.ess_kwh == 0 and (not nostore.feasible or nostore.capex < d.capex + 1)
    small = ev.design_station(replace(brief(), site=ev.Site(max_outlets=4)))
    assert small.spec.n_dc + small.spec.n_ac <= 4 and not small.feasible and small.notes
    poor = ev.design_station(replace(brief(), site=ev.Site(budget=50_000)))
    assert not poor.feasible and any("budget" in n for n in poor.notes)


def test_unreachable_targets_are_reported_not_chased():
    # a one-hour stay cannot bring a car from about 35 % to 95 % at its own 11 kW limit: more infrastructure does not help
    b = brief(vehicles_per_day=60, dc_share=0.0, park_hours=1.0, park_target=0.95)
    d = ev.design_station(b)
    assert d.spec.n_dc == 0 and d.evaluation.met_pct > 85                           # sessions the vehicle could reach, do reach it


# ------------------------------------------------------------------------------------ sweeps, options, export
def test_sweep_shows_the_service_cost_tradeoff():
    b = brief(vehicles_per_day=150)
    d = ev.design_station(b)
    rows = ev.sweep(b, d.spec, "n_dc", [1, 2, d.spec.n_dc, d.spec.n_dc + 2])
    assert [r["value"] for r in rows][0] == 1
    assert rows[0]["lost %"] > rows[-1]["lost %"] and rows[0]["capex"] < rows[-1]["capex"]
    assert "targets" in ev.sweep_text(rows, "DC outlets")
    dem = ev.sweep(b, d.spec, "vehicles_per_day", [40, 80, 160])
    assert dem[0]["lost %"] <= dem[-1]["lost %"] + 1e-9
    ess = ev.sweep(b, d.spec, "ess_kwh", [0, 200])
    assert ess[1]["capex"] > ess[0]["capex"]


def test_compare_options_orders_cost_and_service():
    b = brief(vehicles_per_day=100)
    rows = ev.compare_options(b, {"base": {}, "with storage": {"ess_kwh": 300.0, "ess_kw": 150.0}, "with solar": {"pv_kwp": 100.0}})
    by = {r["option"]: r for r in rows}
    assert by["with storage"]["capex"] > by["base"]["capex"] and by["with solar"]["capex"] > by["base"]["capex"]
    assert all(r["payback"] is None or r["payback"] > 0 for r in rows)


def test_designed_station_exports_to_evs_and_round_trips():
    d = ev.design_station(brief(vehicles_per_day=60))
    text = d.to_evs()
    case = ev.parse_evs(text, "designed")
    st = case.station
    assert [len(c.chargers) for c in st.clusters] == [len(c.chargers) for c in d.station.clusters]
    assert st.transformer.kva == d.station.transformer.kva and st.vehicles_per_day == d.station.vehicles_per_day
    out_text, out = ev.run_evs(case)
    assert "EV charging station" in out_text and out["result"].summary()["vehicles served"] > 0


# ------------------------------------------------------------------------------------ the expansion plan
def test_expansion_plan_economics_are_consistent():
    b = brief(vehicles_per_day=70)
    d = ev.design_station(b)
    plan = ev.plan_expansion(b, d, years=6, growth=0.12)
    assert len(plan.staged) == len(plan.upfront) == 6
    assert plan.staged[0].vehicles == pytest.approx(70) and plan.staged[-1].vehicles == pytest.approx(70 * 1.12 ** 5)
    outlets = [r.n_dc + r.n_ac for r in plan.staged]
    assert all(b2 >= a2 for a2, b2 in zip(outlets, outlets[1:]))                 # a staged build only adds
    assert plan.staged[0].capex == pytest.approx(d.capex)
    for key in ("staged", "upfront"):
        s = plan.summary[key]
        assert len(s["flows"]) == 7 and s["flows"][0] < 0
        assert s["npv"] == pytest.approx(ev.npv(s["flows"], plan.cost.discount_rate))
        assert s["capex"] == pytest.approx(sum(r.capex for r in (plan.staged if key == "staged" else plan.upfront)))
    assert plan.upfront[0].capex > 0 and all(r.capex == 0 for r in plan.upfront[1:])
    better = "staging" if plan.summary["staged"]["npv"] >= plan.summary["upfront"]["npv"] else "building for the final year"
    assert better in plan.summary["recommendation"]
    assert "Staged build-out" in plan.to_text() and "net present value" in plan.to_text()


def test_plan_flags_years_the_site_cannot_keep_up():
    b = brief(vehicles_per_day=100, dc_share=0.9, park_hours=1.0, dc_type="DC150",
              site=ev.Site(import_limit_kw=300, max_outlets=14, max_ess_kwh=200))
    plan = ev.plan_expansion(b, None, years=5, growth=0.25)
    assert any(not r.ok for r in plan.staged) and "Warning" in plan.summary["recommendation"]
    assert sum(1 for r in plan.staged if not r.ok) == plan.summary["years_missing_targets"]["staged"]


# ------------------------------------------------------------------------------------ the .evs brief and tools
def test_design_briefs_parse_and_run():
    case = ev.load_evs(os.path.join(ROOT, "evstations", "design_retail_park.evs"))
    assert case.design["max_lost_pct"] == 3.0 and case.site["max_outlets"] == 40 and case.plan["years"] == 10
    b = ev.brief_from_case(case)
    assert b.vehicles_per_day == 120 and b.shape == "retail" and b.park_target == 0.65 and b.targets.min_met_pct == 85.0
    assert b.site.max_outlets == 40 and b.site.max_clusters == 4 and b.dc_type is None
    limited = ev.brief_from_case(ev.load_evs(os.path.join(ROOT, "evstations", "design_highway_limited.evs")))
    assert limited.site.import_limit_kw == 400 and limited.dc_type == "DC150" and limited.site.max_ess_kwh == 1500


def test_design_file_end_to_end_and_cli(tmp_path, capsys):
    from openpe.__main__ import main
    f = os.path.join(ROOT, "evstations", "design_retail_park.evs")
    text, out = ev.run_evs(ev.load_evs(f))
    assert out["design"].feasible and out["plan"] is not None and len(out["sweep"]) == 5
    assert "Expansion plan" in text and "Distribution at the peak" in text and "Components" in text
    fig = out["plot"](save=str(tmp_path / "d.png"))
    assert len(fig.axes) >= 4 and (tmp_path / "d.png").stat().st_size > 20000
    assert main(["ev", f, "--export", str(tmp_path / "designed.evs"), "--plot", str(tmp_path / "p.png")]) == 0
    assert "designed station written" in capsys.readouterr().out
    assert main(["ev", str(tmp_path / "designed.evs")]) == 0                          # the designed station simulates as an ordinary file


@pytest.mark.parametrize("bad, msg", [
    ("design max_lost_pct=x\n", "not a number"),
    ("design dc_type=NOPE\n", "unknown charger type"),
    ("site budget=abc\ndesign\n", "not a number"),
    ("plan years=ten\ndesign\n", "not a number"),
])
def test_design_brief_errors(bad, msg):
    with pytest.raises(PowerSystemError) as e:
        ev.parse_evs(bad)
    assert msg in str(e.value)


def test_cost_overrides_in_the_file(tmp_path):
    f = tmp_path / "b.evs"
    f.write_text("station vehicles=40 dc_share=0.5\nfleet shape=retail park_hours=2 park_target=0.65\ndesign\ncosts ess_eur_per_kwh=100 bogus=1\n")
    with pytest.raises(PowerSystemError, match="costs"):
        ev.run_evs(ev.load_evs(str(f)))
    f.write_text("station vehicles=40 dc_share=0.5\nfleet shape=retail park_hours=2 park_target=0.65\ndesign\ncosts maintenance_pct=0.05\n")
    text, out = ev.run_evs(ev.load_evs(str(f)))
    assert out["design"].cost.maintenance_pct == 0.05
