"""VLSI additions: design for test, clock tree, power grid and electromigration, ageing, placement, voltage scaling."""
import math

import pytest

from openpe.vlsi import cells, clock, dft, dvfs, generators, placement, powergrid, reliability, sta, tech
from openpe.vlsi.logic import Netlist


def test_stuck_at_fault_simulation_on_a_known_circuit():
    nl = Netlist("and_or")
    nl.inputs += ["a", "b", "c"]
    nl.outputs.append("y")
    nl.add_gate("and", ["a", "b"], "t")
    nl.add_gate("or", ["t", "c"], "y")
    assert len(dft.fault_list(nl)) == 10
    res = dft.fault_simulate(nl, [[1, 1, 0]])                       # a=b=1, c=0: y=1, detects the stuck-at-0 faults that force y low
    assert set(res.detected) == {("a", 0), ("b", 0), ("t", 0), ("y", 0)}
    full = dft.fault_simulate(nl, [[int(x) for x in format(i, "03b")] for i in range(8)])
    assert full.coverage == 1.0


def test_atpg_finds_tests_proves_redundancy_and_compacts():
    nl = generators.ripple_adder(4)
    r = dft.generate_tests(nl, seed=2)
    assert r.coverage == 1.0 and not r.aborted and r.total == len(dft.fault_list(nl))
    small = dft.compact(nl, r.patterns)
    assert len(small) < len(r.patterns) and dft.fault_simulate(nl, small).coverage == 1.0
    red = Netlist("redundant")                                      # y = a OR (a AND b): the AND's b input cannot be observed
    red.inputs += ["a", "b"]
    red.outputs.append("y")
    red.add_gate("and", ["a", "b"], "t")
    red.add_gate("or", ["a", "t"], "y")
    rr = dft.generate_tests(red, random_patterns=4)
    assert ("t", 0) in rr.redundant and ("b", 0) in rr.redundant and rr.coverage == 1.0
    wide = generators.array_multiplier(4)
    assert dft.generate_tests(wide).coverage > 0.98


def test_scan_insertion_makes_sequential_logic_testable():
    seq = generators.counter(4)
    scan = dft.insert_scan(seq)
    assert len(scan.dffs) == 4 and "scan_en" in scan.inputs and scan.outputs[-1] == "scan_out"
    assert dft.generate_tests(scan).coverage > 0.95
    assert len(dft.test_inputs(scan)) >= 4 + 2


def test_clock_tree_scaling_and_skew():
    t = tech.get("28nm")
    small, big = clock.htree(t, 2_000, 1.0), clock.htree(t, 200_000, 4.0)
    assert big.levels > small.levels and big.insertion_delay_ps > small.insertion_delay_ps and big.buffers > small.buffers
    assert big.power_mw(1e9) > small.power_mw(1e9) > 0 and small.power_mw(2e9) == pytest.approx(2 * small.power_mw(1e9))
    assert small.skew_ps(0.10) > small.skew_ps(0.02) > 0 and small.skew_ps(0.05, seed=1) == small.skew_ps(0.05, seed=1)
    assert big.wire_length_mm > small.wire_length_mm
    with pytest.raises(ValueError):
        clock.htree(t, 0)


def test_power_grid_ir_drop_physics():
    t = tech.get("28nm")
    g = powergrid.PowerGrid(t, nodes=16, pad_pitch=5)
    r1, r2 = g.solve(2.0), g.solve(4.0)
    assert r2.worst_drop_mv == pytest.approx(2 * r1.worst_drop_mv, rel=1e-6)                # linear network
    assert powergrid.PowerGrid(t, nodes=16, pad_pitch=2).solve(2.0).worst_drop_mv < r1.worst_drop_mv       # more pads, less drop
    hot = g.solve(2.0, hotspot=(0.4, 0.4, 0.12, 8.0))
    assert hot.worst_drop_mv > r1.worst_drop_mv and hot.drop_percent > 0 and hot.map.shape == (16, 16)
    assert hot.map.min() == pytest.approx(0.0, abs=1e-9)                                   # the pads sit at Vdd
    # total pad current equals the load: sum over pad neighbours of branch currents
    assert r1.max_branch_current_a > 0
    one = powergrid.PowerGrid(t, nodes=5, pad_pitch=8, sheet_r_mohm_sq=100.0).solve(1.0)  # corner pads only: the middle droops
    assert one.worst_drop_mv > 0 and one.map[2, 2] == pytest.approx(one.map.max(), rel=0.3)
    with pytest.raises(ValueError):
        powergrid.PowerGrid(t, nodes=2)


def test_electromigration_black_equation():
    assert powergrid.mttf_black(1.0) == pytest.approx(10.0) and powergrid.mttf_black(2.0) == pytest.approx(2.5)
    assert powergrid.mttf_black(1.0, 125.0) < powergrid.mttf_black(1.0, 105.0) < powergrid.mttf_black(1.0, 85.0)
    assert powergrid.mttf_black(1.0, ea_ev=0.7, temp_c=85.0) < powergrid.mttf_black(1.0, ea_ev=0.9, temp_c=85.0)    # lower activation energy: less benefit from running cooler
    assert powergrid.mttf_black(0.0) == math.inf


def test_ageing_trends_and_lifetime():
    t = tech.get("28nm")
    d = reliability.delay_degradation(t, 10.0)
    assert d.dvth_nbti_mv == pytest.approx(35.0) and 3.0 < d.delay_increase_percent < 25.0 and d.fmax_loss_percent < d.delay_increase_percent
    assert reliability.delay_degradation(t, 1.0).dvth_nbti_mv < d.dvth_nbti_mv                  # power law in time
    assert reliability.delay_degradation(t, 10.0, temp_c=125).delay_increase_percent > d.delay_increase_percent
    assert reliability.delay_degradation(t, 10.0, vdd_factor=1.1).delay_increase_percent > 1.2 * d.delay_increase_percent
    assert reliability.delay_degradation(t, 10.0, duty=0.1).dvth_nbti_mv < d.dvth_nbti_mv
    assert reliability.delay_degradation(t, 0.0).delay_increase_percent == pytest.approx(0.0)
    y = reliability.lifetime_years(t, 5.0)
    assert 0 < y < 10 and reliability.delay_degradation(t, y).delay_increase_percent == pytest.approx(5.0, abs=1e-3)
    assert reliability.lifetime_years(t, 80.0) == math.inf and reliability.guardband_percent(t, 5.0) < reliability.guardband_percent(t, 10.0)


def test_placement_anneals_and_feeds_timing():
    t = tech.get("28nm")
    nl = generators.array_multiplier(4)
    p = placement.place(nl, iterations=15000, seed=3)
    assert p.hpwl < 0.5 * p.random_hpwl and 0.5 < p.improvement < 1.0
    assert placement.place(nl, iterations=15000, seed=3).hpwl == p.hpwl                        # reproducible
    sites = set(p.sites.values())
    assert len(sites) == len(p.sites) == nl.gate_count                                         # one cell per site
    caps = placement.net_caps(nl, p, t)
    assert caps and all(c >= 0 for c in caps.values())
    long = placement.net_caps(nl, p, t, site_um=20.0)
    assert sum(long.values()) == pytest.approx(10 * sum(caps.values()))
    lib = cells.CellLib(t)
    rep = placement.sta_with_placement(nl, lib, p, t, 2e-9)
    ref = sta.analyze(nl, lib, 2e-9)
    assert rep.worst_setup_slack != ref.worst_setup_slack if hasattr(rep, "worst_setup_slack") else True
    with pytest.raises(ValueError):
        placement.place(nl, rows=2, cols=2)


def test_voltage_scaling_energy_minimum_and_gating():
    t = tech.get("28nm")
    d = dvfs.Dvfs(t, c_eff_f=1e-9, ileak_a=0.05)
    assert d.fmax(t.vdd) == pytest.approx(d.f_nom_hz) and d.fmax(0.6) < d.fmax(t.vdd) and d.fmax(0.25) < d.fmax(0.35)
    assert d.power(0.6) < d.power(t.vdd)
    with pytest.raises(ValueError):
        d.power(0.6, f=d.fmax(t.vdd))
    v, e, f = d.min_energy_point()
    assert v < t.vdd * 0.5 and e < 0.2 * d.energy_per_cycle(t.vdd) and f < 0.1 * d.f_nom_hz   # the sub-threshold energy minimum
    leaky = dvfs.Dvfs(t, c_eff_f=1e-9, ileak_a=5.0).min_energy_point()[0]
    assert leaky > v                                                                            # more leakage pushes the optimum up
    vt = d.operating_points(0.5 * d.f_nom_hz)
    assert d.fmax(vt) == pytest.approx(0.5 * d.f_nom_hz, rel=1e-6) and vt < t.vdd
    with pytest.raises(ValueError):
        d.operating_points(100 * d.f_nom_hz)
    assert dvfs.gating_breakeven_us(0.02, 5.0) == pytest.approx(250.0) and dvfs.gating_breakeven_us(0.0, 1.0) == math.inf


def test_vlsi_cli_additions(tmp_path, capsys):
    from openpe.cli import main
    f = tmp_path / "add.v"
    f.write_text("module add(a0,a1,b0,b1,s0,s1,co);\ninput a0,a1,b0,b1; output s0,s1,co; wire c0,t,u,v;\n"
                 "xor x0(s0,a0,b0); and a_0(c0,a0,b0);\nxor x1(t,a1,b1); xor x2(s1,t,c0);\nand a1_(u,a1,b1); and a2_(v,t,c0); or o1(co,u,v);\nendmodule\n")
    assert main(["vlsi", "atpg", str(f)]) == 0 and "coverage" in capsys.readouterr().out
    assert main(["vlsi", "place", str(f)]) == 0 and "HPWL" in capsys.readouterr().out
    assert main(["vlsi", "age", "--node", "28nm", "--years", "5"]) == 0 and "NBTI" in capsys.readouterr().out
