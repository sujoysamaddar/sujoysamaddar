"""VLSI / ULSI toolkit: technology scaling, transistor-level CMOS, logic simulation, timing, power, interconnect, sizing, variation, SRAM."""
import math
import random

import numpy as np
import pytest

from openpe import Circuit
from openpe.core.waveforms import Step
from openpe.vlsi import cells, cmos, interconnect, logic, memory, power, sizing, sta, tech, variation


# ------------------------------------------------------------------------------------------ technology
def test_scaling_trends_and_derived_figures():
    rows = tech.scaling_table()
    names = [r[0] for r in rows]
    assert names == ["180nm", "130nm", "90nm", "65nm", "45nm", "28nm", "14nm", "7nm"]
    vdd, fo4, dens, energy, lcrit = (np.array([r[k] for r in rows]) for k in range(1, 6))
    assert np.all(np.diff(vdd) <= 0) and np.all(np.diff(fo4) < 0) and np.all(np.diff(dens) > 0) and np.all(np.diff(energy) < 0)
    assert np.all(np.diff(lcrit) < 0)                                   # interconnect takes over at ever shorter lengths
    assert tech.get("180nm").nand2_area_um2 > 20 * tech.get("14nm").nand2_area_um2
    assert tech.get("45nm").ioff_na_um > 100 * tech.get("180nm").ioff_na_um     # the end of free leakage
    with pytest.raises(KeyError):
        tech.get("3nm")


# ------------------------------------------------------------------------------------------ transistor level
def test_alpha_mos_calibration_polarity_and_subthreshold():
    t = tech.get("65nm")
    n = cmos.AlphaMOS("n", "d", "g", "s", t, "nmos", w=1.0)
    i, gm, gds = n.model(t.vdd, t.vdd)
    assert i == pytest.approx(t.idsat_n * 1e-6, rel=0.08)               # calibrated to the node's Idsat per um
    assert n.model(0.0, t.vdd)[0] < 1e-3 * i                           # off
    assert n.model(t.vth * 0.8, t.vdd)[0] < n.model(t.vth * 1.2, t.vdd)[0] < n.model(t.vdd, t.vdd)[0]
    assert n.model(t.vdd, -0.3)[0] < 0                                  # reverse conduction swaps source and drain
    p = cmos.AlphaMOS("p", "d", "g", "s", t, "pmos", w=1.0)
    assert p.model(t.vdd, t.vdd)[0] == pytest.approx(t.idsat_p * 1e-6, rel=0.08)
    with pytest.raises(ValueError):
        cmos.AlphaMOS("x", "d", "g", "s", t, "bjt")


@pytest.mark.parametrize("node", ["180nm", "65nm"])
def test_inverter_transfer_curve_and_noise_margins(node):
    t = tech.get(node)
    v = cmos.inverter_vtc(t)
    assert 0.4 * t.vdd < v["vm"] < 0.6 * t.vdd and v["gain_max"] > 10
    assert v["voh"] > 0.99 * t.vdd and v["vol"] < 0.01 * t.vdd
    assert v["vil"] < v["vm"] < v["vih"] and v["nml"] > 0.3 * t.vdd and v["nmh"] > 0.3 * t.vdd
    wide_p = cmos.inverter_vtc(t, pn_ratio=4.0)
    assert wide_p["vm"] > v["vm"]                                       # a stronger pull-up moves the threshold up


def test_cmos_gates_implement_their_truth_tables():
    t = tech.get("90nm")
    for kind, adder, table in (("nand", cmos.add_nand, {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 0}),
                               ("nor", cmos.add_nor, {(0, 0): 1, (0, 1): 0, (1, 0): 0, (1, 1): 0})):
        for (a, b), want in table.items():
            c = Circuit(kind)
            c.V("Vdd", "vdd", "0", t.vdd)
            c.V("A", "a", "0", a * t.vdd)
            c.V("B", "b", "0", b * t.vdd)
            adder(c, "G", ["a", "b"], "y", "vdd", t)
            y = c.op()["V(y)"]
            assert (y > 0.9 * t.vdd) if want else (y < 0.1 * t.vdd), (kind, a, b, y)


@pytest.mark.parametrize("node", ["180nm", "65nm", "14nm"])
def test_fo4_model_agrees_with_transistor_level(node):
    t = tech.get(node)
    tp, tphl, tplh = cmos.fo4_delay(t)
    assert t.fo4_ps == pytest.approx(tp, rel=0.35)                      # the calibrated logical-effort FO4 versus the transient simulation
    assert 0.5 < tphl / tplh < 2.0


def test_ring_oscillator_frequency_scales_with_stages():
    t = tech.get("90nm")
    f5, f11 = cmos.ring_oscillator_frequency(t, 5), cmos.ring_oscillator_frequency(t, 11)
    assert f5 / f11 == pytest.approx(11 / 5, rel=0.12)
    tp = cmos.fo4_delay(t, fanout=1.0)[0] * 1e-12                       # FO1 stage delay
    assert f5 == pytest.approx(1.0 / (2 * 5 * tp), rel=0.45)
    with pytest.raises(ValueError):
        cmos.ring_oscillator_frequency(t, 4)


# ------------------------------------------------------------------------------------------ logic simulation
ADDER = """
module fa(a, b, ci, s, co);
  input a, b, ci; output s, co; wire x, y, z;
  xor g1(x, a, b); xor g2(s, x, ci);
  and g3(y, a, b); and g4(z, x, ci); or g5(co, y, z);
endmodule
module add8(a, b, s, cout);
  input [7:0] a, b; output [7:0] s; output cout; wire c1, c2, c3, c4, c5, c6, c7;
  fa f0(.a(a[0]), .b(b[0]), .ci(1'b0), .s(s[0]), .co(c1));
  fa f1(.a(a[1]), .b(b[1]), .ci(c1), .s(s[1]), .co(c2));
  fa f2(.a(a[2]), .b(b[2]), .ci(c2), .s(s[2]), .co(c3));
  fa f3(.a(a[3]), .b(b[3]), .ci(c3), .s(s[3]), .co(c4));
  fa f4(.a(a[4]), .b(b[4]), .ci(c4), .s(s[4]), .co(c5));
  fa f5(.a(a[5]), .b(b[5]), .ci(c5), .s(s[5]), .co(c6));
  fa f6(.a(a[6]), .b(b[6]), .ci(c6), .s(s[6]), .co(c7));
  fa f7(.a(a[7]), .b(b[7]), .ci(c7), .s(s[7]), .co(cout));
endmodule
"""


def test_verilog_ripple_adder_is_functionally_correct():
    nl = logic.parse_verilog(ADDER, "add8")
    assert nl.gate_count == 40 + 8 + 0 or nl.gate_count >= 40
    rng = random.Random(3)
    for _ in range(60):
        a, b = rng.randrange(256), rng.randrange(256)
        sim = logic.LogicSim(nl, "unit", 100)
        sim.set_bus("a", a, 8)
        sim.set_bus("b", b, 8)
        sim.run(10000)
        assert sim.bus("s", 8) + 256 * sim.value("cout") == a + b


def test_carry_propagation_time_grows_with_the_chain():
    nl = logic.parse_verilog(ADDER, "add8")
    sim = logic.LogicSim(nl, "unit", 100)
    sim.set_bus("a", 0, 8)
    sim.set_bus("b", 0xFF, 8)
    sim.run(5000)
    sim.set("a[0]", 1, t=6000)                                          # 0xFF + 1: the carry ripples through all stages
    sim.run(20000)
    last = max(t for t, _ in sim.trace["cout"])
    assert last - 6000 >= 8 * 100                                       # at least two gate delays per stage... conservatively eight
    assert sim.bus("s", 8) == 0 and sim.value("cout") == 1


def test_sequential_verilog_counter_and_x_propagation(tmp_path):
    v = """
    module cnt(clk, q0, q1, q2);
      input clk; output q0, q1, q2; wire d0, d1, d2;
      not g0(d0, q0); xor g1(d1, q1, q0); and g2(t, q0, q1); xor g3(d2, q2, t);
      always @(posedge clk) begin q0 <= d0; q1 <= d1; q2 <= d2; end
    endmodule
    """.replace("and g2(t,", "wire t; and g2(t,")
    nl = logic.parse_verilog(v, "cnt")
    seq = []
    sim = logic.LogicSim(nl, "unit", 10)
    for q in ("q0", "q1", "q2"):
        sim.set(q, 0, 0.0)                                              # reset state
    sim.clock("clk", period=1000, until=9000, first=0)                  # rising edges at 500, 1500, 2500 ...
    for k in range(1, 9):
        sim.run(k * 1000 + 600)
        seq.append(sim.value("q0") + 2 * sim.value("q1") + 4 * sim.value("q2"))
    assert seq == [(k + 1) % 8 for k in range(1, 9)]                    # k + 1 rising edges have occurred: a 3-bit binary counter
    # unknown values propagate
    x = logic.Netlist("x")
    x.inputs = ["a", "b"]
    x.add_net("a"), x.add_net("b")
    x.add_gate("and", ["a", "b"], "y")
    x.add_gate("or", ["a", "b"], "z")
    s = logic.LogicSim(x, "zero")
    s.set("a", 0, 0.0)
    s.run(1)
    assert s.value("y") == 0 and s.value("z") == logic.X                # 0 AND X = 0, 0 OR X = X
    s.set("a", 1, 2.0)
    s.run(3)
    assert s.value("y") == logic.X and s.value("z") == 1
    vcd = s.write_vcd(str(tmp_path / "o.vcd"))
    text = open(vcd).read()
    assert "$enddefinitions" in text and "#0" in text


def test_logic_netlist_validation():
    nl = logic.Netlist()
    nl.add_gate("and", ["a", "b"], "y")
    with pytest.raises(ValueError):
        nl.add_gate("or", ["a", "b"], "y")                              # two drivers
    with pytest.raises(ValueError):
        nl.add_gate("not", ["a", "b"], "z")
    with pytest.raises(ValueError):
        nl.add_gate("nand", ["a"], "z")
    with pytest.raises(ValueError):
        logic.parse_verilog("module m(a); input a; and g(y, a, b); endmodule")      # undeclared nets
    with pytest.raises(ValueError):
        logic.parse_verilog("nothing here")
    with pytest.raises(ValueError):
        logic.LogicSim(nl, "bogus")


def test_inertial_delay_filters_short_pulses():
    nl = logic.Netlist()
    nl.add_gate("buf", ["a"], "y", delay=100.0)
    sim = logic.LogicSim(nl)
    sim.set("a", 0, 0.0)
    sim.set("a", 1, 1000.0)
    sim.set("a", 0, 1050.0)                                             # 50 ps pulse through a 100 ps gate
    sim.run(3000)
    assert all(v == 0 for _, v in sim.trace["y"] if _ > 100)


# ------------------------------------------------------------------------------------------ timing
def _chain(n):
    nl = logic.Netlist("chain")
    nl.inputs = ["i"]
    nl.add_net("i")
    prev = "i"
    for k in range(n):
        prev = nl.add_gate("not", [prev], f"n{k}")
    nl.outputs = [prev]
    return nl


def test_sta_inverter_chain_matches_logical_effort():
    t = tech.get("65nm")
    lib = cells.CellLib(t)
    n = 10
    rep = sta.analyze(_chain(n), lib, clock_period=1e-9, wire_cap_per_fanout=0.0, output_load=lib.input_cap("INV"))
    # every stage drives one identical inverter: delay = tau (p + g h) = 2 tau
    assert rep.critical_path[-1][1] == pytest.approx(n * 2 * lib.tau, rel=1e-9)
    assert rep.worst_slack == pytest.approx(1e-9 - n * 2 * lib.tau)
    assert rep.met and [x for x, _ in rep.critical_path][0] == "i" and len(rep.critical_path) == n + 1
    tight = sta.analyze(_chain(n), lib, clock_period=0.5 * n * 2 * lib.tau, wire_cap_per_fanout=0.0, output_load=lib.input_cap("INV"))
    assert not tight.met and tight.worst_slack < 0
    assert "VIOLATED" in tight.to_text()


def test_sta_registers_hold_and_loops():
    t = tech.get("65nm")
    lib = cells.CellLib(t)
    nl = logic.Netlist("pipe")
    nl.inputs = ["clk", "din"]
    nl.add_net("clk"), nl.add_net("din")
    nl.add_dff("din", "q0", "clk")
    prev = "q0"
    for k in range(6):
        prev = nl.add_gate("nand", [prev, "q0"], f"m{k}")
    nl.add_dff(prev, "q1", "clk")
    nl.outputs = ["q1"]
    rep = sta.analyze(nl, lib, 1e-9, input_delay=50e-12)
    assert rep.met and rep.fmax > 1e9
    assert any("ff1" in e or "->" in e for e in rep.endpoints)
    fast = logic.Netlist("short")
    fast.inputs = ["clk", "d"]
    fast.add_net("clk"), fast.add_net("d")
    fast.add_dff("d", "q0", "clk")
    fast.add_dff("q0", "q1", "clk")                                     # register to register with no logic: hold is critical under skew
    fast.outputs = ["q1"]
    skewed = sta.analyze(fast, lib, 1e-9, skew=50e-12)
    assert skewed.hold_violations
    loop = logic.Netlist("loop")
    loop.add_gate("not", ["b"], "a")
    loop.add_gate("not", ["a"], "b")
    loop.outputs = ["a"]
    with pytest.raises(ValueError, match="loop"):
        sta.analyze(loop, lib, 1e-9)


def test_annotated_delays_drive_the_logic_simulator_consistently_with_sta():
    t = tech.get("65nm")
    lib = cells.CellLib(t)
    nl = _chain(6)
    sta.annotate(nl, lib, wire_cap_per_fanout=0.0, output_load=lib.input_cap("INV"))
    rep = sta.analyze(nl, lib, 1e-9, wire_cap_per_fanout=0.0, output_load=lib.input_cap("INV"))
    sim = logic.LogicSim(nl, "unit")
    sim.set("i", 0, 0.0)
    sim.run(1000)
    sim.set("i", 1, 2000.0)
    sim.run(4000)
    t_out = max(tt for tt, _ in sim.trace[nl.outputs[0]])
    assert (t_out - 2000.0) * 1e-12 == pytest.approx(rep.critical_path[-1][1], rel=0.02)


# ------------------------------------------------------------------------------------------ power
def _and_tree(depth):
    nl = logic.Netlist("tree")
    layer = []
    for k in range(2 ** depth):
        n = f"i{k}"
        nl.inputs.append(n)
        nl.add_net(n)
        layer.append(n)
    level = 0
    while len(layer) > 1:
        nxt = []
        for k in range(0, len(layer), 2):
            nxt.append(nl.add_gate("and", [layer[k], layer[k + 1]], f"a{level}_{k // 2}"))
        layer, level = nxt, level + 1
    nl.outputs = layer
    return nl


def test_probabilistic_activity_matches_simulation_on_a_tree():
    nl = _and_tree(2)
    act = power.activity_probabilistic(nl, input_prob=0.5, input_activity=0.5)
    p_out, a_out = act[nl.outputs[0]]
    assert p_out == pytest.approx(0.5 ** 4) and a_out == pytest.approx(2 * 0.5 ** 4 * (1 - 0.5 ** 4))
    dens = power.activity_probabilistic(nl, mode="density")[nl.outputs[0]][1]
    assert dens > a_out                                                 # transition density over-estimates when inputs change together
    with pytest.raises(ValueError):
        power.activity_probabilistic(nl, mode="x")
    sim = logic.LogicSim(nl, "zero")
    rng = random.Random(1)
    cycles = 4000
    for c in range(cycles):
        for n in nl.inputs:
            sim.set(n, rng.getrandbits(1), c * 10.0)
    sim.run(cycles * 10.0)
    measured = sim.toggles[nl.outputs[0]] / cycles
    assert measured == pytest.approx(a_out, abs=0.02)                  # 0.117 toggles per cycle


def test_power_scales_with_frequency_voltage_and_activity():
    nl = _and_tree(4)
    t = tech.get("65nm")
    lib = cells.CellLib(t)
    act = power.activity_probabilistic(nl)
    p1 = power.estimate(nl, lib, act, 500e6)
    p2 = power.estimate(nl, lib, act, 1e9)
    assert p2.dynamic_w == pytest.approx(2 * p1.dynamic_w) and p2.leakage_w == pytest.approx(p1.leakage_w)
    lib_hi = cells.CellLib(tech.Technology(**{**t.__dict__, "vdd": t.vdd * 1.2}))
    assert power.estimate(nl, lib_hi, act, 500e6).dynamic_w > 1.3 * p1.dynamic_w                      # about (1.2)^2 = 1.44 plus the drive change
    busy = power.estimate(nl, lib, {n: (0.5, 1.0) for n in act}, 500e6)
    assert busy.dynamic_w > 1.5 * p1.dynamic_w
    assert power.estimate(nl, lib, act, 1e9).total_w > p2.dynamic_w and "mW" in p1.to_text()
    leaky = cells.CellLib(tech.get("14nm"))
    assert power.estimate(nl, leaky, act, 1e6).leakage_w > 0
    ff = logic.Netlist("ff")
    ff.inputs = ["clk", "d"]
    ff.add_net("clk"), ff.add_net("d")
    ff.add_dff("d", "q", "clk")
    assert power.estimate(ff, lib, {"q": 0.5}, 1e9).clock_w > 0


# ------------------------------------------------------------------------------------------ interconnect
def test_elmore_delay_on_a_branched_tree():
    tree = {"root": (None, 0.0, 0.0), "a": ("root", 100.0, 1e-12), "b": ("a", 200.0, 2e-12), "c": ("a", 300.0, 3e-12)}
    # to b: R_a (C_a + C_b + C_c) + R_b C_b
    assert interconnect.elmore_delay(tree, "b") == pytest.approx(100 * 6e-12 + 200 * 2e-12)
    assert interconnect.elmore_delay(tree, "c") == pytest.approx(100 * 6e-12 + 300 * 3e-12)


def test_distributed_wire_delay_matches_an_rc_ladder_simulation():
    t = tech.get("65nm")
    length = 1500.0
    rw, cw = interconnect.wire_rc(t, length)
    c = interconnect.ladder_circuit(t, length, sections=80)
    c.V("Vs", "in", "0", Step(1e-12, 0.0, 1.0))
    tau = rw * cw
    res = c.simulate(tau / 2000, 1.2 * tau)
    t50 = res.t[np.argmax(res["V(out)"] >= 0.5)]
    assert t50 / tau == pytest.approx(0.38, abs=0.02) and interconnect.wire_delay(t, length) == pytest.approx(0.38 * tau)
    assert interconnect.wire_delay(t, 2 * length) == pytest.approx(4 * interconnect.wire_delay(t, length))      # quadratic in length


def test_repeaters_help_long_wires_only():
    t = tech.get("65nm")
    assert interconnect.repeaters(t, 50.0).count == 1 and interconnect.repeaters(t, 50.0).speedup == pytest.approx(1.0)
    long = interconnect.repeaters(t, 5000.0)
    assert long.count > 5 and long.speedup > 2 and long.delay_s < long.unrepeated_delay_s
    d10, d20 = interconnect.repeaters(t, 10000.0).delay_s, interconnect.repeaters(t, 20000.0).delay_s
    assert d20 == pytest.approx(2 * d10, rel=0.15)                                      # repeated wires scale linearly


# ------------------------------------------------------------------------------------------ sizing
def test_logical_effort_textbook_properties():
    stages = [sizing.Stage("NAND2"), sizing.Stage("INV"), sizing.Stage("NOR2"), sizing.Stage("INV")]
    plan = sizing.size_path(stages, c_in=1.0, c_load=64.0)
    g = (4 / 3) * 1 * (5 / 3) * 1
    assert plan.path_effort == pytest.approx(g * 64.0) and plan.stage_effort == pytest.approx((g * 64.0) ** 0.25)
    assert plan.delay_tau == pytest.approx(4 * plan.stage_effort + plan.parasitic_tau)
    assert plan.sizes[0] == pytest.approx(1.0)                                         # the first stage presents the stated input capacitance
    assert [round(d - cells.CELLS[s.cell].p, 6) for s, d in zip(stages, plan.delays)] == [round(plan.stage_effort, 6)] * 4   # equal effort per stage
    # no other split of the same total input capacitance beats it
    rng = np.random.default_rng(0)
    g_ = [cells.CELLS[s.cell].g for s in stages]
    p_ = [cells.CELLS[s.cell].p for s in stages]

    def delay(c):
        cs = list(c) + [64.0]
        return sum(g_[k] * cs[k + 1] / cs[k] + p_[k] for k in range(4))
    best = min(delay([1.0, *rng.uniform(1.0, 40.0, 3)]) for _ in range(20000))
    assert plan.delay_tau <= best + 1e-9
    n, f, d = sizing.buffer_chain(1.0, 256.0)
    assert n == 4 and f == pytest.approx(4.0) and d == pytest.approx(20.0)
    with pytest.raises(ValueError):
        sizing.size_path([], 1.0, 1.0)


# ------------------------------------------------------------------------------------------ variation and memory
def test_corners_and_statistical_variation():
    t = tech.get("65nm")
    d = variation.corner_delays(t)
    tt, ff, ss = d[("TT", 1.0, 27.0)], d[("FF", 1.1, -40.0)], d[("SS", 0.9, 125.0)]
    assert tt == pytest.approx(t.fo4_ps, rel=0.05) and ff < tt < ss and ss / ff > 1.8
    fs_fall, fs_rise = variation.edge_delays(t, "FS")
    sf_fall, sf_rise = variation.edge_delays(t, "SF")
    assert fs_fall < t.fo4_ps < fs_rise and sf_rise < t.fo4_ps < sf_fall      # fast NMOS: quick falling edge, slow rising edge, and vice versa
    m12 = variation.path_delay_monte_carlo(t, stages=4, n=20000, seed=1)
    m48 = variation.path_delay_monte_carlo(t, stages=36, n=20000, seed=1)
    assert (m12.sigma_ps / m12.mean_ps) / (m48.sigma_ps / m48.mean_ps) == pytest.approx(3.0, rel=0.15)       # 1 / sqrt(N) averaging
    glob = variation.path_delay_monte_carlo(t, stages=36, sigma_global=0.03, n=20000, seed=1)
    assert glob.sigma_ps / glob.mean_ps > 3 * m48.sigma_ps / m48.mean_ps                                   # a global shift does not average out
    assert 0.4 < m12.yield_at(m12.mean_ps) < 0.6 and m12.yield_at(m12.p99_ps) == pytest.approx(0.99, abs=0.005)
    assert variation.sigma_vth(t, width_um=4 * t.w_unit) == pytest.approx(variation.sigma_vth(t) / 2)


def test_sram_noise_margins():
    t = tech.get("65nm")
    hold, read = memory.snm(t, "hold"), memory.snm(t, "read", beta=2.0)
    assert 0.25 * t.vdd < hold < 0.5 * t.vdd and 0.1 * t.vdd < read < hold
    assert memory.snm(t, "read", beta=1.0) < read < memory.snm(t, "read", beta=3.0)         # a stronger pull-down protects the stored 0
    assert memory.snm(t, "hold", dvth_a=0.06, dvth_b=-0.06) < hold                          # mismatch shrinks the smaller eye
    assert memory.snm(t, "hold", vdd=0.6) < hold
    x = np.linspace(0, 1, 401)
    ideal = np.where(x < 0.5, 1.0, 0.0)
    assert memory.snm_from_curves(x, ideal, ideal) == pytest.approx(0.5, abs=0.02)            # ideal sharp inverters: SNM = Vdd / 2
    assert memory.snm_from_curves(x, x, x) == 0.0                                           # no bistability
    with pytest.raises(ValueError):
        memory.half_cell_vtc(t, mode="write")


def test_cell_library_consistency():
    t = tech.get("65nm")
    lib = cells.CellLib(t)
    assert lib.delay("INV", 1, lib.input_cap("INV")) == pytest.approx(2 * lib.tau)         # FO1 inverter: p + g h = 2
    assert lib.delay("INV", 4, 4 * lib.input_cap("INV")) == pytest.approx(2 * lib.tau)     # scaling drive and load together keeps the delay
    assert lib.delay("NAND2", 1, 0) < lib.delay("NAND3", 1, 0)
    assert lib.delay("NOR2", 0.8, 10e-15) > lib.delay("NAND2", 1.0, 10e-15)                  # equal input capacitance: the NOR has the higher logical effort
    assert cells.cell_for("nand", 2).name == "NAND2" and cells.cell_for("not", 1).name == "INV"
    with pytest.raises(KeyError):
        cells.cell_for("nand", 7)
    assert lib.area_um2("NAND2", 4) < 4 * lib.area_um2("NAND2", 1) and lib.energy_fj("NAND2") > 0
    assert math.isfinite(lib.setup()) and lib.hold() < lib.setup()


# ------------------------------------------------------------------------------------------ generators, scale and CLI
from openpe.vlsi import generators  # noqa: E402


@pytest.mark.parametrize("n", [4, 8, 12])
def test_array_multiplier_is_correct(n):
    nl = generators.array_multiplier(n)
    rng = random.Random(n)
    for _ in range(25):
        a, b = rng.randrange(2 ** n), rng.randrange(2 ** n)
        sim = logic.LogicSim(nl, "unit", 100)
        sim.set_bus("a", a, n)
        sim.set_bus("b", b, n)
        sim.run(1e6)
        assert sim.bus("p", 2 * n) == a * b


def test_counter_lfsr_and_adder_generators():
    c = generators.counter(8)
    sim = logic.LogicSim(c)
    for i in range(8):
        sim.set(f"q[{i}]", 0, 0.0)
    sim.clock("clk", 1000, until=300000)
    sim.run(300000)
    assert sim.bus("q", 8) == 300 % 256
    l = generators.lfsr(8, taps=(8, 6, 5, 4))                         # maximal-length polynomial: period 255
    s = logic.LogicSim(l)
    for i in range(8):
        s.set(f"q[{i}]", 1 if i == 0 else 0, 0.0)
    s.clock("clk", 1000, until=600000)
    states = []
    for k in range(1, 300):
        s.run(k * 1000 + 700)
        states.append(s.bus("q", 8))
    assert len(set(states[:255])) == 255 and states[255] == states[0]
    nl = generators.ripple_adder(16)
    sim = logic.LogicSim(nl, "zero")
    sim.set_bus("a", 40000, 16)
    sim.set_bus("b", 30000, 16)
    sim.set("cin", 0, 0.0)
    sim.run(1)
    assert sim.bus("s", 16) + 65536 * sim.value("cout") == 70000


def test_scale_a_thousand_gate_design_end_to_end():
    nl = generators.array_multiplier(16)                              # about 1.4 thousand gates
    assert nl.gate_count > 1000
    lib = cells.CellLib(tech.get("28nm"))
    rep = sta.analyze(nl, lib, 2e-9)
    assert rep.met and 0.5e9 < rep.fmax < 20e9 and len(rep.critical_path) > 20
    sta.annotate(nl, lib)
    sim = logic.LogicSim(nl)
    rng = random.Random(5)
    cycles = 30
    for k in range(cycles):
        sim.set_bus("a", rng.getrandbits(16), 16, t=k * 2000.0)
        sim.set_bus("b", rng.getrandbits(16), 16, t=k * 2000.0)
    sim.run(cycles * 2000.0 + 1000)
    assert sim.events > 20000
    act = power.activity_from_sim(sim, cycles)
    p_sim = power.estimate(nl, lib, act, 0.5e9)
    p_prob = power.estimate(nl, lib, power.activity_probabilistic(nl), 0.5e9)
    assert p_sim.dynamic_w > 0 and 0.2 < p_prob.dynamic_w / p_sim.dynamic_w < 5.0        # glitching makes the simulated activity higher; same order


def test_vlsi_cli(tmp_path, capsys):
    from openpe.cli import main
    assert main(["vlsi", "scaling"]) == 0
    out = capsys.readouterr().out
    assert "180nm" in out and "7nm" in out
    v = tmp_path / "a.v"
    v.write_text(ADDER)
    assert main(["vlsi", "timing", str(v), "--top", "add8", "--node", "28nm", "--clock-ps", "500"]) == 0
    out = capsys.readouterr().out
    assert "add8" in out and "critical path" in out and "mW" in out
    assert main(["vlsi", "timing"]) == 2
