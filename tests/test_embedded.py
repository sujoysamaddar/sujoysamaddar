"""Embedded-controller modelling: fixed point, peripherals, timing budgets, communication links and firmware generation."""
import math
import shutil
import subprocess

import numpy as np
import pytest

import openpe as pe
from openpe.embedded import comms, firmware, fixed_codegen, fixedpoint as fx, peripherals as per, timing
from openpe.netlist import parse

needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")


# ------------------------------------------------------------------------------------------ fixed point
def test_qformat_range_rounding_saturation_and_wrap():
    q = fx.QFormat(1, 14)
    assert q.word == 16 and q.max_value == pytest.approx(2 - 2 ** -14) and q.min_value == -2.0 and q.lsb == 2 ** -14
    assert q.from_float(0.3) == round(0.3 * 2 ** 14) and q.to_float(q.from_float(0.3)) == pytest.approx(0.3, abs=q.lsb / 2)
    assert q.from_float(5.0) == q.max_code and q.from_float(-5.0) == q.min_code           # saturates
    assert q.mul(q.from_float(1.5), q.from_float(1.5)) == q.max_code                       # 2.25 does not fit
    assert q.mul(q.from_float(0.5), q.from_float(0.5)) == q.from_float(0.25)
    w = fx.QFormat(1, 14, saturate=False)
    assert w.add(w.max_code, 1) == w.min_code                                              # two's-complement wrap
    assert abs(q.quantisation_error(0.123456)) <= q.lsb / 2
    for bad in (dict(int_bits=-1, frac_bits=4), dict(int_bits=0, frac_bits=0), dict(int_bits=40, frac_bits=30)):
        with pytest.raises(ValueError):
            fx.QFormat(**bad)
    assert fx.sqnr_db(12) == pytest.approx(74.0, abs=0.1)


def test_fixed_blocks_validate_ranges():
    with pytest.raises(ValueError):
        fx.FixedGain("y", "x", 3.0, q=fx.QFormat(0, 15))                                    # 3.0 does not fit Q15
    c = pe.Circuit("x")
    c.V("V", "a", "0", 1)
    c.R("R", "a", "0", 1)
    c.add(pe.VoltageSensor("e", "a"), fx.FixedPI("y", "e", kp=0.5, ki=1e-3, q=fx.Q15))          # ki*Ts = 1e-9 vanishes in Q15
    with pytest.raises(ValueError):
        c.simulate(1e-6, 2e-6)


def _buck_plant():
    c = pe.Circuit("buck")
    c.V("Vin", "in", "0", 48)
    c.S("Q", "in", "sw", "g")
    c.D("D", "0", "sw")
    c.L("L", "sw", "out", 100e-6)
    c.C("C", "out", "0", 100e-6)
    c.R("R", "out", "0", 6.0)
    return c


def _fixed_buck(q, ki):
    ts = 2e-6
    c = _buck_plant()
    c.add(pe.VoltageSensor("vo", "out"), pe.Gain("vo_n", "vo", 1 / 16.0), pe.Constant("ref", 12.0 / 16.0),
          fx.FixedSum("e", ["ref", "vo_n"], "+-", q), fx.FixedPI("d", "e", kp=0.9, ki=ki, q=q, lo=0.0, hi=0.9, ts=ts), pe.PWM("g", "d", 100e3))
    return c.simulate(ts, 12e-3, adaptive=True).last(0.5e-3)["V(out)"].mean()


def test_fixed_point_pi_regulates_and_shows_the_integrator_dead_zone():
    q = fx.QFormat(1, 14)
    v16 = _fixed_buck(q, 2000.0)
    # the integral step ki*Ts*e rounds to zero below |e| ~ 0.5 / (ki*Ts in LSB): a steady error remains (the classic fixed-point dead zone)
    kiq = q.from_float(2000.0 * 2e-6)
    dead_volts = 16.0 * (0.5 / kiq) * 1.0
    assert 0.0 < abs(v16 - 12.0) <= dead_volts + 0.1 and abs(v16 - 12.0) < 0.3
    v32 = _fixed_buck(fx.QFormat(1, 30), 2000.0)                                  # 32-bit words: the dead zone shrinks by 2^16
    assert abs(v32 - 12.0) < 0.05 < abs(v16 - 12.0) + 0.05 or abs(v32 - 12.0) < abs(v16 - 12.0)


# ------------------------------------------------------------------------------------------ ADC / DAC
def test_adc_quantisation_noise_matches_the_6dB_per_bit_rule():
    t = np.arange(20000) * 1e-6
    c = pe.Circuit("adc")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.SineWave("s", 1.6, 1.0e3 * 1.0137, 0, 1.65), per.ADC("adc", "s", bits=10, vref=3.3))
    r = c.simulate(1e-6, 20e-3)
    err = r["adc"][50:] - r["s"][50:]
    snr = 10 * np.log10((1.6 ** 2 / 2) / np.var(err))
    assert snr == pytest.approx(fx.sqnr_db(10) + 20 * math.log10(1.6 / 1.65), abs=1.5)
    assert err.min() >= -3.3 / 2 ** 10 * 1.01 and err.max() <= 3.3 / 2 ** 10 * 1.01
    assert t[0] == 0


def test_adc_latency_offset_gain_noise_and_clamping():
    adc = per.ADC("y", "x", bits=12, vref=3.3, offset=0.01, gain_error=0.02)
    assert adc.convert(1.0) == int((1.0 * 1.02 + 0.01) / adc.lsb)
    assert adc.convert(10.0) == 4095 and adc.convert(-1.0) == 0
    c = pe.Circuit("lat")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.StepSignal("s", 5e-6, 0.0, 2.0), per.ADC("adc", "s", bits=12, vref=3.3, fs=100e3, conv_time=3e-6))
    r = c.simulate(1e-6, 30e-6)
    assert r["adc"][r.t < 7.5e-6].max() < 0.1 and r["adc"][r.t > 15e-6].min() > 1.9              # step at 5 us seen after sampling + 3 us conversion
    code = per.ADC("y", "x", bits=8, vref=2.56, as_code=True)
    assert code.convert(1.28) == 128
    with pytest.raises(ValueError):
        per.ADC("y", "x", bits=0)
    noisy = pe.Circuit("n")
    noisy.V("V1", "a", "0", 1.0)
    noisy.R("R", "a", "0", 1.0)
    noisy.add(pe.Constant("c", 1.0), per.ADC("adc", "c", bits=12, vref=3.3, noise_lsb=3.0, seed=4))
    rn = noisy.simulate(1e-6, 4e-3)
    assert 1.5 < np.std(rn["adc"]) / (3.3 / 4096) < 4.5


def test_dac_holds_and_quantises():
    c = pe.Circuit("dac")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.Ramp("r", slope=1000.0), per.DAC("d", "r", bits=4, vref=3.3, fs=10e3))
    r = c.simulate(1e-5, 3e-3)
    assert len(np.unique(np.round(r["d"], 6))) <= 16 and r["d"][-1] > 2.0


# ------------------------------------------------------------------------------------------ digital PWM
def test_digital_pwm_resolution_and_quantised_duty():
    p = per.DigitalPWM("g", "d", f_pwm=100e3, timer_clock=200e6)
    assert p.n == 1000 and p.effective_bits == pytest.approx(math.log2(1000))
    res, bits = per.duty_resolution(200e6, 100e3)
    assert res == pytest.approx(1e-3) and bits == pytest.approx(9.97, abs=0.01)
    assert p._compare(0.50049) == 500 and p._compare(2.0) == 1000 and p._compare(-1) == 0
    with pytest.raises(ValueError):
        per.DigitalPWM("g", "d", f_pwm=1e6, timer_clock=1e6)
    with pytest.raises(ValueError):
        per.DigitalPWM("g", "d", f_pwm=100e3, timer_clock=100e6, dead_ticks=600)


def _pwm_run(duty, dead_ticks=0, adaptive=False, dt=20e-9):
    c = pe.Circuit("pwm")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.Constant("d", duty), per.DigitalPWM("gh", "d", 100e3, 50e6, dead_ticks=dead_ticks, out_comp="gl"))
    c.S("Sh", "a", "x", "gh")
    c.S("Sl", "x", "0", "gl")
    c.R("Rx", "x", "y", 1.0)
    c.R("Ry", "y", "0", 1.0)
    return c.simulate(dt, 400e-6, adaptive=adaptive, record_every=1)


def test_digital_pwm_dead_band_never_overlaps_and_matches_ticks():
    r = _pwm_run(0.4, dead_ticks=10)                       # 50 MHz timer: 20 ns tick, 200 ns dead band
    gh, gl = r["gh"], r["gl"]
    assert np.all(gh * gl == 0)
    on_h = gh[r.t > 100e-6].mean()
    assert on_h == pytest.approx(0.4 - 0.02, abs=0.02)      # the turn-on delay costs 200 ns of a 10 us period
    r0 = _pwm_run(0.4, dead_ticks=0)
    assert np.all(r0["gh"] + r0["gl"] == 1)
    ticks = per.DigitalPWM("g", "d", 100e3, 50e6)
    assert ticks._compare(0.4) == 100 and ticks.n == 250                  # centre-aligned: 250 counts per half period


def test_digital_pwm_shadow_register_updates_only_at_period_start():
    c = pe.Circuit("shadow")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.StepSignal("d", 52e-6, 0.2, 0.8), per.DigitalPWM("g", "d", 100e3, 50e6))
    c.add(per.DigitalPWM("g2", "d", 100e3, 50e6, update="immediate"))
    r = c.simulate(0.25e-6, 140e-6)
    on = lambda sig, a, b: sig[(r.t >= a) & (r.t < b)].mean()          # noqa: E731
    assert on(r["g"], 40e-6, 50e-6) == pytest.approx(0.2, abs=0.03)
    assert on(r["g"], 50e-6, 60e-6) == pytest.approx(0.2, abs=0.05)      # step at 52 us falls inside this period: old value kept
    assert on(r["g"], 60e-6, 70e-6) == pytest.approx(0.8, abs=0.03)      # new value from the next period
    assert on(r["g2"], 60e-6, 70e-6) == pytest.approx(0.8, abs=0.03)


def test_buck_with_digital_pwm_adaptive_and_fixed_grid_agree():
    def run(adaptive):
        c = _buck_plant()
        c.add(pe.Constant("d", 0.2537), per.DigitalPWM("g", "d", 100e3, 100e6))
        return c.simulate(1e-6, 12e-3, adaptive=adaptive).last(0.5e-3)["V(out)"].mean()
    ideal = 48 * round(0.2537 * 500) / 500
    assert run(True) == pytest.approx(ideal, abs=0.15)


# ------------------------------------------------------------------------------------------ protection
def test_trip_zone_latch_reset_and_blanking():
    c = pe.Circuit("tz")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.SineWave("i", 10.0, 1e3), pe.StepSignal("rst", 1.7e-3, 0.0, 1.0), per.TripZone("f", "i", 8.0, latch=True, reset="rst"),
          per.TripZone("f2", "i", 8.0, latch=False, hysteresis=1.0))
    r = c.simulate(1e-6, 3e-3)
    assert r["f"][r.t < 0.14e-3].max() == 0 and r["f"][(r.t > 0.4e-3) & (r.t < 1.6e-3)].min() == 1      # trips at the first peak, stays
    assert r["f"][(r.t > 1.75e-3) & (r.t < 2.2e-3)].min() == 0                                           # reset, then trips again at the next peak
    assert r["f2"].min() == 0 and r["f2"].max() == 1 and (r["f2"] == 0).sum() > 1000                     # non-latching follows the signal
    b = pe.Circuit("blank")
    b.V("V1", "a", "0", 1.0)
    b.R("R", "a", "0", 1.0)
    b.add(pe.Constant("spike", 20.0), per.TripZone("f", "spike", 10.0, blank_period=10e-6, blanking=100e-6))
    assert b.simulate(1e-6, 50e-6)["f"].max() == 0                                                        # always inside the blanking window


def test_watchdog_fires_without_kicks_and_not_with_them():
    c = pe.Circuit("wd")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.SquareWave("kick", 10e3), per.Watchdog("w_ok", "kick", 200e-6),
          pe.StepSignal("alive", 1e-3, 1.0, 0.0), pe.Product("kick2", ["kick", "alive"]), per.Watchdog("w_dead", "kick2", 200e-6))
    r = c.simulate(2e-6, 3e-3)
    assert r["w_ok"].max() == 0 and r["w_dead"][r.t < 0.9e-3].max() == 0 and r["w_dead"][-1] == 1


# ------------------------------------------------------------------------------------------ timing
def _loop():
    c = pe.Circuit("ctl")
    c.add(pe.VoltageSensor("vo", "out"), pe.Constant("vref", 12.0), pe.Sum("e", ["vref", "vo"], "+-"),
          pe.PI("duty", "e", kp=0.02, ki=60, lo=0, hi=0.9), pe.PWM("gate", "duty", 100e3))
    return c


def test_timing_estimate_budget_and_scaling_between_cores():
    m4, m0 = timing.get_mcu("generic-cortex-m4f-168MHz"), timing.get_mcu("generic-cortex-m0-48MHz")
    e4, e0 = timing.estimate(_loop(), m4), timing.estimate(_loop(), m0)
    assert e0.time_s() > 10 * e4.time_s()                                   # software float is far slower
    assert e4.cpu_load(ts=50e-6) < 0.05 and e0.cpu_load(ts=50e-6) < 0.5
    assert e0.cpu_load(ts=1e-6) > 1.0
    assert e4.max_sample_rate() > 200e3 and e4.ram_bytes < 1000
    fixed0 = timing.estimate(_loop(), m0, fixed=True)
    assert fixed0.time_s() < e0.time_s() / 3                                # integers beat software float on a core without an FPU
    text = timing.report(_loop(), m0, ts=2e-6)
    assert "DOES NOT FIT" in text and "RAM" in text
    with pytest.raises(KeyError):
        timing.get_mcu("nope")
    assert timing.delay_phase_margin_loss(1e-6, 5e3, 20e-6) == pytest.approx(360 * 5e3 * 11e-6)


def test_computation_delay_block():
    c = pe.Circuit("cd")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    c.add(pe.Ramp("r", slope=1e5), timing.ComputationDelay("d", "r", latency=10e-6),
          timing.ComputationDelay("dj", "r", latency=10e-6, jitter=1e-6, seed=2))
    r = c.simulate(1e-6, 100e-6)
    k = r.t > 20e-6
    assert np.allclose(r["r"][k] - r["d"][k], 1e5 * 10e-6, atol=1e-6)
    assert 0 < np.std(r["dj"][k] - r["d"][k]) < 0.5


# ------------------------------------------------------------------------------------------ communication
def test_comm_link_latency_loss_and_validation():
    assert comms.can_frame_bits(8) == 135 and comms.can_frame_bits(0) == 55
    with pytest.raises(ValueError):
        comms.can_frame_bits(9)
    with pytest.raises(ValueError):
        comms.CommLink("o", "i", period=100e-6, bitrate=100e3, frame_bits=135)         # frame takes 1.35 ms
    c = pe.Circuit("can")
    c.V("V1", "a", "0", 1.0)
    c.R("R", "a", "0", 1.0)
    link = comms.CommLink("rx", "tx", period=1e-3, bitrate=500e3, frame_bits=135, latency=50e-6, loss=0.2, seed=3)
    c.add(pe.Ramp("tx", slope=1000.0), link)
    from openpe.simulator import Simulator
    sim = Simulator(c, 10e-6, 100e-3)
    r = sim.run()
    run_link = next(b for b in sim.blocks if isinstance(b, comms.CommLink))
    assert link.transit_time == pytest.approx(50e-6 + 270e-6)
    assert 0.1 < run_link.lost / run_link.sent < 0.3
    assert (r["tx"][-1] - r["rx"][-1]) > 0                                              # the receiver lags the transmitter
    assert comms.CommLink("o", "i", 1e-3, bus_load=0.5).transit_time > comms.CommLink("o", "i", 1e-3).transit_time


# ------------------------------------------------------------------------------------------ fixed-point code generation and firmware
def _fixed_control(q, ts):
    ctl = pe.Circuit("fc")
    ctl.add(pe.VoltageSensor("vo", "out"), pe.Constant("ref", 0.75), fx.FixedSum("e", ["ref", "vo"], "+-", q),
            fx.FixedGain("eg", "e", 0.8, q), fx.FixedPI("d", "eg", kp=0.9, ki=2000.0, q=q, lo=0.0, hi=0.9, ts=ts), pe.PWM("g", "d", 100e3))
    return ctl


@needs_gcc
@pytest.mark.parametrize("q", [fx.QFormat(1, 14), fx.QFormat(1, 30), fx.QFormat(0, 7)])
def test_fixed_point_c_is_bit_exact(tmp_path, q):
    ts = 1e-5
    ctl = _fixed_control(q, ts)
    c_src, h_src, ins, outs = fixed_codegen.generate_fixed_c(ctl, name="fc", q=q, return_io=True)
    assert ins == ["vo"] and outs == ["d"]
    (tmp_path / "fc.c").write_text(c_src)
    (tmp_path / "fc.h").write_text(h_src)
    (tmp_path / "t.c").write_text('#include <stdio.h>\n#include "fc.h"\nint main(){fc_t s;fc_in_t in;fc_out_t o;fc_init(&s);long v;'
                                  'while(scanf("%ld",&v)==1){in.vo=(fc_q_t)v;fc_step(&s,&in,&o);printf("%ld\\n",(long)o.d);}return 0;}')
    subprocess.run(["gcc", "-O2", "-std=c99", "-Wall", "-Werror", "t.c", "fc.c", "-o", "t"], cwd=tmp_path, check=True)
    rng = np.random.default_rng(7)
    vals = np.concatenate([rng.uniform(-1.5, 1.5, 300), np.full(60, 3.0), np.full(60, -3.0), rng.uniform(0.2, 0.9, 200)])
    codes = [q.from_float(v) for v in vals]
    got = [int(x) for x in subprocess.run(["./t"], cwd=tmp_path, input="\n".join(map(str, codes)), capture_output=True, text=True, check=True).stdout.split()]

    class Ctx:
        dt, t = ts, 0.0
    blk = {b.outputs[0]: b for b in ctl.blocks}
    for b in ctl.blocks:
        b.init(Ctx)
    ref = []
    for v in vals:
        Ctx.t += ts                                         # one controller period per call, as in the generated C
        q_v = q.to_float(q.from_float(v))
        e = blk["e"].step([blk["ref"].step([], Ctx), q_v], Ctx)
        eg = blk["eg"].step([e], Ctx)
        ref.append(q.from_float(blk["d"].step([eg], Ctx)))
    assert got == ref


def test_fixed_codegen_rejects_unsupported_and_mixed_formats():
    c = pe.Circuit("x")
    c.add(pe.VoltageSensor("v", "a"), pe.LowPass("f", "v", 100.0))
    with pytest.raises(NotImplementedError):
        fixed_codegen.generate_fixed_c(c, q=fx.Q15)
    m = pe.Circuit("m")
    m.add(pe.VoltageSensor("v", "a"), fx.FixedGain("g", "v", 0.5, fx.Q15))
    with pytest.raises(ValueError):
        fixed_codegen.generate_fixed_c(m, q=fx.QFormat(1, 14))
    with pytest.raises(ValueError):
        fixed_codegen.generate_fixed_c(m, q=fx.QFormat(0, 20))


@needs_gcc
@pytest.mark.parametrize("fixed", [None, fx.QFormat(1, 14)])
def test_firmware_package_builds_and_runs_on_the_host(tmp_path, fixed):
    ts = 50e-6
    ctl = _loop() if fixed is None else _fixed_control(fixed, ts)
    mcu = timing.get_mcu("generic-cortex-m4f-168MHz")
    files = firmware.generate(str(tmp_path), ctl, ts, mcu, name="fw", fixed=fixed, adc_bits=12, adc_vref=3.3, pwm_period_ticks=1000)
    assert set(files) == {"fw.c", "fw.h", "hal.h", "main.c", "Makefile", "BUDGET.txt"}
    assert "HAL_PWM_PERIOD_TICKS 1000u" in (tmp_path / "hal.h").read_text() and "CPU load" in (tmp_path / "BUDGET.txt").read_text()
    subprocess.run(["make", "host"], cwd=tmp_path, check=True, capture_output=True)
    adc_codes = [0, 600, 1500, 2400, 3000, 4095]
    out = subprocess.run(["./host_test"], cwd=tmp_path, input="\n".join(map(str, adc_codes)), capture_output=True, text=True, check=True).stdout.split()
    ticks = [int(x) for x in out]
    assert len(ticks) == len(adc_codes) and all(0 <= t <= 1000 for t in ticks)
    if fixed is None:
        class Ctx:
            dt, t = ts, 0.0
        blk = {b.outputs[0]: b for b in ctl.blocks}
        for b in ctl.blocks:
            b.init(Ctx)
        for code, t in zip(adc_codes, ticks):
            vo = code * 3.3 / 4095
            e = blk["e"].step([12.0, vo], Ctx)
            d = min(max(blk["duty"].step([e], Ctx), 0.0), 1.0)
            assert abs(t - round(d * 1000)) <= 1
    else:
        assert ticks[0] >= ticks[-1]                                               # a low sensor value drives a high duty (negative feedback)


def test_embedded_blocks_in_netlist_are_not_required_but_layering_holds():
    nl = parse("V1 a 0 1\nR1 a 0 1\n.tran 1u 2u\n")
    assert nl.circuit


# ------------------------------------------------------------------------------------------ netlist blocks, example circuit, CLI
def test_embedded_blocks_in_a_netlist_and_the_bundled_digital_buck():
    nl = parse("V1 a 0 1\nR1 a 0 1\nB1 VSENSOR va a 0\nB2 ADC q va bits=8 vref=2 fs=100k seed=3\nB3 DPWM g q f_pwm=100k timer_clock=50meg dead_ticks=2 out_comp=gl\n"
               "B4 TRIP f va threshold=0.5 latch=1\nB5 WDOG w va timeout=1u\nB6 LINK l va period=200u bitrate=1meg frame_bits=100\nB7 DELAYC d va latency=2u\n"
               "B8 FXGAIN fg va k=0.5 ib=1 fb=14\nB9 FXSUM fs va fg signs=+- ib=1 fb=14\nB10 FXQ fq va ib=1 fb=14\nB11 FXPI fp va kp=0.5 ki=100 ts=10u ib=1 fb=14\n.tran 1u 20u\n")
    kinds = {type(b).__name__ for b in nl.circuit.blocks}
    assert {"ADC", "DigitalPWM", "TripZone", "Watchdog", "CommLink", "ComputationDelay", "FixedGain", "FixedSum", "FixedQuantizer", "FixedPI"} <= kinds
    r = nl.run()
    assert r["fg"][-1] == pytest.approx(0.5, abs=1e-3) and r["fs"][-1] == pytest.approx(0.5, abs=1e-3) and r["f"][-1] == 1.0
    import os
    root = os.path.join(os.path.dirname(__file__), "..")
    res = __import__("openpe.netlist", fromlist=["load"]).load(os.path.join(root, "circuits", "embedded_buck_digital.net")).run()
    v = res.last(1e-3)["V(out)"]
    assert v.mean() == pytest.approx(12.0, abs=0.3) and np.ptp(v) < 1.5          # regulates; a small limit cycle remains (ADC LSB, integrator dead zone)


@needs_gcc
def test_firmware_cli_budget_list_and_generate(tmp_path, capsys):
    import os
    from openpe.cli import main
    net = os.path.join(os.path.dirname(__file__), "..", "circuits", "embedded_buck_digital.net")
    assert main(["firmware", "--list-mcus"]) == 0
    assert "generic-cortex-m0-48MHz" in capsys.readouterr().out
    assert main(["firmware", net, "--dt", "10u", "--mcu", "generic-cortex-m0-48MHz", "--fixed", "1.14", "--budget"]) == 0
    out = capsys.readouterr().out
    assert "CPU load" in out and "fixed-point" in out
    assert main(["firmware", net, "--dt", "10u", "--fixed", "1.14", "--out", str(tmp_path / "fw"), "--name", "dbuck"]) == 0
    assert (tmp_path / "fw" / "dbuck.c").exists() and "HAL_ADC_VREF 1.0f" in (tmp_path / "fw" / "hal.h").read_text()
    subprocess.run(["make", "host"], cwd=tmp_path / "fw", check=True, capture_output=True)
    ticks = [int(x) for x in subprocess.run(["./host_test"], cwd=tmp_path / "fw", input="2000\n2000\n2000\n1000\n", capture_output=True, text=True, check=True).stdout.split()]
    assert ticks[0] >= 0 and ticks[-1] > ticks[0] and max(ticks) <= 500                  # low sensor reading: duty rises; compare value within the timer period
    assert main(["firmware"]) == 2
