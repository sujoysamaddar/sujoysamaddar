"""Embedded additions: real-time scheduling, digital filters, CRC, MCU power."""
import math
import shutil
import subprocess

import numpy as np
import pytest

from openpe.embedded import crc, dsp, mcupower, scheduler as sc
from openpe.embedded.fixedpoint import QFormat

needs_gcc = pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")


def test_response_time_analysis_matches_hand_calculation_and_simulation():
    tasks = [sc.Task("a", 100e-6, 20e-6, 3), sc.Task("b", 250e-6, 50e-6, 2), sc.Task("c", 1e-3, 150e-6, 1)]
    a = sc.analyze(tasks)
    assert a.response["a"] == pytest.approx(20e-6)
    assert a.response["b"] == pytest.approx(70e-6)                                  # 50 + 1 x 20
    # c: fixed point of R = 150 + ceil(R/100) 20 + ceil(R/250) 50 -> 150+60+100=310? iterate
    r = 150e-6
    for _ in range(50):
        r = 150e-6 + math.ceil(r / 100e-6 - 1e-12) * 20e-6 + math.ceil(r / 250e-6 - 1e-12) * 50e-6
    assert a.response["c"] == pytest.approx(r) and a.schedulable and a.utilization == pytest.approx(0.2 + 0.2 + 0.15)
    s = sc.simulate(tasks, 0.02)
    for t in tasks:
        assert s.response[t.name].max() <= a.response[t.name] + 1e-9              # the analysis is a true upper bound
        assert s.misses[t.name] == 0
    assert s.preemptions > 0 and "preemptions" in s.to_text() and "worst-case" in a.to_text()


def test_overload_is_detected_and_blocking_and_jitter_count():
    bad = [sc.Task("a", 100e-6, 60e-6, 2), sc.Task("b", 150e-6, 60e-6, 1)]
    an = sc.analyze(bad)
    assert not an.schedulable and an.slack["b"] < 0 and "MISSES" in an.to_text()
    assert sc.simulate(bad, 0.01).misses["b"] > 0
    base = [sc.Task("a", 1e-3, 100e-6, 2), sc.Task("b", 5e-3, 500e-6, 1)]
    blocked = [sc.Task("a", 1e-3, 100e-6, 2, blocking=50e-6), sc.Task("b", 5e-3, 500e-6, 1)]
    assert sc.analyze(blocked).response["a"] == pytest.approx(sc.analyze(base).response["a"] + 50e-6)
    over = [sc.Task("a", 1e-3, 1.2e-3, 1)]
    assert sc.analyze(over).response["a"] == pytest.approx(1.2e-3) and not sc.analyze(over).schedulable
    with pytest.raises(ValueError):
        sc.Task("x", 0.0, 1e-6)
    with pytest.raises(ValueError):
        sc.Task("x", 1e-3, 1e-6, bcet=2e-6)


def test_rate_monotonic_priorities_and_delay_bridge():
    ts = sc.rate_monotonic([sc.Task("slow", 10e-3, 1e-3), sc.Task("fast", 100e-6, 10e-6), sc.Task("mid", 1e-3, 100e-6)])
    pr = {t.name: t.priority for t in ts}
    assert pr["fast"] > pr["mid"] > pr["slow"]
    s = sc.simulate(ts, 0.05)
    lat, jit = sc.computation_delay(s, "slow")
    assert lat > ts[0].bcet and jit >= 0
    from openpe.embedded.timing import ComputationDelay, MCUS
    ComputationDelay("d", "u", latency=lat, jitter=jit)
    assert sc.wcet_from_cycles(1800, MCUS["generic-cortex-m4f-168MHz"]) == pytest.approx(1800 / 168e6)


def test_rtos_cli(capsys):
    from openpe.cli import main
    assert main(["rtos", "current:50u:18u", "speed:1m:60u", "--duration", "10m"]) == 0
    assert "schedulable" in capsys.readouterr().out
    assert main(["rtos", "a:100u:60u:2", "b:150u:60u:1"]) == 1
    assert main(["rtos", "bad"]) == 2


# ------------------------------------------------------------------------------------------ DSP
def test_butterworth_response_and_quantisation():
    sos = dsp.butterworth_lowpass(4, 2e3, 50e3)
    mag = abs(dsp.freq_response(sos, [0, 2e3, 10e3], 50e3))
    assert mag[0] == pytest.approx(1.0, abs=1e-9) and mag[1] == pytest.approx(1 / math.sqrt(2), abs=1e-6) and mag[2] < 0.01
    assert dsp.stable(sos) and len(dsp.butterworth_lowpass(5, 2e3, 50e3)) == 3
    assert dsp.pole_shift(sos, QFormat(1, 14)) < dsp.pole_shift(sos, QFormat(1, 8))
    narrow = dsp.butterworth_lowpass(2, 50.0, 50e3)                                 # a pole very close to z = 1
    assert dsp.stable(narrow) and not dsp.stable(dsp.quantize_sections(narrow, QFormat(1, 8)))
    n = dsp.notch(50.0, 10.0, 1000.0)
    assert abs(dsp.freq_response(n, [50.0], 1000.0))[0] < 1e-6 and abs(dsp.freq_response(n, [200.0], 1000.0))[0] > 0.98
    with pytest.raises(ValueError):
        dsp.butterworth_lowpass(4, 30e3, 50e3)


def test_fixed_point_filter_tracks_float_and_fir():
    sos = dsp.butterworth_lowpass(4, 2e3, 50e3)
    q = QFormat(1, 14)
    x = 0.5 * np.sin(2 * np.pi * 500 * np.arange(500) / 50e3) + 0.2 * np.sin(2 * np.pi * 15e3 * np.arange(500) / 50e3)
    err = np.abs(dsp.filter_float(sos, x) - np.array(dsp.filter_fixed(sos, x, q)) / q.scale).max()
    assert err < 2e-3
    sat = dsp.filter_fixed(sos, [10.0] * 50, q)                                      # input saturates, the output stays within the word
    assert max(sat) <= q.max_code
    h = dsp.fir_lowpass(31, 2e3, 50e3)
    assert h.sum() == pytest.approx(1.0) and np.allclose(h, h[::-1]) and dsp.moving_average(4).sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        dsp.fir_lowpass(30, 2e3, 50e3)


@needs_gcc
def test_filter_c_code_is_bit_exact(tmp_path):
    sos = dsp.butterworth_lowpass(4, 2e3, 50e3)
    q = QFormat(1, 14)
    rng = np.random.default_rng(3)
    x = [int(v) for v in rng.integers(q.min_code, q.max_code, 300)]
    ref = dsp.filter_fixed(sos, x, q)
    (tmp_path / "f.c").write_text(dsp.generate_c(sos, "lp4", q) + """
#include <stdio.h>
int main(void) { long v; while (scanf("%ld", &v) == 1) printf("%ld\\n", (long)lp4_step((int32_t)v)); return 0; }
""")
    subprocess.run(["cc", "-O2", "-o", str(tmp_path / "f"), str(tmp_path / "f.c")], check=True)
    out = subprocess.run([str(tmp_path / "f")], input="\n".join(map(str, x)), capture_output=True, text=True, check=True).stdout.split()
    assert [int(v) for v in out] == ref


# ------------------------------------------------------------------------------------------ CRC
def test_crc_catalogue_check_values_and_properties():
    for name, spec in crc.ALGORITHMS.items():
        assert crc.crc(name, b"123456789") == spec.check, name
    assert crc.crc16_ccitt(b"123456789") == 0x29B1 and crc.crc32(b"123456789") == 0xCBF43926 and crc.crc8(b"123456789") == 0xF4
    assert crc.crc16_modbus(b"123456789") == 0x4B37 and crc.fletcher16(b"abcde") == 0xC8F0
    data = bytearray(b"hello embedded world")
    ok = crc.crc32(bytes(data))
    for bit in range(len(data) * 8):                                                  # every single-bit error is detected
        d = bytearray(data)
        d[bit // 8] ^= 1 << (bit % 8)
        assert crc.crc32(bytes(d)) != ok
    assert crc.detects_all_bursts(0x1021, 16, 16) and not crc.detects_all_bursts(0x1021, 16, 17)
    assert not crc.detects_all_bursts(0x1020, 16, 8)                                  # no constant term: not a valid generator
    assert crc.hamming_distance_ok(16, 0x1021, 64) and crc.undetected_burst_probability(16) == pytest.approx(2 ** -16)


@needs_gcc
def test_crc_c_source_matches_python(tmp_path):
    (tmp_path / "c.c").write_text(crc.c_source("crc16", 16, 0x1021, 0xFFFF) + """
#include <stdio.h>
int main(void) { printf("%u\\n", (unsigned)crc16((const uint8_t *)"123456789", 9)); return 0; }
""")
    subprocess.run(["cc", "-o", str(tmp_path / "c"), str(tmp_path / "c.c")], check=True)
    assert int(subprocess.run([str(tmp_path / "c")], capture_output=True, text=True).stdout) == 0x29B1


# ------------------------------------------------------------------------------------------ power
def test_mcu_power_and_race_to_idle():
    p = mcupower.McuPower()
    low = p.average_current_ua(48, 0.01)
    high = p.average_current_ua(48, 0.2)
    assert low < high and p.average_current_ua(48, 0.0, wakeups_per_s=100) > p.average_current_ua(48, 0.0)
    assert p.average_current_ua(48, 0.0, deep_sleep=True) < p.average_current_ua(48, 0.0)
    assert p.battery_life_days(1000, clock_mhz=48, active_fraction=0.01) > p.battery_life_days(1000, clock_mhz=48, active_fraction=0.2)
    best = p.best_clock(20000, 0.01, [1, 2, 8, 16, 48, 96])
    assert best[0] >= 16                                                             # race to idle: the static current dominates at a slow clock
    assert p.best_clock(20_000_000, 0.001, [1, 8]) is None
    assert p.energy_per_period_uj(1, 20000, 0.01) is None or p.energy_per_period_uj(1, 20000, 0.01) > best[1]
    with pytest.raises(ValueError):
        p.average_current_ua(48, 1.5)
