"""Optoelectronics: LED / laser, photodiode / solar cell and optocoupler circuit models, and the optical design tools."""
import math
import os

import numpy as np
import pytest

from openpe import netlist, optics as ox
from openpe.optoelectronics import COLORS, H_C, LM_PER_W, LED, Photodiode, eye_v

ROOT = os.path.join(os.path.dirname(__file__), "..")


def run(text):
    r = netlist.parse(text).run()
    return r if hasattr(r, "data") else r[0]


def op(text):
    return netlist.parse(text).op()


# ---------------------------------------------------------------- photometry
def test_photopic_response_and_flux():
    assert eye_v(555.0) == pytest.approx(1.0, abs=0.03) and eye_v(380.0) < 0.01 and eye_v(850.0) < 1e-3
    assert eye_v(507.0) == pytest.approx(0.5, abs=0.12) and eye_v(610.0) == pytest.approx(0.5, abs=0.12)
    assert ox.luminous_flux(1.0, 555.0) == pytest.approx(683.0, rel=0.03)
    assert ox.luminous_flux(0.1, 450.0, lm_per_w=300.0) == pytest.approx(30.0)
    assert ox.watts_from_lumens(ox.luminous_flux(0.02, 630.0), 630.0) == pytest.approx(0.02)
    with pytest.raises(ValueError):
        ox.watts_from_lumens(10.0, 1000.0)
    assert ox.dbm(1e-3) == pytest.approx(0.0) and ox.from_dbm(-30.0) == pytest.approx(1e-6)


# ---------------------------------------------------------------- LED
@pytest.mark.parametrize("color", [c for c in COLORS if c != "laser"])
def test_led_forward_voltage_and_light(color):
    wl, vf, n, eqe, idr, lmw = COLORS[color]
    o = op(f"I1 0 b DC 20m\nO1 b 0 color={color}\n.op\n")
    assert o.probes["Vd(O1)"] == pytest.approx(vf, abs=0.002)                                    # Vf at the reference current
    p = eqe / (1 + 0.02 / idr) * 0.02 * H_C / wl
    assert o.probes["popt(O1)"] == pytest.approx(p, rel=1e-3)
    k = lmw if lmw else LM_PER_W * eye_v(wl)
    assert o.probes["lumen(O1)"] == pytest.approx(k * p, rel=1e-3)
    assert 0 < o.probes["eff(O1)"] < 0.7


def test_led_iv_follows_the_shockley_law_and_droops():
    vd = []
    eff = []
    for i in (1e-3, 1e-2, 1e-1):
        o = op(f"I1 0 b DC {i}\nO1 b 0 color=white if=20m rs=0.0001\n.op\n")
        vd.append(o.probes["Vd(O1)"])
        eff.append(o.probes["popt(O1)"] / i)
    nvt = 2.8 * 0.025693
    assert vd[1] - vd[0] == pytest.approx(nvt * math.log(10), rel=0.02) and vd[2] - vd[1] == pytest.approx(nvt * math.log(10), rel=0.02)
    assert eff[0] > eff[1] > eff[2]                                                              # efficiency droop with current
    big = op("I1 0 b DC 100m\nO1 b 0 color=white if=350m\n.op\n")                                   # a power LED droops later
    small = op("I1 0 b DC 100m\nO1 b 0 color=white if=20m\n.op\n")
    assert big.probes["popt(O1)"] > 1.3 * small.probes["popt(O1)"]


def test_led_junction_temperature_lowers_vf_and_light():
    cold = op("I1 0 b DC 0.3\nO1 b 0 color=white if=350m ta=25\n.op\n").probes
    hot = op("I1 0 b DC 0.3\nO1 b 0 color=white if=350m ta=85\n.op\n").probes
    assert hot["Vd(O1)"] - cold["Vd(O1)"] == pytest.approx(-0.002 * 60, abs=0.01)
    assert hot["popt(O1)"] == pytest.approx(cold["popt(O1)"] * (1 - 0.001 * 60), rel=0.01)


def test_led_self_heating_follows_the_thermal_time_constant():
    r = run("I1 0 b DC 0.35\nO1 b 0 color=white if=350m rth=20 cth=0.2m ta=25\n.tran 10u 30m\n")
    t = np.array(r.t if hasattr(r, "t") else r.data["t"]); tj = r.data["tj(O1)"]
    p_heat = r.data["I(O1)"][-1] * (r.data["Vd(O1)"][-1] + 0.35 * 0.5) - r.data["popt(O1)"][-1]
    assert tj[0] == 25.0 and tj[-1] == pytest.approx(25 + 20 * p_heat, rel=0.03)
    tau = 20 * 0.2e-3
    k = np.searchsorted(t, tau)
    assert (tj[k] - 25) / (tj[-1] - 25) == pytest.approx(1 - math.exp(-1), abs=0.04)
    assert r.data["Vd(O1)"][-1] < r.data["Vd(O1)"][2] - 0.01                                      # Vf falls as the junction warms
    assert r.data["lumen(O1)"][-1] < r.data["lumen(O1)"][2]


def test_laser_threshold_and_slope():
    out = {}
    for i in (0.01, 0.02, 0.03, 0.06):
        out[i] = op(f"I1 0 b DC {i}\nO1 b 0 color=laser ith=20m eta_s=0.6\n.op\n").probes["popt(O1)"]
    assert out[0.01] == 0.0 and out[0.02] == pytest.approx(0.0, abs=1e-9)
    assert out[0.03] == pytest.approx(0.006, rel=1e-3) and out[0.06] == pytest.approx(0.024, rel=1e-3)
    assert out[0.06] > 3.9 * out[0.03]


def test_led_errors():
    with pytest.raises(ValueError, match="unknown colour"):
        netlist.parse("V1 a 0 DC 5\nO1 a 0 color=purple\n.op\n")
    assert isinstance(LED("D", "a", "k", wl=700.0), LED)                                           # a custom wavelength sets its own Vf


# ---------------------------------------------------------------- photodiode and solar cell
def test_photodiode_responsivity_and_linearity():
    pd = Photodiode("Z", "a", "k", wl=850, qe=0.8)
    assert pd.resp == pytest.approx(0.8 * 850 / H_C)
    for pw in (1e-6, 1e-5, 1e-4, 1e-3):
        o = op(f"V1 b 0 DC 5\nR1 b a 1k\nZ1 0 a light={pw}\n.op\n")                                  # reverse biased (cathode at +)
        i = (5 - o.voltages["a"]) / 1e3
        assert i == pytest.approx(pd.resp * pw, rel=2e-3)
        assert o.probes["iph(Z1)"] == pytest.approx(pd.resp * pw)
    dark = op("V1 b 0 DC 5\nR1 b a 1k\nZ1 0 a light=0\n.op\n")
    assert abs(5 - dark.voltages["a"]) < 1e-6


def test_solar_cell_mode_open_circuit_and_short_circuit_current():
    for pw in (1e-4, 1e-3):
        voc = op(f"Z1 a 0 light={pw}\nR1 a 0 1G\n.op\n").voltages["a"]
        iph = 0.8 * 850 / H_C * pw
        assert voc == pytest.approx(1.1 * 0.025693 * math.log(iph / 2e-12), abs=0.02)             # Voc = n Vt ln(Iph / Is)
        isc = -op(f"Z1 a 0 light={pw}\nR1 a 0 1m\n.op\n").probes["I(Z1)"]
        assert isc == pytest.approx(iph, rel=0.01)
    assert op("Z1 a 0 light=1m\nR1 a 0 1G\n.op\n").voltages["a"] > op("Z1 a 0 light=1u\nR1 a 0 1G\n.op\n").voltages["a"] + 0.15


def test_photodiode_light_from_a_signal_and_change():
    r = run("V1 b 0 DC 5\nR1 b a 1k\nZ1 0 a light=lt\nB1 STEP lt t_step=1m before=0 after=1m\n.change 2m Z1 light=0.5m\n.tran 10u 3m\n")
    iph = r.data["iph(Z1)"]
    assert iph[0] == 0.0 and iph[150] == pytest.approx(0.8 * 850 / H_C * 1e-3) and iph[-1] == pytest.approx(iph[150] / 2)


def test_transimpedance_amplifier_output():
    r = run("Z1 0 n light=lt wl=850\nX1 OPAMP 0 n out gbw=20meg\nRf out n 100k\nCf out n 1p\nB1 STEP lt t_step=50u before=0 after=10u\n.tran 0.2u 300u\n")
    vo = r.data["V(out)"]
    assert vo[0] == pytest.approx(0.0, abs=1e-6) and vo[-1] == pytest.approx(0.8 * 850 / H_C * 10e-6 * 100e3, rel=0.01)


def test_optical_link_between_two_parts_of_one_circuit():
    r = run("V1 a 0 DC 5\nR1 a k 220\nO1 k 0 color=ir940\nB2 PROBE popt popt(O1) gain=0.02\nZ1 0 n light=popt wl=940\nRL n 0 10k\n.tran 5u 50u\n")
    ratio = r.data["iph(Z1)"][-1] / r.data["popt(O1)"][-1]
    assert ratio == pytest.approx(0.02 * 0.8 * 940 / H_C, rel=0.01)


# ---------------------------------------------------------------- optocoupler
def opto_op(i_f, rl="1k", extra=""):
    o = op(f"V1 a 0 DC 5\nR1 a k {(5 - 1.2) / i_f:.4f}\nA1 k 0 c e ctr=1.0 if=5m {extra}\nV2 vcc 0 DC 10\nR2 vcc c {rl}\nR3 e 0 1m\n.op\n")
    return o


def test_optocoupler_current_transfer_ratio_and_saturation():
    o = opto_op(5e-3, "100")                                                                        # light load: far from saturation
    assert o.probes["ctr(A1)"] == pytest.approx(1.0, abs=0.01)
    assert o.probes["Ic(A1)"] == pytest.approx(o.probes["I(A1)"] * (1 + o.probes["Vce(A1)"] / 100.0), rel=0.01)                  # CTR 1 and the Early slope (Va = 100 V)
    ctr = {i: opto_op(i, "100").probes["ctr(A1)"] for i in (0.2e-3, 1e-3, 5e-3, 8e-3, 30e-3)}
    assert ctr[0.2e-3] < ctr[1e-3] < ctr[5e-3] and ctr[30e-3] < ctr[8e-3]                           # rises to a peak near 8 mA, then falls
    sat = opto_op(20e-3, "1k")                                                                       # 20 mA of CTR 1 into 1k from 10 V: saturated
    assert sat.probes["Vce(A1)"] < 0.3 and sat.probes["Ic(A1)"] == pytest.approx((10 - sat.probes["Vce(A1)"]) / 1e3, rel=1e-3)
    off = opto_op(1e-6, "1k")
    assert off.probes["Vce(A1)"] > 9.9 and off.probes["Ic(A1)"] < 1e-6
    assert opto_op(5e-3, "1k", "ctr=2").probes["Ic(A1)"] >= opto_op(5e-3, "1k").probes["Ic(A1)"] * 0.99


def test_optocoupler_converges_over_the_whole_range():
    for i in (0.05e-3, 0.5e-3, 2e-3, 10e-3, 50e-3, 100e-3):
        for rl in ("100", "1k", "10k"):
            o = opto_op(i, rl)
            kcl = (10 - o.voltages["c"]) / float(rl.replace("k", "e3")) - o.probes["Ic(A1)"]
            assert abs(kcl) < 1e-7, (i, rl, kcl)


def test_optocoupler_bandwidth_sets_the_rise_time():
    r = run("V1 a 0 DC 0 SQUARE 0 5 1k 0.5\nR1 a k 760\nA1 k 0 c e ctr=1 if=5m bw=20k\nV2 vcc 0 DC 10\nR2 vcc c 100\nR3 e 0 1m\n.tran 0.2u 0.5m\n")
    ic = np.array(r.data["Ic(A1)"])
    dt = 0.2e-6
    rise = (np.argmax(ic > 0.9 * ic.max()) - np.argmax(ic > 0.1 * ic.max())) * dt
    assert rise == pytest.approx(2.2 / (2 * math.pi * 20e3), rel=0.12)


def test_optocoupler_has_no_conduction_between_the_sides():
    # a floating output side carries no current whatever the LED does
    o = op("V1 a 0 DC 5\nR1 a k 760\nA1 k 0 c e ctr=1\nV2 c e DC 3\nR9 e 0 1G\n.op\n")
    assert o.probes["Ic(A1)"] > 1e-3 and o.probes["I(A1)"] == pytest.approx(5e-3, rel=0.02)
    assert abs(o.probes["I(V2)"]) == pytest.approx(o.probes["Ic(A1)"], rel=0.02)


# ---------------------------------------------------------------- bundled circuits
def test_led_driver_holds_the_current():
    r = run(open(os.path.join(ROOT, "circuits", "led_driver_buck.net")).read())
    il = r.data["il"]
    assert np.mean(il[-5000:]) == pytest.approx(0.35, rel=0.03)
    assert r.data["tj(O1)"][-1] > r.data["tj(O1)"][0] + 5 and r.data["lumen(O1)"][-1] > 90


def test_pwm_dimming_light_follows_duty_and_flickers():
    r = run(open(os.path.join(ROOT, "circuits", "led_pwm_dimming.net")).read())
    t, lm = np.array(r.t if hasattr(r, "t") else r.data["t"]), r.data["lumen(O1)"]
    assert np.mean(lm[t > 25e-3]) / lm.max() == pytest.approx(0.3, rel=0.05)
    m = ox.flicker_metrics(t, lm, (25e-3, 50e-3))
    assert m["percent"] > 95 and m["frequency"] == pytest.approx(200, rel=0.1) and m["ieee1789"] == "above the recommended limit"


def test_optical_link_circuit_recovers_the_bits():
    r = run(open(os.path.join(ROOT, "circuits", "optical_link_tia.net")).read())
    assert np.mean(np.array(r.data["gate"]) == np.array(r.data["bits"])) > 0.98
    assert 1.0 < max(r.data["V(tia)"]) < 3.0


# ---------------------------------------------------------------- design tools
def test_led_resistor_and_array():
    d = ox.led_resistor(12.0, 3.0, 20e-3, 3)
    assert d["r"] == pytest.approx(150.0) and d["r_std"] == 150.0 and d["p_resistor"] == pytest.approx(0.06) and d["efficiency"] == 0.75
    with pytest.raises(ValueError):
        ox.led_resistor(5.0, 3.0, 20e-3, 2)
    a = ox.design_led_array(24.0, 3.05, 0.35, total_current=2.1)
    assert a["series"] == 7 and a["strings"] == 6 and a["leds"] == 42 and a["ballast"]["i_actual"] == pytest.approx(0.35, rel=0.05)
    assert ox.design_led_array(12.0, 3.0, 0.02, n_leds=9)["strings"] == 3


def test_buck_led_driver_sizing():
    d = ox.buck_led_driver(24.0, 9.0, 0.35, fsw=200e3, ripple=0.3, eff=1.0)
    assert d["duty"] == pytest.approx(9 / 24) and d["L"] == pytest.approx((24 - 9) * (9 / 24) / (200e3 * 0.105)) and d["r_sense"] == pytest.approx(0.2 / 0.35)
    with pytest.raises(ValueError):
        ox.buck_led_driver(5.0, 9.0, 0.35)


def test_flicker_metrics():
    t = np.linspace(0, 0.1, 4001)
    assert ox.flicker_metrics(t, np.ones_like(t))["percent"] == 0.0
    sq = np.where((t * 1000) % 1.0 < 0.5, 1.0, 0.0)                                                  # 1 kHz, 50 % duty, full modulation
    m = ox.flicker_metrics(t, sq)
    assert m["percent"] == pytest.approx(100.0) and m["frequency"] == pytest.approx(1000, rel=0.02) and m["index"] == pytest.approx(0.5, abs=0.02)
    sine = 1.0 + 0.1 * np.sin(2 * np.pi * 120 * t)                                                    # 10 % at 120 Hz
    m = ox.flicker_metrics(t, sine)
    assert m["percent"] == pytest.approx(10.0, rel=0.02) and m["frequency"] == pytest.approx(120, rel=0.05) and m["ieee1789"] == "above the recommended limit"
    assert ox.flicker_metrics(t, 1.0 + 0.05 * np.sin(2 * np.pi * 120 * t))["ieee1789"] == "low risk"
    assert ox.ieee1789_risk(5.0, 120.0) == "low risk" and ox.ieee1789_risk(20.0, 120.0) == "above the recommended limit"
    assert ox.ieee1789_risk(30.0, 2000.0).startswith("no observable") and ox.ieee1789_risk(0.005, 50) == "no observable effect"
    with pytest.raises(ValueError):
        ox.flicker_metrics(t[:3], sq[:3])


def test_lambertian_illuminance_geometry():
    assert ox.lambertian_order(60.0) == pytest.approx(1.0) and ox.lambertian_order(45.0) == pytest.approx(2.0, rel=1e-6)
    assert ox.luminous_intensity(1000.0, 60.0) == pytest.approx(1000.0 * 2 / (2 * math.pi))
    one = ox.illuminance_map([{"x": 0, "y": 0, "height": 2.0, "flux": 800.0, "half_angle": 60.0}], (-1, 1), (-1, 1), 41)
    assert one["max"] == pytest.approx(ox.luminous_intensity(800.0, 60.0) / 4.0, rel=1e-6)           # E = I0 / h^2 on axis
    # the flux landing on a large plane approaches the lamp's flux
    big = ox.illuminance_map([{"x": 0, "y": 0, "height": 1.0, "flux": 1000.0, "half_angle": 60.0}], (-20, 20), (-20, 20), 401)
    area = (big["x"][1] - big["x"][0]) * (big["y"][1] - big["y"][0])
    assert big["E"].sum() * area == pytest.approx(1000.0, rel=0.03)
    low = ox.illuminance_map(ox.led_grid(4, 4, 1.5, 2.5, 800.0, 60.0), (-1.5, 1.5), (-1.5, 1.5), 21)
    high = ox.illuminance_map(ox.led_grid(4, 4, 1.5, 5.0, 800.0, 60.0), (-1.5, 1.5), (-1.5, 1.5), 21)
    assert high["uniformity"] > low["uniformity"] and high["avg"] < low["avg"]                        # mounted higher: dimmer and more even
    with pytest.raises(ValueError):
        ox.illuminance_map([{"x": 0, "y": 0, "height": 0.0, "flux": 1.0}])


def test_link_budget_and_free_space():
    b = ox.LinkBudget(tx_dbm=0.0, rx_sensitivity_dbm=-28.0, fibre_db_per_km=0.4, length_km=20.0, coupling_db=3.0, connectors=2, connector_db=0.5,
                      splices=4, splice_db=0.1, margin_db=3.0)
    assert b.total_loss_db == pytest.approx(3.0 + 8.0 + 1.0 + 0.4) and b.rx_dbm == pytest.approx(-12.4)
    assert b.power_margin_db == pytest.approx(15.6) and b.spare_db == pytest.approx(12.6) and "link closes" in b.to_text()
    assert b.max_length_km == pytest.approx((28.0 - 3.0 - 3.0 - 1.0 - 0.4) / 0.4)
    b.length_km = b.max_length_km
    assert b.spare_db == pytest.approx(0.0, abs=1e-9)
    assert "NOT" in ox.LinkBudget(length_km=200.0).to_text()
    # free space: P_rx = P_tx (m+1)/(2 pi d^2) A on axis
    assert ox.free_space_power(1.0, 60.0, 2.0, 1e-4) == pytest.approx(2 / (2 * math.pi * 4.0) * 1e-4)
    assert ox.free_space_power(1.0, 60.0, 2.0, 1e-4, tx_angle_deg=60.0) == pytest.approx(0.5 * ox.free_space_power(1.0, 60.0, 2.0, 1e-4))
    tr, bw = ox.rise_time_budget(3e-9, 4e-9)
    assert tr == pytest.approx(5e-9) and bw == pytest.approx(0.35 / 5e-9)


def test_receiver_noise_ber_and_sensitivity():
    assert ox.q_from_ber(1e-9) == pytest.approx(5.998, abs=0.01) and ox.ber_from_q(6.0) == pytest.approx(9.87e-10, rel=0.02)
    r = ox.Receiver(resp=0.8, rf=10e3, bw=70e6)
    assert r.thermal_a() == pytest.approx(math.sqrt(4 * 1.380649e-23 * 300 * 70e6 / 10e3))
    assert r.shot_a(1e-3) > r.shot_a(1e-6) and r.noise_a(0.0) >= r.thermal_a()
    p9, p12 = r.sensitivity(1e-9), r.sensitivity(1e-12)
    assert p12 > p9 and ox.dbm(p9) < -30
    assert r.q_factor(p9) == pytest.approx(ox.q_from_ber(1e-9), rel=1e-3)
    assert ox.Receiver(resp=0.8, rf=10e3, bw=700e6).sensitivity() > ox.Receiver(resp=0.8, rf=10e3, bw=70e6).sensitivity()      # faster: noisier
    assert ox.Receiver(resp=0.8, rf=1e3, bw=70e6).sensitivity() > p9                                                       # smaller load: noisier
    apd = ox.Receiver(resp=0.8, rf=10e3, bw=70e6, m=20.0)
    assert apd.sensitivity() < p9                                                                                           # avalanche gain beats thermal noise
    assert r.snr(1e-6) < r.snr(1e-4)


def test_tia_and_opto_design():
    t = ox.tia_design(cin=20e-12, rf=100e3, gbw=100e6)
    assert t["cf_opt"] == pytest.approx(math.sqrt(20e-12 / (2 * math.pi * 100e3 * 100e6)))
    assert t["bandwidth"] == pytest.approx(math.sqrt(100e6 / (2 * math.pi * 100e3 * 20e-12)), rel=1e-6) and not t["peaking"]
    assert ox.tia_design(20e-12, 100e3, 100e6, cf=0.1e-12)["peaking"]
    o = ox.opto_design(vcc=5.0, ic=2e-3, ctr=0.5)
    assert o["i_led"] == pytest.approx(8e-3) and o["r_load"] == pytest.approx(2350.0) and o["r_led_std"] in (470.0, 430.0)


def test_cli_optics(capsys, tmp_path):
    from openpe.__main__ import main
    assert main(["optics", "led", "--color", "red"]) == 0 and "lm/W" in capsys.readouterr().out
    assert main(["optics", "led", "--color", "white", "--current", "350m", "--plot", str(tmp_path / "l.png")]) == 0
    assert (tmp_path / "l.png").exists() and capsys.readouterr().out.count("lm/W") == 1
    assert main(["optics", "string", "--vs", "24", "--color", "white", "--current", "350m", "--leds", "20"]) == 0 and "strings" in capsys.readouterr().out
    assert main(["optics", "driver", "--vs", "24", "--color", "white", "--current", "350m"]) == 0 and "inductor" in capsys.readouterr().out
    assert main(["optics", "lighting", "--grid", "3x3", "--plot", str(tmp_path / "m.png")]) == 0 and (tmp_path / "m.png").exists()
    assert "lux" in capsys.readouterr().out
    assert main(["optics", "link", "--km", "30"]) == 0 and "link closes" in capsys.readouterr().out
    assert main(["optics", "receiver"]) == 0 and "sensitivity" in capsys.readouterr().out
    assert main(["optics", "flicker", os.path.join(ROOT, "circuits", "led_pwm_dimming.net"), "--signal", "lumen(O1)"]) == 0
    assert "percent flicker" in capsys.readouterr().out
    assert main(["optics", "flicker"]) == 2
    assert main(["optics", "led", "--color", "mauve"]) == 2
