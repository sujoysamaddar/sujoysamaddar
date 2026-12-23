# Getting started

## A first simulation

```python
import numpy as np
import openpe as pe

c = pe.Circuit("Buck 48 V -> 12 V")
c.V("Vin", "in", "0", 48)
c.S("Q1", "in", "sw", gate="g")
c.D("D1", "0", "sw")
c.L("L1", "sw", "out", 100e-6)
c.C("C1", "out", "0", 220e-6)
c.R("RL", "out", "0", 6)
c.add(pe.Constant("d", 0.25), pe.PWM("g", "d", freq=50e3))
res = c.simulate(dt=2e-6, t_end=10e-3, adaptive=True)
print(res.last(1e-3).mean("V(out)"))
```

Analog circuits use the same package:

```python
amp = pe.Circuit("CE amplifier")
amp.V("Vcc", "vcc", "0", 12)
amp.V("Vin", "in", "0", pe.Sine(10e-3, 1e3), ac=1, dc=0)
amp.C("Cin", "in", "b", 10e-6)
amp.R("RB1", "vcc", "b", 47e3); amp.R("RB2", "b", "0", 10e3)
amp.R("RC", "vcc", "c", 2.2e3); amp.R("RE", "e", "0", 1e3); amp.C("CE", "e", "0", 100e-6)
amp.Q("Q1", "c", "b", "e", "npn", is_=1e-14, bf=150, vaf=100, cjc=5e-12)

print(amp.op())                                   # .op  bias point table
ac = amp.ac(np.logspace(0, 8, 400))               # .ac  small-signal response
print(ac.peak("V(c)"), ac.corners("V(c)"))        # midband gain, -3 dB corners
res = amp.simulate(2e-6, 5e-3, initial="op")      # .tran from the bias point
print(res.thd("V(c)", 1e3, cycles=2))             # harmonic distortion
```

Where to go next: [circuit simulation](simulation.md) for the netlist format and analyses, [power electronics](power-electronics.md)
for converter design, the [editor](editor-and-studio.md) for the graphical front end.

## Running in PyCharm

1. **Open the project.** Clone it (File → New → Project from Version Control) and check out `main`.
2. **Pick an interpreter.** Settings → Project → Python Interpreter → Add Interpreter → new Virtualenv, Python 3.10 or newer.
3. **Install the requirements.** Open `requirements.txt` and click **Install requirements** in the banner, or run `pip install -r requirements.txt` in PyCharm's terminal. Installing the package itself isn't needed.
4. **Run.** Three ready-made run configurations appear in the Run menu, or right-click the matching file → **Run**:

   | Run configuration | File | What it does |
   |---|---|---|
   | **OpenPE Studio (GUI)** | `gui.py` | Opens the desktop application window |
   | **Schematic editor (browser)** | `main.py editor` | Starts the drag-and-drop schematic editor in your browser |
   | **Run all examples** | `run_examples.py` | Runs every script in `examples/` and saves plots to `examples/output/` |
   | **Run tests** | `run_tests.py` | Runs the pytest suite |

   You can also right-click any single file in `examples/`, or run `openpe/__main__.py` or `openpe/apps/server.py` directly.

## Installation

**As a program** (Python 3.10 or newer; numpy and matplotlib are installed with it):

```bash
pip install git+https://github.com/sujoysamaddar/sujoysamaddar          # or: pip install openpe-0.3.0-py3-none-any.whl
openpe --version
openpe editor                  # the drag-and-drop schematic editor in your browser
openpe-studio                  # the desktop GUI (needs Tkinter, which ships with the python.org and most Linux Python packages)
openpe examples my-examples    # copy the example circuits, power systems, charging stations and scripts to a folder
openpe run my-examples/circuits/buck_current_mode.net --summary
```

**Windows installer** (no Python needed): download `OpenPE-<version>-setup.exe` from the *Releases* page, run it (no administrator rights needed), and use the *OpenPE Schematic Editor* shortcut in the Start menu; the optional PATH task gives you the `openpe` command in any terminal. It is built by `packaging/openpe.iss` (Inno Setup) on a Windows runner in `.github/workflows/release.yml`.

**As a standalone application** (no Python needed): download the zip for your system from the *Releases* page (built by `.github/workflows/release.yml` on every `v*` tag) and unzip it;
`openpe` starts the editor when double-clicked and accepts the same commands as above. To build it yourself on any system: `pip install ".[exe]"` then `python packaging/build_exe.py`
(output in `dist/openpe/`). To build the wheel and source package: `pip install build && python -m build`.

**For development:**

```bash
pip install -e ".[dev]"     # numpy + matplotlib + pytest
pytest -q                   # 415 tests, ~300 s (the GUI and browser tests need Tkinter / Node.js + Playwright, otherwise they are skipped)
```

## Examples

Every script in `examples/` is self-contained and writes plots to
`examples/output/`.

| Script | What it demonstrates | Key results |
|---|---|---|
| `01_buck_closed_loop.py` | Buck with cascaded voltage/current PI loops, soft start, load step, synchronous current sampling | 12.00 V regulated through a 2→4 A load step |
| `02_inverter_spwm_thd.py` | Full-bridge inverter, unipolar SPWM, 1 µs dead time, LC filter, FFT/THD | Output THD 1.6 % (bridge voltage 57 %) |
| `03_thyristor_rectifier_sweep.py` | 6-pulse SCR rectifier with source inductance, firing-angle sweep | Vdc matches `1.35·VLL·cosα − 3ωLsId/π` within 0.1 % |
| `04_dc_motor_drive.py` | 4-quadrant H-bridge DC drive, speed + current loops, load step, speed reversal with regeneration | Speed tracks the reference, current limit holds at 20 A |
| `05_ac_sweep_buck.py` | Control-to-output Bode plot of a *switching* buck by injection | Within ~0.2 dB / 1° of the averaged model |
| `06_flyback_rcd_clamp.py` | Flyback with leakage inductance, RCD clamp, Coss | Drain peak 94 V with clamp, 202 V without |
| `07_digital_control_cblock.py` | Boost converter controlled by microcontroller-style code in a `PythonBlock` (ADC ZOH, 1-sample delay) | 24 V regulated through a load step |
| `08_boost_pfc.py` | Single-phase boost PFC, average-current mode, multiplier reference, duty feed-forward | PF 0.991, line THD 1.1 %, power balance 400 W in / 400 W out |
| `09_bjt_amplifier.py` | Common-emitter amplifier: `.op` bias table, `.ac` gain and bandwidth, transient from the bias point, THD vs input level | 36.1 dB midband gain (hand estimate 36.2 dB), 69 Hz – 459 kHz |
| `10_opamp_active_filters.py` | Sallen-Key Butterworth LPF and MFB band-pass vs analytic transfer functions, effect of op-amp GBW, rail clipping | fc within 0.01 %, band-pass Q = 5.00 |
| `11_semiconductor_curves.py` | Curve tracer: diode/Zener I-V, BJT and NMOS output characteristics, CMOS inverter VTC | Inverter threshold 2.496 V (ideal 2.5 V) |
| `12_monte_carlo_tolerance.py` | Monte Carlo of filter cut-off with 1 %/5 % parts, yield against a ±3 % spec | Yield 91.7 % (5 % caps) vs 100 % (1 % caps) |
| `13_linear_power_supply.py` | Transformer + bridge of real diodes + reservoir capacitor + Zener/BJT series regulator | 9.08 V at 0.5 A, 34 dB ripple rejection, 21 mV/V line regulation |
| `15_losses_thermal.py` | Buck converter with MOSFET/diode loss energies: per-device loss report, efficiency vs switching frequency, junction temperature (Foster network) | Efficiency 93.6 % at 25 kHz → 83.5 % at 300 kHz |
| `16_interleaved_buck_subckt.py` | Two-phase interleaved buck from one `.subckt` used twice; loss report across both instances | Output ripple 133 mV → 4.4 mV; summed inductor ripple 0.01 A |
| `17_svpwm_and_saturation.py` | SVPWM three-phase inverter beyond the sine-PWM limit; buck with a saturating inductor under an overload step | 220.0 V fundamental at 0.55 Vdc, THD 0.14 %; ripple 2.3 → 8.5 A when the inductor saturates |
| `19_measurement_instruments.py` | Bench of `.meter` instruments on a buck converter: voltmeter, ammeter, wattmeter, power analyser with THD, scope, spectrum, energy, indicator, gauge, CSV logger | 12.00 V mean, 24 W in the load, 25 % indicator duty, 18 % THD of the ripple |
| `26_converter_design.py` | Ten converter topologies sized from a specification; the averaged boost model checked against the switching simulation; PI, type 2, type 3 and resonance-cancelling compensators with margins; a closed-loop buck through a load step; inductor and flyback transformer design; LLC gain and DAB power curves; a PR controller | boost model within 1 dB of the switching simulation; type 3c crossover 1.25 kHz at 73 degrees where a PI manages 200 Hz; buck load step 5 A to 7.5 A dips 0.7 V and recovers to 12.000 V |
| `25_optoelectronics.py` | LED colours, droop and self-heating, laser L-I, photodiode as detector and solar cell, optocoupler CTR and bandwidth, an IR data link with TIA, LED driver and PWM flicker, downlight illuminance, fibre link budget | white power LED 366 mA: 132 lm, junction +10 K; optocoupler CTR peaks at 1.12; IR link decodes 99.3 % of samples |
| `24_solar_plant_study.py` | Complete plant study: weather file, string and array design with bill of materials, hourly yield with loss tree and P50/P90, tilt / tracking / bifacial / shading alternatives, economics with and without a battery, grid hosting capacity | 530 kWp plant: 999 kWh/kWp, PR 0.84, P90 486 MWh; tracker +15 %, bifacial +10 %; IRR 21 %, payback 4.9 years |
| `23_solar_power.py` | Solar power: single-diode module and I-V curves, partial shading, a day and a year of yield, tilt and tracking, a boost converter with MPPT through an irradiance drop | 250.1 W module; partly shaded string has two power peaks (global 911 W); 10 kWp at 48 N: 1,060 kWh/kWp; P&O MPPT within 1.5 % of the maximum |
| `22_ev_station_design.py` | Design and plan a charging station from a brief: Erlang-B start, simulation-driven sizing, cost, alternatives and a ten-year expansion plan | retail park: 4 DC150 + 7 AC11 for 457 thousand; staging beats the upfront build (NPV 0.78 million against 0.43 million) |
| `21_generator_simulation.py` | Generators as circuit elements: open-circuit characteristic and load regulation, AVR and governor on a load step, sudden short circuit, a generator on a stiff network, a PM wind generator behind a rectifier, a self-excited DC generator | line voltage within 0.1 % of the phasor solution; steady fault current 191.8 A (E/Z 191.8 A); swing 4.14 Hz (predicted 4.14 Hz) |
| `20_ev_charging_station.py` | Distributed EV charging station at four levels: pack charge curve, a DC fast-charger converter (CC-CV into a lithium-ion pack), a station with storage and solar, and its distribution module | 75 kWh pack 10 → 80 % in 24 min; charger holds 60 A then tapers at 398 V; `tou` moves 288 kWh out of the peak |
| `18_power_system_studies.py` | ETAP-style studies on one plant (`.psys`): load flow, short circuit, relay vs breaker coordination, arc flash at 480 V, motor start, one-line diagram, plus the harmonic and stability cases | 480 V bus: 38.9 kA, 20.7 cal/cm2 (PPE 3); motor start dips the MV bus 11 %, accelerates in 4.5 s |
| `14_value_changes.py` | Standard-value design (ideal vs E12/E24/E96 resistor), a buck converter with load and reference changes during the run, and value overrides from code | E24 puts the 1 kHz cut-off at 995 Hz (−0.5 %), E12 at 1061 Hz (+6 %) |

Netlist examples are in `circuits/`:

```bash
python -m openpe run circuits/buck_current_mode.net --plot buck.png --summary
python -m openpe run circuits/three_phase_rectifier.net
python -m openpe run circuits/ce_amplifier.net --plot ce.png    # .op + .ac + .tran
python -m openpe run circuits/opamp_sallen_key.net              # .ac
python -m openpe run circuits/diode_iv.net --plot iv.png        # .dc
python -m openpe run circuits/interleaved_buck.net               # .subckt + .losses
python -m openpe run circuits/instrumented_buck.net          # .meter bench: voltmeter, analyser, scope, ...
python -m openpe blocks          # list control block types
python -m openpe power powersystems/industrial_plant.psys --plot sld.png   # load flow, short circuit, arc flash ...
python -m openpe ev evstations/downtown_hub.evs --plot hub.png              # EV charging station
```

<p align="center">
<img src="examples/output/01_buck_closed_loop.png" width="48%">
<img src="examples/output/02_inverter_spectrum.png" width="48%">
<img src="examples/output/04_dc_motor_drive.png" width="48%">
<img src="examples/output/05_ac_sweep_buck.png" width="48%">
<img src="examples/output/09_ce_amp_bode.png" width="48%">
<img src="examples/output/11_semiconductor_curves.png" width="48%">
</p>

---
