# OpenPE

**Open-source simulation for power electronics, circuits and energy systems.**

OpenPE is a Python package and desktop/browser application that brings switching-converter simulation, SPICE-class circuit analysis, control design,
electric machines, power-system studies, EV charging, solar plants and optoelectronics into one scriptable tool. It is free, MIT-licensed and runs on
Windows, macOS and Linux. The only hard dependencies are NumPy and Matplotlib.

[Documentation](docs/index.md) · [Getting started](docs/getting-started.md) · [Examples](examples/) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## Why OpenPE

| | |
|---|---|
| **One tool, many domains** | Converters and drives, analog electronics, power systems (load flow to transient stability), EV charging, PV plants, LEDs and optical links share one solver, one netlist format and one Python API. |
| **Fast and accurate switching simulation** | Fixed-step MNA with cached per-topology matrices, trapezoidal integration with damped switching steps, and optional adaptive event location that places PWM edges and diode commutations exactly. |
| **Design, not just simulation** | Converter sizing with small-signal and peak-current-mode models, compensator design, magnetics, loss and thermal analysis, EMI pre-compliance, tolerance and Monte-Carlo analysis, reliability. |
| **From model to hardware** | C code generation from the control schematic, hardware- and software-in-the-loop, FMI 2.0 export of controllers, a 2-D field solver for magnetics. |
| **Verified against references** | 17 closed-form checks and 14 circuits compared with ngspice, run in CI: `python -m openpe validate --ngspice`. |
| **Approachable** | Drag-and-drop schematic editor in the browser, a Tk desktop studio, ready-made examples, and installers for Windows. |

## Install

```bash
pip install openpe            # numpy + matplotlib
openpe --version
openpe examples ./examples    # copy the bundled circuits and scripts
openpe editor                 # schematic editor in your browser
openpe gui                    # desktop studio (Tk)
```

From a checkout: `pip install -e ".[dev]"`. A Windows installer and standalone executables are built by the release workflow
(see [Getting started](docs/getting-started.md#installation)).

## Quick start

```python
import openpe as pe

c = pe.Circuit("Buck 48 V -> 12 V")
c.V("Vin", "in", "0", 48)
c.S("Q1", "in", "sw", gate="g")                 # ideal switch driven by control signal "g"
c.D("D1", "0", "sw")
c.L("L1", "sw", "out", 100e-6)
c.C("C1", "out", "0", 220e-6)
c.R("RL", "out", "0", 6)
c.add(pe.Constant("d", 0.25), pe.PWM("g", "d", freq=50e3))

res = c.simulate(dt=2e-6, t_end=10e-3, adaptive=True)   # exact PWM edges at 10 steps per switching period
print(res.last(1e-3).mean("V(out)"))                     # -> 11.99
res.plot("V(out)", ["I(L1)", "I(D1)"], save="buck.png")
```

The same circuit as a netlist: `openpe run circuits/buck_current_mode.net --plot out.png`.
More in [Getting started](docs/getting-started.md): analog circuits, AC and noise analysis, parameter sweeps, closed-loop control.

## Capabilities

| Area | What you get | Documentation |
|---|---|---|
| Circuit simulation | Transient, `.op`, `.dc`, `.ac`, `.noise`, `.step`; SPICE sources and `.model` cards, `.lib` / `.include`, behavioural sources; BJT, MOSFET, op-amp, diodes; adaptive stepping; periodic steady state; Monte-Carlo, sensitivity, worst case | [Circuit simulation](docs/simulation.md) |
| Power electronics | Ten-topology converter design with efficiency estimate; averaged CCM, DCM and peak-current-mode models; compensator design; magnetics; induction and PM machines with FOC and V/f drives; grid-tied inverter; device-loss library and thermal model; EMI/LISN against CISPR 32; reliability | [Power electronics](docs/power-electronics.md) |
| Power systems | Load flow, short circuit, harmonics, arc flash, protection coordination, motor starting, transient stability, N-1 contingency, voltage stability, unbalanced load flow, optimal power flow with LMPs | [Power-system studies](docs/power-systems.md) |
| Energy systems | EV charging stations with design and planning; PV modules, plants, weather-based yield, financial model | [EV and solar](docs/energy-systems.md) |
| Optoelectronics | LED, laser, photodiode and optocoupler elements; photometry, link budget, receiver and flicker tools | [Optoelectronics](docs/optoelectronics.md) |
| Interfaces | Drag-and-drop browser editor with live waveforms and current-flow animation; Tk desktop studio; CLI; HTML reports | [Editor and Studio](docs/editor-and-studio.md) |
| Embedded controllers | ADC / DAC, timer-based PWM with dead band, trip zone, watchdog, fixed-point (Q-format) arithmetic, CPU-time and memory budgets per MCU, CAN-style links, firmware package with a bit-exact fixed-point C controller | [Embedded](docs/embedded.md) |
| VLSI / ULSI | Technology scaling nodes, transistor-level CMOS, logical-effort cell library, gate-level logic simulation and a Verilog subset, static timing, power, interconnect, sizing, variation, SRAM margins | [VLSI](docs/vlsi.md) |
| Hardware and co-simulation | C code generation, hardware- / software-in-the-loop over UDP or serial, FMI 2.0 controller FMUs, 2-D magnetic field solver | [Co-simulation](docs/co-simulation.md) |

## Quality

* **Tests:** 489 automated tests (unit, integration, browser end-to-end, packaging), run on Python 3.10 and 3.13 in CI.
* **Validation:** `python -m openpe validate` checks 17 circuits against closed-form results; `--ngspice` compares 14 circuits with
  [ngspice](https://ngspice.sourceforge.io/). See [Validation, accuracy and performance](docs/validation-and-performance.md).
* **Performance:** `python -m openpe bench`; large circuits run 4-5x faster with vectorised element banks and a sparse solver.

## Scope and limitations

OpenPE targets design exploration, teaching and early-stage verification. It is **not** a sign-off tool: device libraries hold generic parts
(load vendor models from your own copy), there is no hard real-time target, no 3-D field solver, and some analyses (for example the AC optimal power
flow) are deliberately simplified. Each documentation page states what is not modelled. See also the
[positioning against commercial and open-source tools](docs/market-comparison.md).

## Project layout

`openpe/` is layered: `controls` and `core` (blocks, solver, devices), domain packages (`analysis`, `powerelec`, `photonics`, `energy`, `power`, `ev`),
integration (`formats`, `cosim`, `verification`) and `apps` (editor, studio). Ready-to-run models live in `circuits/`, `powersystems/`, `evstations/`
and `examples/`. Details and the dependency rules are in [Architecture](docs/architecture.md).

## Contributing

Bug reports, circuits for the validation suite and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
For security issues see [SECURITY.md](SECURITY.md).

## License

MIT. Vendor device models, if you use them, remain under their owners' licences; OpenPE ships none.
