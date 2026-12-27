# OpenPE documentation

| Page | Contents |
|---|---|
| [Getting started](getting-started.md) | Installation, running from PyCharm, the bundled examples |
| [Circuit simulation](simulation.md) | Netlist format, analyses (`.tran`, `.op`, `.dc`, `.ac`, `.noise`, `.tf`, `.pz`, `.sens`, `.four`, `.step`), changing values at run time, instruments, adaptive stepping, steady state, tolerance analysis, behavioural sources and model libraries, losses and thermal tools |
| [Schematic editor and Studio](editor-and-studio.md) | The browser editor, the Tk desktop application, HTML reports |
| [Power electronics](power-electronics.md) | Converter design and small-signal models, machines and drives, device losses, EMI, reliability, code generation, magnetics |
| [Power-system studies](power-systems.md) | Load flow, short circuit, harmonics, protection, stability, contingency, unbalanced load flow, optimal power flow |
| [EV charging and solar](energy-systems.md) | Charging-station simulation and planning, PV modules and plants, weather-driven yield and economics |
| [Optoelectronics](optoelectronics.md) | LED, laser, photodiode and optocoupler models; optical link and lighting design |
| [Electric vehicles](electric-vehicles.md) | Drive cycles, traction motor, powertrain energy and range, BMS, ageing, on-board charger, trip planner |
| [Embedded controllers](embedded.md) | ADC / PWM timer / fixed point / CPU budget / firmware generation |
| [VLSI and ULSI](vlsi.md) | Technology scaling, CMOS circuits, logic simulation, static timing, power, interconnect, SRAM |
| [Co-simulation](co-simulation.md) | Hardware- and software-in-the-loop, FMI 2.0 |
| [Validation, accuracy and performance](validation-and-performance.md) | Closed-form and ngspice cross-checks, accuracy notes, benchmarks, limitations |
| [Market comparison](market-comparison.md) | How OpenPE compares with commercial and open-source tools |
| [Architecture](architecture.md) | How the solver works, project layout |

The API reference is the docstrings: `python -c "import openpe; help(openpe.Circuit)"`. Each module opens with a description of its model and limits.
