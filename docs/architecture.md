# Architecture

## How the solver works

1. Gated switches take their state from the control signals of the
   previous step.
2. The MNA system `A·x = b` is solved. `A` depends only on the switch
   states (and the integration method), so its inverse comes from a cache.
   Only `b` (sources and element history) is rebuilt every step.
3. Diodes and thyristors check their state against the solution and the
   step is repeated until the states are consistent. If the iteration
   cycles (a device current crosses zero inside the step), the
   least-violating state is accepted. Those steps are counted in
   `res.meta["stats"]["ambiguous_steps"]`.
   Nonlinear devices are solved inside this loop by Newton-Raphson. The
   linear part of the matrix stays cached and only device linearisations
   are re-stamped. Junction-voltage limiting, round-off limit-cycle
   detection and automatic step subdivision keep it converging.
4. If the topology changed, the step is redone with backward Euler (no
   trapezoidal ringing), and the first step always uses backward Euler.
   Linear solves use the cached inverse plus one step of iterative
   refinement, so even ill-conditioned circuits (for example a floating
   mains-side bridge) keep KCL and the power balance exact.
5. Element histories are updated, sensors read and the control circuit is
   evaluated. Carrier-type blocks (triangle, sawtooth, square, PWM) are
   sampled at the middle of the interval they control, which removes the
   systematic duty-cycle bias of naive sampling.

`res.meta["stats"]` reports steps, matrix factorisations, damped steps,
Newton iterations, subdivided steps and CPU time.

## Package layout

OpenPE is organised in layers. A package may import only from the packages listed for it; the rule is enforced by `tests/test_structure.py`, which
checks the module-level import graph for cycles and for forbidden dependencies. (Imports inside functions are allowed for optional, heavy or
upward-looking features and are used sparingly, for example `Results.loss_report`.)

```
openpe/
  controls/       control-circuit blocks (sources, math, PWM, PI / PID, transfer functions, transforms, PLL, peak-current mode, External)      depends on: -
  core/           Circuit, Simulator (MNA, Newton, adaptive stepping), elements, analog devices, element banks, results, waveforms, units,
                  value changes, plot style, E-series, battery cell data                                                                         controls
  analysis/       parameter / AC sweeps and Monte Carlo (sweeps.py), losses, measures, instruments, steady state, EMI, tolerance, reliability,
                  design-parameter handling, solve-for tuning                                                                                    core, controls
  powerelec/      converter topologies, small-signal models, magnetics, machines, drives, grid-tied inverter, device-loss library, 2-D field solver  core, controls
  photonics/      LED, laser, photodiode, optocoupler elements and optical design tools                                                         core
  energy/         PV modules and plants, weather, layout, finance                                                                                core
  power/          power-system studies: load flow, short circuit, protection, arc flash, stability, contingency, OPF, .psys files                 core
  ev/             EV charging stations: vehicles, chargers, policies, planning, cost, distribution, .evs files, vehicle powertrain, BMS, ageing, on-board charger, trip planner                                    core, energy, power, powerelec
  formats/        the netlist parser and the behavioural-expression parser                                                                       core, controls, powerelec, photonics
  embedded/       microcontroller peripherals, fixed point, CPU budgets, communication links, firmware generation                          core, controls, cosim
  vlsi/           technology models, CMOS circuits, standard cells, logic simulation, timing, power, interconnect, SRAM                      core
  cosim/          C code generation, hardware / software in the loop, FMI 2.0                                                                    core, controls
  verification/   closed-form validation, ngspice cross-validation, benchmark                                                                     core, formats
  apps/           Tk studio, browser-editor server and the editor itself (apps/editor/index.html), themes, HTML reports                          everything below
  cli.py          the command-line interface; __main__.py is a two-line entry point
  _compat.py      keeps the old flat import paths working (openpe.simulator is openpe.core.simulator)
  _paths.py       locates the bundled example data in an installed package or a checkout
```

### Where to put new code

* A new circuit element or device: `core/` if it is generic, otherwise the domain package that owns it (`powerelec/`, `photonics/`). Register netlist syntax in `formats/netlist.py`
  and, if it has a natural "value" for `.change`, call `core.changes.register_default_attr` from its module.
* A new control block: `controls/blocks.py` plus a line in `formats/netlist.py`'s block table.
* A new study or analysis: `analysis/` (circuit-level) or `power/` (network-level); give it a CLI sub-command in `cli.py`.
* A model with a known reference: add a case to `verification/validation.py` (closed form) or `verification/crossval.py` (ngspice).

### Compatibility

Code written against the flat layout keeps working: `import openpe.simulator`, `from openpe import hil` and `from openpe.control import PI` resolve to the
same objects as the new paths. New code should use the sub-package paths (`from openpe.core.simulator import Simulator`, `from openpe.cosim import hil`).

### Repository

```
examples/        runnable showcase scripts (+ output/ plots)         circuits/      example netlists
powersystems/    example power-system (.psys) cases                   evstations/    example EV charging stations (.evs)
tests/           pytest suite: analytic checks, editor API, browser end-to-end, structure, ngspice cross-validation
packaging/       PyInstaller build, Windows installer (Inno Setup)    docs/          documentation and screenshots
gui.py, main.py, run_examples.py, run_tests.py                         one-click launchers (also as PyCharm run configurations in .run/)
```
