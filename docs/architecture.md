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

## Project layout

```
openpe/
  elements.py    power-circuit elements (R, L, C, sources, switches, magnetics, DC motor)
  devices.py     analog devices (Shockley/Zener diode, BJT, MOSFET, E/G/F/H sources, op-amp)
  control.py     control blocks (sources, math, PWM, PI/PID, TF, ZOH, transforms, PLL, ...)
  circuit.py     Circuit container, palette shortcuts, subcircuits
  simulator.py   MNA solver: transient (matrix caching, switch iteration, Newton), .op, .dc, .ac
  results.py     waveform analysis, plots, CSV
  analysis.py    parameter sweep, injection AC sweep, Monte Carlo, Bode helpers
  losses.py      loss report (conduction + switching), efficiency, junction temperature
  measures.py    named measurements (.measure): statistics, thd, step-response metrics, power, efficiency
  tuning.py      solve_for(): find the parameter value that reaches a measured target
  designparams.py  find / change / sweep the numeric values of a netlist (design-time parameters), overrides, E-series snapping
  changes.py     value changes: Circuit.at / set_value and the .change directive
  eseries.py     standard component values (E6 ... E96): nearest / step
  netlist.py     text netlist parser
  plotstyle.py   modern matplotlib look (light / dark) used by every saved figure
  theme.py       OpenPE Studio themes (light / dark)
  instruments.py virtual meters and output devices (voltmeter ... logger), read from Results
  ev/            EV charging stations (with design and planning: queueing, cost model, expansion plan): battery pack, vehicles, chargers, smart-charging policies, solar and storage,
                 distribution module (load flow, faults, protection, harmonics, bill of materials), .evs files
  pv.py          photovoltaic module: single-diode model fitted to datasheet values, I-V curves, partial shading
  solar.py       sun position, irradiance, cell temperature, inverter, daily and annual yield, tilt optimisation
  weather.py     hourly weather: EPW / PVGIS / csv readers, synthetic typical years
  converters.py  converter topology library: design equations, stress and loss estimates, generated netlists
  smallsignal.py averaged small-signal converter models, loop margins, compensator design
  magnetics.py   inductor and transformer design (gapped ferrite), core and copper loss
  optoelectronics.py  LED / laser, photodiode / solar cell and optocoupler circuit elements (netlist O, Z, A)
  optics.py      photometry, LED strings and drivers, flicker, illuminance, optical link budget, receiver noise
  pvdb.py        module and inverter library, PVsyst .PAN / .OND readers
  plant.py       hourly plant simulation: shading, IAM, bifacial, loss tree, P50 / P90, HTML report
  solarlayout.py string sizing, array design, cable sizing, bill of materials
  solarfin.py    self-consumption, battery dispatch, LCOE / NPV / IRR / payback
  machines.py    generators as circuit elements: synchronous (wound field or PM) and DC, with prime-mover torque input
  batterymodel.py  lithium-ion cell data shared by the Battery element and openpe.ev
  power/         ETAP-style power-system studies: load flow, short circuit, protection, arc flash, motor starting,
                 stability, harmonics, dispatch / reliability / cables, one-line diagram, .psys files
  gui.py         OpenPE Studio desktop GUI (Tkinter + matplotlib)
  server.py      local web server for the schematic editor (/api/simulate)
  editor/        the drag-and-drop schematic editor (single HTML file, no dependencies)
  __main__.py    command-line interface (gui, editor, run, power, ev, solar, pv, optics, converter, blocks); no arguments = desktop GUI
examples/        runnable showcase scripts (+ output/ plots)
circuits/        example netlists
powersystems/    example power-system (.psys) cases
evstations/      example EV charging stations (.evs)
tests/           pytest suite (analytic checks of every feature, editor API, browser e2e)
docs/            screenshots
gui.py, main.py, run_examples.py, run_tests.py   one-click launchers (also as PyCharm run configs in .run/)
requirements.txt                          numpy, matplotlib, pytest
```
