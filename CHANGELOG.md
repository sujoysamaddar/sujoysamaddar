# Changelog

All notable changes. Versions follow `openpe.__version__`; the release tag `v0.3.0` is created by the maintainer (the CI proxy used for
development cannot push tags), so entries after 0.3.0 are listed under *Unreleased*.

## Unreleased

### Solver
* Optional adaptive stepping (`adaptive=True`): PWM carrier crossings and diode / thyristor commutations are located inside the step; output stays on the uniform grid.
* Vectorised element banks for identical R, C and L elements and an optional sparse LU for large circuits: 4-5x faster on 200-1500-node circuits. `python -m openpe bench`.
* Behavioural `B` / `E` / `G` sources, `.func`, brace expressions, `.lib` sections, `PARAMS:` subcircuits, `.noise`, `.step`, PULSE / EXP / PWL sources, `.model` cards.
* `PeakCurrentMode` control block; `External` block for co-simulation.

### Analysis and design
* Averaged models for DCM and peak-current-mode control; periodic steady state (shooting); EMI / LISN with CISPR 32 limits; tolerance, sensitivity and worst-case analysis; reliability models.
* Induction motor, PMSM FOC and V/f drives, grid-tied inverter, device-loss library with a thermal loop, C code generation.
* Power systems: N-1 contingency, PV-curve voltage stability, unbalanced load flow, optimal power flow with LMPs.
* Hardware- / software-in-the-loop, FMI 2.0 controller FMUs (export and import), 2-D magnetic field solver.

### Simulator
* Schematic editor: varistor, thermistor, varactor, JFET, relay, transmission line and three-phase transformer parts, with two new examples.
* `.nodeset` (pull-then-release DC solve) to select one state of a bistable circuit.
* Three-phase transformer banks with vector groups (`T3` element, `ThreePhaseTransformer`).
* `.step COMPONENT list ...` sweeps a component's value directly (no `.param` needed).
* Temperature sweeps: `.temp -40 27 125` and `.step temp list ...`.
* `.step` now sweeps AC, noise, operating-point and the other small-signal analyses from the command line (one block and one plot per value).
* Monte Carlo and worst case over operating points (`.mc V(out) ...` on an `.op` netlist) and over any analysis through a callable (AC corner, loop-gain phase margin, ...).
* Voltage-dependent capacitor (`CV`, `VarCap`) and a nonlinear output capacitance on switches (`coss`).
* IGBT turn-off tail (`tail`, `tail_tau` on `Switch` / `S` lines).
* Control blocks `ONDELAY`, `OFFDELAY`, `ONESHOT`, `COUNTER`, `MUX`, `PEAK`.
* Control blocks `PLL3` (three-phase SRF PLL), `MIN`, `MAX`, `SR` (latch), `DEADBAND`; `PLL` is now available from netlists.
* Relay / contactor (`RLY` element) with coil dynamics and pull-in / drop-out hysteresis.
* Result export and import (`to_pwl`, `to_npz`/`from_npz`, `from_csv`) and the `harm`, `hphase`, `ripple` measurements.
* Multi-winding transformer (`TM` element): any number of secondaries with ratios, winding resistance and leakage, shared saturating magnetising branch.
* Transformer magnetising saturation (`isat`, `lsat`) and core loss (`rc`): inrush current and overexcitation.
* Local-truncation-error transient step control (`lte=1`): step doubling with Richardson error estimate, output on the uniform `dt` grid.
* Junction FET (`J`, models `NJF` / `PJF`).
* Op-amp input voltage and current noise (`en`, `i_n`, with 1/f corners) in the noise analysis.
* Varistor (`MOV`) surge clamp and NTC / PTC thermistors following the circuit temperature.
* Transmission line conductor loss (`r=`).
* Named and derived `.measure` lines (`.measure eff = pout / abs(pin)`).
* `PWL(file=...)` sources from CSV data, periodic repeat, and `PWL.from_results` to replay a simulated waveform.
* Real inductors and capacitors from the netlist: `dcr / cp / rp` on `L` lines and `esr / esl / rleak` on `C` lines.
* Electro-thermal loop (`analysis.electrothermal`): junction temperature feeds back into the on-resistance until the steady state, with runaway detection.
* `openpe check` and `circuit.check()`: floating nodes, voltage-source loops, current-source cut-sets and unknown signal names are reported by name; the singular-matrix error now names the cause.
* Lossless transmission line (`TL` element, `TransmissionLine`): exact delay and reflections in the transient, exact two-port in AC.
* MOSFET weak inversion (`nsub`): smooth subthreshold conduction with an exponential tail, off-state leakage and a continuous gm.
* BJT charge storage: `TF`, `TR` and voltage-dependent `CJE / CJC` (`VJE`, `MJE`, `VJC`, `MJC`, `FC`) in transient and AC.
* Diode charge storage: transit time `TT` (reverse recovery, diffusion capacitance) and voltage-dependent depletion capacitance `CJO / VJ / M / FC`, in transient and AC. Diode `CJO` is now voltage dependent (it was a fixed capacitance).
* `.step` sweeps from the command line: a measure table per step value, CSV, overlay plot and parallel runs (`--workers`, `run_steps(workers=)`, `step_table`).
* `.options` (reltol, abstol, vntol, gmin, itl4, method, temp, tnom) now take effect in every analysis instead of being ignored.
* Circuit temperature: `.temp` / `set_temperature` with resistor tempcos, diode and BJT saturation current and thermal voltage, MOSFET mobility and threshold; `.step` over temperature.
* `.stop` conditions end a transient when a signal crosses a level (`stop_when`, `Results.stopped`).
* N-port Z / Y / S parameters (`.sp`, `circuit.sparams`) with Touchstone export; plots and CSV export for loop gain, impedance and sweep families.
* Netlist directives `.mc` (Monte Carlo), `.worst` (worst-case corners) and `.ic` (initial node voltages).
* Driving-point impedance (`.zin`, `circuit.zin`), root locus over a component value, group delay.
* Loop gain and stability margins by the Middlebrook / Tian two-injection method (`circuit.loop_gain`, `.stab`).
* Measurements `freq`, `period`, `duty`, `integ`, `cross`, `at`, `maxat`, `minat`; nested two-source DC sweep (`.dc V1 ... V2 ...`, `circuit.dc2`).
* New analyses: transfer function (`.tf`), poles and zeros (`.pz`), DC sensitivity (`.sens`) and a Fourier table (`.four`, `Results.fourier`), also from the Python API (`circuit.tf / pz / sens`).

### VLSI
* Design for test (fault simulation, ATPG, compaction, scan), clock-tree estimation, IR drop and electromigration, NBTI/HCI ageing, annealing placement with timing feedback, voltage scaling; `openpe vlsi atpg|place|age`.

### Quality and gaps closed
* Tooling: parallel test runs (pytest-xdist, 6 min to under 2), CI concurrency cancel and pip cache; ruff and mypy configuration (both clean), coverage gate (93 %, floor 80 %), lint / type / package-metadata CI job, pre-commit, editorconfig, `py.typed`, PR and issue templates, dependabot.
* Noise analysis now includes BJT shot noise, MOSFET channel thermal noise and 1/f flicker noise (`kf`, `af`).
* Depot charging: `optimal` policy (receding-horizon LP, scipy HiGHS) that minimises energy cost and peak charge.
* Ageing: resistance growth, power fade and lithium plating.

### Electric vehicles
* `openpe.ev` vehicle side: drive cycles, traction-motor torque / efficiency maps, powertrain energy and range with regeneration, BMS (EKF state of charge, balancing, derating), ageing, on-board charger and EVSE signalling, trip planner, `openpe vehicle`; closed-loop driver model, wind / altitude, pack cooling and Monte-Carlo range studies (`vehiclesim`); depot / fleet charging simulation with valley-filling and vehicle-to-grid (`fleet`); cell-level pack simulation (`packsim`).

### Embedded and VLSI
* Embedded: real-time scheduling analysis and simulation (`scheduler`, `openpe rtos`), digital filters with fixed-point and C generation (`dsp`), CRC catalogue (`crc`), MCU power and battery life (`mcupower`).
* `openpe.embedded`: ADC / DAC, digital PWM timer with dead band, trip zone, watchdog, Q-format fixed-point blocks and bit-exact C generation, MCU CPU / memory budgets, computation delay, CAN-style links, firmware package, `openpe firmware`.
* `openpe.vlsi`: technology nodes, alpha-power-law CMOS, logical-effort cells, event-driven gate-level simulator with a structural-Verilog subset, static timing, power, interconnect, sizing, variation, SRAM noise margins, `openpe vlsi`.

### Quality
* Validation against closed-form references (`python -m openpe validate`) and against ngspice (`--ngspice`), both in CI.
* Refreshed editor and Studio appearance; HTML report generator.

## 0.3.0

* Installable package, console scripts (`openpe`, `openpe-studio`), bundled examples, standalone executable build and Windows installer script.

## 0.2.x and earlier

* Power-converter design suite, optoelectronics, solar plant study, EV charging stations, generator models, ETAP-style power-system studies,
  drag-and-drop schematic editor, Studio desktop application, loss and thermal analysis.
