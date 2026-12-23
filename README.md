# OpenPE — open-source power-electronics and circuit simulator

OpenPE is a Python circuit simulator for **power electronics, motor drives,
their control loops, and analog electronics**.  It combines the features
that make dedicated power-electronics simulators such as PSIM pleasant to
use with the analyses of general-purpose SPICE-class simulators.

From the power-electronics side:

* ideal switch models and a fast fixed time step
* a power circuit kept separate from the control circuit, linked by sensors
* ready-made PWM, PI and dead-time blocks
* motor-drive elements
* a waveform viewer with FFT/THD
* parameter sweeps and AC sweeps on the switching circuit itself

From the SPICE side:

* DC operating point, DC sweep, AC small-signal and Monte Carlo analyses
* nonlinear diodes, Zeners, BJTs and MOSFETs solved by Newton-Raphson
* controlled sources and op-amps

It's pure Python: only `numpy` is required, and `matplotlib` is optional
for plots.

```python
import openpe as pe

c = pe.Circuit("Buck 48 V -> 12 V")
c.V("Vin", "in", "0", 48)
c.S("Q1", "in", "sw", gate="g")        # ideal switch driven by signal "g"
c.D("D1", "0", "sw")
c.L("L1", "sw", "out", 100e-6)
c.C("C1", "out", "0", 220e-6)
c.R("RL", "out", "0", 6)
c.add(pe.Constant("d", 0.25), pe.PWM("g", "d", freq=50e3))

res = c.simulate(dt=0.21e-6, t_end=10e-3)
print(res.last(1e-3).mean("V(out)"))   # -> 11.99
res.plot("V(out)", ["I(L1)", "I(D1)"], save="buck.png")
```

The same package handles analog electronics:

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

## Desktop GUI: OpenPE Studio

```bash
python gui.py                    # or: python main.py, python -m openpe, python -m openpe gui file.net
```

<p align="center"><img src="docs/studio.png" width="90%" alt="OpenPE Studio desktop window"></p>

OpenPE Studio is a native desktop window built on Tkinter and matplotlib.
Both ship with the python.org installers, so there's nothing extra to
install.

* **Library:** all bundled netlists and example scripts. Double-click a
  netlist to open it, or a script to run it.
* **Netlist editor:** syntax colouring, plus New, Open, Save and Save as.
* **Running:** ▶ Run (`F5`) simulates in the background, so the window
  stays responsive.
* **Result tabs:**
  * **Waveforms:** pick signals, stacked or overlaid, with matplotlib's
    zoom, pan and save toolbar, engineering-unit axes and `.measure`
    results.
  * **AC analysis:** Bode plots with the −3 dB corners marked.
  * **DC sweep:** sweep curves.
  * **Operating point:** a table of node voltages, currents and device
    values.
  * **Script plots:** the PNGs produced by the example script you just ran.
  * **Log:** messages and errors.
* **Other:** export waveforms to CSV, and open the drag-and-drop schematic
  editor (below) from the Tools menu or toolbar.
* **Design parameters panel:** lists every adjustable value in the open
  netlist, grouped by element:
  * `.param` values
  * R/L/C values
  * source DC, AC and SIN/SQUARE/STEP settings
  * switch, diode, transistor and op-amp options
  * every control-block setting (Kp, Ki, PWM frequency...)
  * transformer and coupling values
  * `.tran`, `.ac` and `.dc` limits

  Select a value, then type a new one, drag the slider (÷10 to ×10 of the
  original), or use `↑`/`↓` to step ±10 %. The change is written into the
  netlist and, with **Auto-run**, re-simulated immediately. Changed values
  are highlighted and **Reset** restores the original.
* **Parameter sweep:** sweep the selected value over a linear or log range
  and overlay the chosen signal for every value. The log gets a table of
  mean, min, max and final value per run, or peak gain and bandwidth for AC
  analyses. The design itself is not modified.

Design-time parameters are also available in Python:

```python
from openpe.designparams import extract_params, find, set_param
text = open("circuits/rlc_step.net").read()
text = set_param(text, find(extract_params(text), "R1.value"), "22")
```

## Changing values

There are five ways to change a value, from the design stage to the middle of a simulation.

**1. During the simulation (`.change`, `Circuit.at`).** Change a component or control-block value
at a chosen time, with no extra switches or sources. A load step is one line:

```text
.change 4m Rload 3                 ; the load resistor becomes 3 ohm at 4 ms
.change 7m vref 9                  ; control signal 'vref' (a CONST block) steps to 9
.change 0.3 M1 tload=4             ; DC-motor load torque, by parameter name
```

```python
c.at(4e-3, "Rload", 3.0)           # same thing from Python
c.at(2e-3, "V1", freq=2e3)         # any parameter: here the frequency of a sine source
c.set_value("R1", 4.7e3)           # or change a value right now, before simulating
```

Targets are element names (`R1`, `V1`, `M1`, `T1_Lm`...) or control blocks, named by their
output signal or by their netlist name (`B4`). A change takes effect from the first time step
that starts at or after its time. Waveform plots (Studio, the browser editor and `Results.plot`)
mark where values changed. Unknown targets or parameters, and invalid values such as a
resistor ≤ 0, are rejected before the run starts, with the list of valid names.

**2. Standard component values (E-series).** `openpe.eseries` implements E6, E12, E24, E48 and E96:

```python
from openpe import eseries
eseries.nearest(4.6e3, "E24")      # 4700.0
eseries.step(4.7e3, +1, "E24")     # 5100.0  (next standard value up)
eseries.step(4.7e3, -1, "E96")     # 4640.0
```

`designparams.snap_to_series(text, "E24", "RC")` snaps every R and C in a netlist and reports the
error each snap makes. Example 14 shows how a 1.59 kΩ resistor becomes 1.6 kΩ (E24, −0.5 % on
the cut-off) or 1.5 kΩ (E12, +6 %).

**3. Without editing the file (command line).**

```bash
python -m openpe run circuits/load_step.net --list-params            # what can be changed
python -m openpe run circuits/load_step.net --set Rload.value=4 --set .tran."stop time"=6m
python -m openpe run circuits/rlc_step.net --sweep R1.value=2:50:6:log --csv sweep.csv
```

`--set LABEL=VALUE` is repeatable. A mistyped label gets suggestions ("did you mean:
R1.value..."). `--sweep LABEL=START:STOP:N[:log]` re-runs the circuit for each value and
tabulates the netlist's `.measure` lines.

**4. OpenPE Studio.** The Design parameters panel (value box, slider, ±10 % stepping, sweep) has
a **Standard values** row with previous / next / Snap buttons for the E-series of your choice.
**Tools → Snap R / C / L values to a standard series** converts the whole design in one step
(one Ctrl+Z undoes it), and **Tools → Schedule a value change** inserts a validated
`.change` line. The `.change` times and values are themselves tunable parameters.

**5. Browser schematic editor.** Double-click any part for a quick tuner next to it: a value box,
a ÷10…×10 slider, ◀ ▶ to step through standard values, **Snap**, and Reset. Turn on **Auto-run**
and the waveforms update while you drag the slider. Resistors, capacitors, inductors and sources
also have **Change at time / Change to** fields. The **Std values** button snaps the selection (or
the whole circuit) to the chosen E-series.

<p align="center"><img src="docs/editor_tuner.png" width="80%" alt="Quick tuner in the schematic editor, with a value change marked on the waveform"></p>

## Loss, thermal and design tools

**Losses and efficiency.** Give switching devices data-sheet style loss parameters and ask for a
report:

```text
S1 in sw g ron=15m vf=0 eon=25u eoff=35u vref=48 iref=10      ; MOSFET: energies measured at 48 V / 10 A
D1 0 sw vf=0.45 ron=8m erec=2u vref=48 iref=10                 ; Schottky: reverse-recovery energy
.losses in=Vin out=Rload                                        ; report after the run
```

```python
rep = res.last(0.4e-3).loss_report(output="Rload", input="Vin")
print(rep)                       # per device: conduction W, switching W, total, and efficiency
rep.efficiency, rep.switching_loss, rep.to_dict()
```

* **Conduction loss:** the mean of v·i over the window, including `ron` and the on-state drop `vf`.
* **Switching loss:** each turn-on, turn-off or recovery adds `E · (V / vref) · (I / iref)`, where V and I are
  the actual blocking voltage and current at that commutation. The running total is the probe `Esw(S1)`.
* **Efficiency:** the output power divided by (input power − energy stored in C/L + switching loss). The
  stored-energy term keeps the figure correct even when the window is not a steady-state period.
  Switching loss is a post-processed estimate that the simulated circuit does not draw, so it is added to
  the input.
* **Sampling error:** "other" in the report includes a sampling error that halves when the time step
  halves. Use at least 200 steps per switching period for sub-percent figures.
* **Junction temperature:** `res.junction_temperature("S1", stages=[(0.8, 0.002), (1.2, 0.05)], ta=40)`
  gives Tj(t) for a Foster network of (K/W, J/K) stages, from the device's conduction power plus its
  switching energy.

OpenPE Studio shows the report in a **Losses** tab, and the browser editor in a **Losses** tab fed by the
Analyses panel's *Loss report* option (switches and diodes have energy fields).

<p align="center"><img src="docs/studio_losses.png" width="80%" alt="Losses tab of OpenPE Studio for a two-phase interleaved buck"></p>

**Step-response metrics.** `res.step_info("V(out)", t_step=4e-3)` returns the rise time (10–90 %),
delay, peak, overshoot, peak time and 2 % settling time of a step response, rising or falling.
The same numbers are available as `.measure` lines (`rise`, `delay`, `overshoot`, `peaktime`, `settle`,
`final`, `power`, `eff`, plus `mean`, `rms`, `min`, `max`, `pp`, `thd`):

```text
.measure overshoot V(out) 4m       ; overshoot (%) of the step that happens at 4 ms
```

**Design by target (solving).** Find the parameter value that makes a measurement reach a number:

```bash
python -m openpe run circuits/rlc_step.net --solve R1.value=2:50 --target "overshoot V(b)=20" --save tuned.net
# R1.value = 9.11908 -> overshoot V(b) = 19.9992 (target 20, 10 runs)     analytic: 9.12 ohm
```

```python
from openpe import solve_for
sol = solve_for(open("circuits/rlc_step.net").read(), "R1.value", "overshoot V(b)", 20, lo=2, hi=50)
sol.value, sol.measure, sol.text
```

The solver is the Illinois method (bisection-safe, usually 8–12 runs); add `log=True` / `:log` for ranges
spanning decades. If the target isn't between the measurements at the ends of the range, the error shows both.
OpenPE Studio has **Tools → Solve the selected parameter for a target value** (it searches between the Parameter
sweep *From* and *To* boxes and writes the answer into the netlist) and a **Step metrics** button for the
selected waveform.

**Sub-circuits.** Define a block once and reuse it, with parameters and nesting:

```text
.subckt phase in out duty ph=0            ; ports, then parameters with defaults
S1 in sw g ron=20m
D1 0 sw vf=0.5
L1 sw out 50u
B1 PWM g duty freq={fsw} phase={ph}
.ends
X1 in out d phase ph=0                    ; instances: X<name> nodes... SUBCKT [param=value]
X2 in out d phase ph=180                  ; elements become X1.S1, X2.L1 ... (use them in .plot / .measure)
```

`circuits/interleaved_buck.net` builds a two-phase interleaved buck this way: at D = 0.5 the ripple
currents cancel and the output ripple falls from 133 mV to 4.4 mV (example 16).

**More parts.**

* `SaturableInductor(name, a, b, l0, isat, lsat)`, or `L1 a b 1m isat=2 lsat=100u` in a netlist. Flux linkage is
  λ(i) = lsat·i + (l0 − lsat)·isat·tanh(i/isat). It conserves flux exactly, is a short at DC, has the correct
  small-signal inductance in AC analysis, and records `L(name)` and `flux(name)`.
* `LookupTable(out, in, xs, ys)`, or `B2 LOOKUP y x xs=0,2,4 ys=0,5,1`. It is piecewise linear and holds its end
  values (or extrapolates with `extrapolate=1`).
* `SVPWM(da, db, dc, va, vb, vc, vdc)`, or `B4 SVPWM da db dc va vb vc vdc=400`. It performs min-max
  common-mode injection, so a three-phase inverter reaches Vdc/√3 per phase, 15 % more than sine PWM
  (example 17).

## Drag-and-drop schematic editor

```bash
python -m openpe editor          # opens http://127.0.0.1:8765 in your browser
```

<p align="center"><img src="docs/editor.png" width="90%" alt="OpenPE schematic editor with a buck converter and its waveforms"></p>

Draw a circuit, press **▶ Run** and the waveforms appear below the
schematic. The editor is a single offline HTML page served by a small
local server, which binds to `127.0.0.1` and only parses netlists.

* **Drag and drop:** drag parts from the searchable palette with mouse, pen
  or touch. A grid-snapped ghost follows the cursor, and you can rotate it
  (`R`) or flip it (`F`) before dropping. Clicking a part instead arms
  click-to-place; hold `Shift` to place several.
* **Drop on a wire:** drop a two-pin part (resistor, capacitor, diode, source, cable ...) on a wire, from the palette or by moving it, and the wire is cut and
  the part inserted in series, turned to fit the wire. The target wire lights up while you hover. A part that is already wired in is only moved.
* **Favourites and My blocks:** hover a palette part and click its ☆, or drag it onto the dashed *drop a part here* strip, to pin it at the top of the palette.
  Select parts and wires, give a name and press **Save as block** to keep them as a reusable block; it appears under *My blocks*, drags onto the canvas like a part
  (a second copy gets fresh names), survives a reload, and can be exported and imported as a file.
* **Drag to plot:** drag a wire (its voltage) or a part (its current) from the schematic onto the waveform panel; the signal is added to the plot list (shown as
  chips you can remove) and the simulation re-runs. The part snaps back to where it was.
* **Drop files on the canvas:** a `.json` schematic opens (hold `Shift` to merge it in at the drop point), a block library is imported, and a PVsyst `.PAN`
  module file creates a PV array part with its voltage, current and cell count (or updates the PV part it is dropped on).
* **Align and distribute:** select two or more parts for the align buttons (edges and centres), three or more for even spacing; attached wires follow.
* **Value scrubbing:** drag a property label in the panel sideways to change its value smoothly (`Shift` for faster); one drag is one undo step.
* **Wiring:** drag from any pin to draw a wire. Wires route at right angles
  automatically, and `/` flips the corner. Click to add bends, and end on
  any pin or wire to make a T-junction (junction dots appear by
  themselves). The `W` key gives a dedicated wire tool.
* **Moving:** move single parts or box/shift selections. Attached wires
  rubber-band and stay right-angled. Arrow keys nudge, and `Alt`+drag
  duplicates.
* **Editing:** rotate, flip, copy/cut/paste (with automatic renaming),
  duplicate, delete, undo/redo, zoom to the cursor, pan, fit to view and
  toggle grid snap.
* **Feedback:** hovering a pin highlights its whole net and names it.
  Unconnected pins are marked, and control-signal wires are drawn dashed
  in a different colour from power wires. Connecting a signal to a power
  node is reported as an error.
* **Properties panel:** edit names and values with validation. Tune any
  value at design time with `↑`/`↓` (±10 %, `Shift` for ×10 / ÷10) or the
  mouse wheel. Turn on **Auto-run** in the toolbar and the circuit
  re-simulates after every change. With
  nothing selected it shows the analyses: transient (from initial
  conditions or the bias point), operating point, AC and DC sweep.
* **Results:** stacked waveform plots with a cursor readout, Bode plots
  with −3 dB corners, DC sweeps, and an operating-point table. After an
  operating-point run, node voltages are written onto the schematic.
* **Files:** save and open schematics (`.json`), export the SPICE-like
  netlist, use the bundled examples, and your session is autosaved in the
  browser.
* **Part library:** R, L, C, transformer, DC/sine/square/current sources,
  ideal, PN and Zener diodes, switch, thyristor, NPN/PNP, NMOS/PMOS,
  op-amp, DC motor, voltage/current sensors, probes, ground, net labels and
  17 control blocks (PWM, PI, comparator, dead time, transfer function,
  sample-and-hold...).

---


**Current and voltage direction.**  After a run, the **⇢ Flow** overlay marks the simulated circuit:
animated arrows show the direction of conventional current through every part (the speed follows the
magnitude), red **+** and blue **−** badges mark the higher and lower terminal, and the current is labelled
(**I**, **I + V** or none, from the box in the control bar).  A part that carries only ripple or AC shows a
double-headed `~rms` marker.  The overlay normally shows the settled average; **hover a waveform**, drag the
time slider, or press **▶** to see the instantaneous directions through time (the arrows reverse as the
current does).  Operating-point runs show the DC directions.

**Charts.**  Waveform charts have gradient fills, min/max envelopes for dense switching data, a tooltip card
with the value of every trace, and **drag to zoom / double-click to reset**; the time cursor is shared by all
plots and the schematic.  The same look is used for the figures the Python API saves
(`Results.plot`, `plot_spectrum`, `plot_bode`, `plot_tcc`): see `openpe.plotstyle` (`set_default("dark")`).
Studio's plots have a hover cursor that reads every curve at that time.

**EV station** parts (palette category *EV station*) build charging-station circuits by drag and drop:

| Part | What it is |
|---|---|
| EV battery pack | the lithium-ion pack (`Y`) with vehicle presets: city car 40 kWh, sedan 75 kWh, SUV 100 kWh and truck 300 kWh (800 V class), van, or custom cells and capacity; initial SOC, SOC acceleration, plot SOC and current |
| DC fast charger module (CC-CV) | one part that expands to the whole converter: buck power stage, voltage loop (constant voltage), current loop (constant current), sampling and PWM, set by the voltage limit, current limit and switching frequency |
| EV charging load (constant power) | a plugged-in vehicle for distribution studies: a signal-controlled current source drawing P / V behind a DC-link capacitor, with an optional plug-in time |
| Feeder cable (Cu XLPE) | resistance and reactance from the cable catalog (16 to 300 mm2), length, parallel runs |

The examples *EV DC fast charger* and *EV station feeder (cable and plug-in vehicles)* use them; the feeder example's two bus voltages match the closed-form
solution of the constant-power equations to four digits.

**Measurement** parts (palette category *Measurement*) are instruments that become `.meter` lines when you run:

| Part | Connects | Generates |
|---|---|---|
| Voltmeter | across two nodes | `.meter voltmeter VM1 V(a,b)` (`ac` option) |
| Ammeter (in line) | in series | a 0 V sense source plus `.meter ammeter AM1 I(VAMAM1)` |
| Wattmeter (in line) | current pins in series, voltage pins across the load | `.meter wattmeter WM1 V(v1,v2) I(...)` |
| Power analyser (in line) | as the wattmeter | `.meter analyzer PA1 ... f0=50` (Vrms, Irms, P, Q, PF, THD) |
| Oscilloscope, spectrum analyser, logic indicator, bar gauge | one probe on a net | `.meter scope`, `spectrum`, `indicator`, `gauge` |

The readings appear in the Messages tab after a transient run; the **Measurement bench** example uses an ammeter, a voltmeter and an oscilloscope.
Meters are read from transient runs only.

## Power-system analysis (ETAP-style studies)

`openpe.power` adds the studies a power-system engineer runs in tools such as ETAP, on the same
pure-Python/numpy footing as the circuit simulator.  It is **not** ETAP: see "What this does not do" below.

| Study | Module | What it does |
|---|---|---|
| **Load flow** | `loadflow.py` | Newton-Raphson, Gauss-Seidel and fast-decoupled; transformer taps and phase shift, shunts, generator Q limits (PV to PQ switching), voltage and loading flags, losses. |
| **Short circuit** | `shortcircuit.py` | Symmetrical components and Zbus: 3-phase, L-G, L-L and L-L-G at every bus, X/R, IEC 60909 peak current, post-fault voltages and branch / source contributions. Zero sequence follows the transformer connections (YG, Y, D) and neutral impedances. |
| **Protection** | `protection.py` | Overcurrent relays (IEC NI/VI/EI/LTI, IEEE MI/VI/EI, definite time, instantaneous element), thermal-magnetic breakers, digitised curves, coordination check, TMS suggestion, time-current plot. |
| **Arc flash** | `arcflash.py` | IEEE 1584-**2002** empirical model: arcing current, incident energy, boundary, PPE category; the clearing time comes from the relay curve at 100 % and 85 % of the arcing current. |
| **Motor starting** | `motorstart.py` | Static voltage-dip study (locked-rotor impedance behind the source impedance) and dynamic start (induction-motor model and swing equation): acceleration time, inrush, minimum voltage, stall detection. |
| **Transient stability** | `stability.py` | Classical multi-machine model (E' behind X'd, Kron reduction) for faults, clearing and line tripping, plus critical clearing time by bisection. |
| **Harmonics** | `harmonics.py` | Frequency scan (parallel and series resonances), harmonic voltage distortion from current sources, filters, THD and IEEE 519 limits. |
| **Economics and sizing** | `economics.py` | Economic dispatch (lambda iteration with limits), radial reliability (SAIFI, SAIDI, CAIDI, ASAI, EENS), cable voltage drop, adiabatic short-circuit withstand and selection. |
| **One-line diagram** | `sld.py` | Automatic layout, drawn with load-flow and short-circuit results. |
| **Current in a line** | `meters.py` | Current meter on any line or transformer: magnitude and angle at both ends, power in, rating and loading %, and its share of a chosen three-phase fault. Set with `meter AM1 line=FEED [fault=MV]` in a `.psys` file. |

Systems are built in Python (`PowerSystem.add_bus / add_line / add_transformer / ...`) or in a `.psys` text file:

```text
system name="Industrial plant" base_mva=10 freq=60
bus UTIL kv=13.8
bus MV   kv=4.16
utility GRID bus=UTIL mva_sc=350 xr=12
transformer T1 from=UTIL to=MV mva=7.5 z_pct=6.5 conn=D,YG
motor M1 bus=MV kw=1500 lrc=6
relay FEEDER pickup=120 tms=0.12 curve=IEC-NI inst_pickup=2400
analysis loadflow
meter AM_FEED line=FEED fault=MV
analysis shortcircuit
analysis arcflash bus=MV relay=FEEDER device_kv=13.8
analysis motorstart motor=M1
```

```bash
python -m openpe power powersystems/industrial_plant.psys --plot sld.png        # all analysis lines
python -m openpe power powersystems/cogen_stability.psys --only stability
python -m openpe power powersystems/solar_feeder.psys                            # PV plant (`pv` line) on a weak feeder
python -m openpe gui powersystems/industrial_plant.psys                          # Studio: "Power system" tab
```

```python
import openpe.power as P
case = P.load_psys("powersystems/industrial_plant.psys")
sc = P.ShortCircuit(case.system)
print(sc.fault("LV", "lg").i_ka)                                  # line-to-ground fault current, kA
print(P.motor_start_dynamic(case.system, "M1").to_text())
P.plot_sld(case.system, P.load_flow(case.system), sc, save="sld.png")
```

Checked in `tests/test_power.py` against closed-form values: load flow against a fixed-point solution of the
two-bus equations, short-circuit currents against hand calculation, relay times against the standard
equations, the arc-flash boundary at 5 J/cm2, the equal-area critical clearing time (within 3 %), the
parallel resonance at sqrt(MVAsc/Mvar), and the economic-dispatch optimality condition.
`examples/18_power_system_studies.py` runs the whole sequence.

**What this does not do** (ETAP does, and this project does not):

* No graphical one-line *editor* (the diagram is generated from the model, not drawn by hand), and no
  device, cable or protective-device libraries with manufacturer data or ampacity tables.
* Arc flash is the 2002 empirical model only; the 2018 electrode-configuration model is not implemented.
  The ANSI/IEEE C37 breaker-duty multipliers (momentary / interrupting / 30-cycle) and ANSI/IEC rating checks are not.
* The main load flow is balanced (positive-sequence); a three-phase unbalanced load flow and a DC optimal power flow with
  LMPs are separate studies (`unbalanced.py`, `opf.py`), and there is no state estimation. N-1 contingency analysis and
  PV-curve voltage stability are available (`contingency.py`).
* Transient stability uses the classical model: no exciter, governor, PSS or detailed dynamic models.
  Motor acceleration uses one equivalent-circuit model with no deep-bar or saturation effects.
* No DC systems or battery sizing, no ground-grid design (IEEE 80), no cathodic protection, no
  protective-device sequence-of-operation, no GIS / SCADA / real-time modules, and no cable-pulling or raceway tools.
* Verify results against the standards before relying on them for labels, PPE selection or equipment ratings.

---

## Generator circuit simulation

Electrical generators are circuit elements (`openpe.machines`), so the whole simulator applies to them: rectifiers, grid models, controllers, run-time
changes, loss reports and the instruments.

| Element | Netlist | What it models |
|---|---|---|
| **Synchronous generator** | `W` | Three-phase round-rotor machine: EMF from the field current and rotor speed, stator resistance and synchronous reactance, rotor angle and speed as states with inertia and friction, the electromagnetic torque back on the shaft, optional field saturation. The **field winding** is on two terminals, so the excitation can come from a controlled source, a rectifier or a converter. `psi=` makes it a **permanent-magnet** machine. |
| **DC generator** | `N` | Armature and field windings with saturation and residual magnetism: **separately excited**, **shunt (self-excited, builds up from the residual flux)** or **series**, depending on how the field terminals are wired. Also runs as a motor. |

The prime mover is the `tm=` torque: a number, a function `f(t, w)` or a control signal, so a governor, a turbine curve or a wind gust is built from ordinary
blocks. `ProbeSensor` reads `speed(W1)`, `Ia(W1)`, `If(W1)`, `freq(W1)`, `Te(W1)`, `Pe(W1)` and the rest, so an **automatic voltage regulator** (RMS of the
terminal voltage, PI, field voltage) and a **droop governor** close their loops in the netlist. Ready circuits in `circuits/`:

| Netlist | Shows |
|---|---|
| `synchronous_generator_avr.net` | 20 kW set with an AVR and a 4 % droop governor: a load step at 2 s doubles the current, the AVR restores 230 V, the frequency settles at 48 Hz |
| `generator_short_circuit.net` | sudden three-phase fault: the DC offset, then the steady current E / sqrt(Ra² + Xs²) |
| `generator_on_grid.net` | the set on a stiff network: the rotor swings after a torque step at the electromechanical frequency sqrt(p·Pmax·cos δ / (J·ωs)) |
| `pmsg_wind_rectifier.net` | permanent-magnet wind generator, diode rectifier and DC link accelerating in a gust |
| `dc_generator_shunt.net` | self-excited DC generator: build-up to the saturation intersection, then a load |

All of these are checked against closed-form results in `tests/test_generators.py` (phasor load regulation and short-circuit current to 0.5 %, the swing frequency
to 3 %, DC-machine regulation and the shunt build-up fixed point). The drag-and-drop editor has the three machines in the *Machines* palette
(*Synchronous generator*, *PM generator*, *DC generator*) with the torque input as a signal pin, and two examples. `examples/21_generator_simulation.py` runs
the open-circuit characteristic, load regulation, AVR and governor, fault, grid swing, wind generator and shunt build-up.

**Model limits:** one synchronous reactance per phase (no saliency, damper windings or subtransient behaviour: a sudden short circuit shows the DC offset and the
decay to E/Xs, not the subtransient peak); the EMF and torque couplings use the previous time step's rotor angle, speed and field current, which is accurate when the
step is much shorter than the electrical period and the inertia is not tiny; no induction generator or doubly-fed machine yet.

---

## EV charging stations (distributed battery charging)

`openpe.ev` simulates a **distributed EV charging station** at four levels, all in the same program:

| Level | What | Where |
|---|---|---|
| **Converter design** | Ten converter topologies with design equations and loss estimates, averaged small-signal models, compensator design with loop margins, magnetics design, PR / SOGI / QUANT control blocks, and a converter wizard tab in the editor. See *Power-converter design*. | `converters.py`, `smallsignal.py`, `magnetics.py` |
| **Optoelectronics** | LED and laser diode with light output, droop, lumens and self-heating; photodiode and solar cell with a light input; optocoupler with CTR roll-off and bandwidth; design tools for LED strings and drivers, flicker, illuminance, optical link budgets and receiver noise. See *Optoelectronics*. | `optoelectronics.py`, `optics.py` |
| **Solar** | Single-diode PV module fitted to datasheet values, partial shading with bypass diodes, sun position and irradiance, cell temperature, inverter, daily and annual yield, tilt optimisation and tracking. The panel is a **circuit element** (`P`, `SolarPanel`) with an `MPPT` block (P&O, incremental conductance) for boost and buck converters. See *Solar power simulation*. | `pv.py`, `solar.py`, `devices.SolarPanel`, `control.MPPT` |
| **Battery** | Lithium-ion pack: open-circuit voltage against SOC, series resistance, C-rate and constant-voltage limits, taper above 80 %, hot and cold derating, heating. The same model is a **circuit element** (`Y` in a netlist, `Battery` in Python, *Battery pack* in the drag-and-drop editor) whose SOC is integrated from its current, with an `accel=` factor so an hours-long charge shows up in a millisecond switching simulation. | `ev/battery.py`, `elements.Battery` |
| **Charger** | Power stage and control loops of a DC fast charger (800 V bus, buck converter, CC-CV control) charging a pack: `circuits/ev_dc_fast_charger.net`. | `python -m openpe run circuits/ev_dc_fast_charger.net` |
| **Station** | Clusters of AC (7 / 11 / 22 kW) and DC (50 / 150 / 350 kW) outlets on feeders, each with optional solar and a stationary battery; seeded vehicle arrivals (city car, sedan, SUV, van, truck) with queueing and time-outs; smart-charging policies **fcfs, equal, urgency, tou**; peak shaving and tariff-aware storage; grid import limit and feeder ratings; charger, feeder and transformer losses; an energy balance that closes every step. | `evstations/*.evs` |
| **Distribution module** | The station as a power system, analysed with the standard tools (`openpe.power`): load flow through the day (bus voltages, feeder and transformer loading), fault levels, breaker and cable checks, arc flash at the LV bus, harmonic distortion from the active chargers, a one-line diagram, and a sized bill of materials. | `ev/distribution.py` |

Standard components in the catalog (`ev/components.py`): distribution transformers 100-2500 kVA with no-load and load losses, XLPE copper cables 16-300 mm2
with ampacity, resistance and reactance, MCCB / ACB frames with breaking capacity, busbars, and six charger types with efficiency curves, power factor
and harmonic spectra. Selection helpers pick the smallest standard size for a duty. The values are typical class values: replace them with datasheet data
for a real design.

```text
# evstations/downtown_hub.evs
station name="Downtown hub" hours=24 policy=urgency ess_mode=tou vehicles=150 dc_share=0.5 seed=3
grid kv=11 mva_sc=250 xr=8 limit_kw=450 kv_lv=0.4
transformer kva=1000                          # or kva=auto
tariff peak=0.32 shoulder=0.22 off=0.12 demand=10 sell=0.45 peak_hours=17-21 off_hours=0-6
cluster A feeder_m=100 cable_mm2=185
charger A type=DC150 count=2
charger A type=AC22 count=3
ess A kwh=300 kw=120 soc=0.5
cluster B feeder_m=150 cable_mm2=150
charger B type=DC50 count=2
charger B type=AC11 count=4
pv B kwp=100 cloud=0.15
fleet mix=city:0.30,sedan:0.35,suv:0.20,van:0.10,truck:0.05 shape=commuter park_hours=4
```

```bash
python -m openpe ev evstations/downtown_hub.evs --plot hub.png --sld hub_sld.png --psys hub.psys
python -m openpe ev evstations/depot_overnight.evs --compare            # all four policies on the same vehicles
python -m openpe power hub.psys                                         # the distribution system with every power-system study
python -m openpe gui evstations/downtown_hub.evs                        # Studio: results in the "Power / EV station" tab
```

```python
import openpe.ev as ev
case = ev.load_evs("evstations/highway_fast.evs")
text, out = ev.run_evs(case, policy="urgency")        # simulation + distribution study + bill of materials
res = out["result"]
print(res.summary()["peak import (kW)"], res.summary()["sessions meeting target (%)"])
ev.plot_dashboard(res, save="station.png")
```

The three bundled stations show different problems: a mixed **downtown hub** (storage and solar behind one transformer), a **highway fast stop**
(350 kW outlets on a weak 4 MVA connection, where the stationary battery serves peaks the import limit alone could not), and an overnight **van
depot** where the `tou` policy moves 288 kWh out of the evening peak into the cheap night hours, cutting the energy cost about 13 % with every van
still fully charged. `examples/20_ev_charging_station.py` runs all four levels.

**What it does not do:** solar and storage are AC-coupled (no shared DC bus); there is no vehicle-to-grid, no grid-side reactive-power control and no
on-site generation dispatch; arrivals follow a statistical day, not measured traffic (a CSV of real arrivals can be loaded with `fleet file=`); the
load flow is balanced, harmonic sources add arithmetically (a worst case) and the catalog values are typical rather than a manufacturer's; the
policies are rule-based, not an optimiser; charger communication (OCPP) and payment are not modelled.

### Station design and planning

`openpe.ev.planning` answers the questions before the simulation: *how many outlets, which chargers, what transformer, feeders and storage, what
will it cost, and how should it grow?*  A brief gives the demand (vehicles per day, the share that want a fast charger, the vehicle mix and arrival
pattern, how long parked vehicles stay), the **service targets** (vehicles lost in the queue, sessions reaching their target charge, waiting time,
transformer loading) and the **site limits** (grid import, number of outlets, budget). The design is then found in three steps:

1. **Queueing.** The busiest hour's arrival rate times the time a vehicle occupies an outlet is the offered load in erlangs; the Erlang-B formula gives
   the outlets for a blocking probability (10 erlangs at 1 % need 18, as the textbook table says). The time on a fast charger comes from the battery model,
   so a faster charger really shortens it.
2. **Simulation.** The station built from that start (outlets spread over clusters, feeders and transformer sized for the duty) is simulated for a day with
   several random vehicle sequences and improved one step at a time - another outlet of the kind that is short, a more powerful charger, a larger transformer,
   or stationary storage when a grid limit binds - then **trimmed** of the outlets the queueing estimate over-provided (vehicles wait up to 15-30 minutes
   rather than leaving at once). Sessions that the vehicle itself could not complete in its stay (an 11 kW car in a one-hour stop) are not blamed on the
   infrastructure, and the search says when a target cannot be reached.
3. **Cost.** Capital cost by item (transformer, grid connection, switchgear, cables and trenching, breakers, chargers installed, storage, solar, design
   and permits, contingency), running cost, and the day's energy economics, from a price list in `ev/costs.py` (typical planning figures: replace them with
   quotations or override them in the file with a `costs` line).

`plan_expansion` turns it into a roadmap: ten years of demand growth, either **staged** (add capacity when the targets need it) or **built for the final
year at once**, with net present value, internal rate of return, payback and the levelised cost of charging, and a warning for the years the site limits stop
the station keeping up. `sweep` and `compare_options` tabulate service and cost against the number of outlets, the demand, the grid limit, storage or
solar; the designed station exports to a `.evs` file you can tune and simulate.

```text
# evstations/design_retail_park.evs: no clusters or chargers, the search chooses them
station name="Retail park" vehicles=120 dc_share=0.55 policy=urgency seed=1
grid kv=11 mva_sc=200 xr=8
fleet mix=city:0.30,sedan:0.35,suv:0.20,van:0.10,truck:0.05 shape=retail park_hours=2 fast_target=0.8 park_target=0.65
design max_lost_pct=3 min_met_pct=85 max_wait_min=8        # service targets (dc_type=DC150 / ac_type= fix a charger)
site max_outlets=40 max_clusters=4                         # import_limit_kw= budget= pv_kwp= storage=none max_ess_kwh=
plan years=10 growth=0.10 discount=0.07
costs ess_eur_per_kwh=300                                  # any CostModel price
```

```bash
python -m openpe ev evstations/design_retail_park.evs --plot plan.png --export designed.evs
python -m openpe ev designed.evs --plot hub.png            # simulate the designed station like any other
python -m openpe gui evstations/design_highway_limited.evs # Studio: design, plan and the distribution study in one tab
```

For the retail park the search finds 4 x DC150 + 7 x AC11 in two clusters (about 457 thousand), the sweep shows the knee at four fast outlets (2.6 % lost,
against 13 % with two), and staging the build-out beats building for year ten on day one (net present value about 0.78 million against 0.43 million). The
highway brief shows the other regime: with only 400 kW of grid the design needs 700 kWh of storage, and over eight years of growth the plan reports the years
in which grid, storage and outlet limits stop the targets being met. These are planning-grade numbers for comparing options: demand is a statistical day,
prices are typical, and one transformer and a radial layout are assumed.

---

## Solar power simulation

Photovoltaics at three levels: the **module**, the **resource and yield**, and the **converter circuit** with maximum-power-point tracking.

**Module** (`openpe.pv`).  `PVModule.from_datasheet(voc, isc, vmp, imp, cells=60, ki=0.0005, kv=None)` fits the single-diode model (photocurrent,
saturation current, series and shunt resistance, ideality factor) so that the four datasheet points are reproduced exactly; the temperature and
irradiance dependence follows De Soto (`Iph` proportional to `G`, `I0` from the band gap, `Rsh` inversely with `G`).  `kv` sets the open-circuit
voltage temperature coefficient.  `iv_curve`, `mpp`, `scaled(series, parallel)` and `string_mpp([g per substring])` give I-V and P-V curves and
the **partial-shading** case: bypass diodes clamp each substring, the power curve gets several maxima and the global one is found.

**Resource and yield** (`openpe.solar`).  Sun position (NOAA equations), clear-sky global irradiance (Haurwitz) split into direct and diffuse (Erbs), a
seeded cloud series, plane-of-array irradiance (Hay-Davies, ground reflection) for a fixed tilt and azimuth or a single-axis tracker, cell
temperature (Faiman, from wind and irradiance), the temperature coefficient, soiling / mismatch / wiring / availability losses, an inverter with its
quadratic loss curve and clipping, and yearly degradation:

```python
from openpe.solar import PVSystem, optimize_tilt
site = PVSystem(kwp=10, lat=48.1, lon=11.6, tz=1, tilt=35, azimuth=180)
print(site.day(172, dt_min=10, sky=0.7).to_text())      # one day: energy, peak, performance ratio
print(site.year("temperate").to_text())                 # monthly energy, kWh/kWp, performance ratio, clipping
best_tilt, _, table = optimize_tilt(site)
```

Pass `module=` to use the exact single-diode power curve instead of the linear temperature coefficient.  The weather is statistical (a typical
year of days drawn around monthly clearness values for `sunny`, `temperate`, `cloudy`, `tropical`), good for comparing designs and
orientations, not for predicting one particular year.

**Circuit** (netlist `P`, block `MPPT`).  The PV array is an element solved inside the circuit with Newton iteration, so it can feed any converter:

```
P1  pv 0  voc=37.8 isc=8.9 vmp=30.5 imp=8.2 ns=60 series=2 parallel=1 g=1000 t=25      # g in W/m2, t = cell temperature (degC)
P2  pv 0  ... g=gsig t=20 noct=45         # irradiance from a control signal, ambient 20 degC with a NOCT cell model
.change 130m P1 g=600                     # a cloud
B5 MPPT duty vpv ipv algo=po step=0.01 ts=3m d0=0.35        # algo=po (perturb and observe) or inc (incremental conductance)
```

`P` probes: `I(P1)` (negative while generating, like every source), `power(P1)`, `irr(P1)`, `tcell(P1)`.  The tracker takes the averaged panel voltage
and current and returns the duty ratio of a boost or buck converter (`pol=-1`, the default, when more duty pulls the panel voltage down).

| File | What it shows |
|------|---------------|
| `circuits/pv_iv_curve.net` | `.dc` sweep of the terminal voltage: the I-V and P-V curve of a module |
| `circuits/pv_boost_mppt.net` | two modules, boost converter, P&O tracking within 1.5 % of the maximum, then re-tracking after the irradiance falls to 600 W/m2 |
| `circuits/pv_charge_controller.net` | four modules, MPPT buck converter, lithium-ion battery bus (incremental conductance) |
| `evstations/solar_carport.evs` | an EV station whose canopy uses the physical solar model: `pv B kwp=100 lat=41 lon=2 tz=1 tilt=20 day=80` |

**Command line.**

```bash
python -m openpe solar --lat 48 --kwp 10 --day 172 --sky 0.7 --plot day.png     # one day
python -m openpe solar --lat 48 --kwp 10 --annual --climate sunny --plot year.png
python -m openpe solar --lat 48 --optimize                                       # annual energy against tilt
python -m openpe solar --curves --voc 37.8 --isc 8.9 --vmp 30.5 --imp 8.2 --plot curves.png
```

**In the editor** the *Solar* category holds the PV module / array (irradiance and cell temperature as properties, with *Change irradiance at time*)
and an MPPT boost converter module (power stage, sensors, tracker and PWM in one part); the example *Solar PV with MPPT boost converter* loads
a complete circuit.

**What it does not do:** no shading from buildings or rows (only the substring shading you specify), no mismatch between modules beyond a loss
factor, no spectral or angle-of-incidence loss beyond the loss factors, no DC-coupled storage (the EV station adds solar AC-coupled), and the
MPPT algorithms are the two textbook ones (no global search for the multi-peak case).

## Solar plant study (weather, design, yield, economics, grid)

The solar tools above answer "what does the panel do in my converter?".  This layer answers the questions a design tool such as PVsyst, PV\*SOL or
HelioScope answers: *what will this plant produce, what does it cost, and what does it do to the grid?*

| Module | What it does |
|---|---|
| `openpe.weather` | Hourly weather: `read_epw` (EnergyPlus / TMY / PVGIS / Meteonorm exports), `read_csv` (PVGIS hourly, NSRDB-style or any csv with named columns; DNI and DHI derived from GHI when missing), `write_epw`, `synthetic` typical years for four climates, `synthetic_years` for the interannual spread, consistency checks (night irradiance, GHI closure) |
| `openpe.pvdb` | Module and inverter library (generic devices: 250 W polycrystalline ... 580 W TOPCon bifacial, 5 kW ... 3.15 MW), readers for PVsyst `.PAN` and `.OND` files, inverter loss curves fitted to the datasheet European and maximum efficiencies |
| `openpe.plant` | `PVPlant`: hourly simulation with transposition, horizon and row-to-row shading (linear, landscape or portrait with bypass substrings), incidence-angle loss, monthly soiling and snow, **bifacial rear gain**, single-diode power against irradiance and temperature, Faiman cell temperature calibrated to NOCT, LID, quality, mismatch, ohmic, inverter, clipping, transformer, availability; single-axis tracking |
| | the **loss tree** (every step from the horizontal irradiation to the grid), **P50 / P75 / P90 / P95 / P99** from the combined uncertainty (or the spread of several weather years), lifetime energy with degradation, a one-page **HTML report** with charts |
| `openpe.solarlayout` | `size_strings` (cold open-circuit voltage against the inverter and module limits, hot maximum-power voltage against the MPPT window), `design_array` (strings, inverters, DC/AC ratio, tracker balance, row pitch and ground coverage, land area, DC and AC cable sizes with voltage drop and parallel runs, fuse, bill of materials) |
| `openpe.solarfin` | Hourly load profiles, self-consumption and **battery dispatch**, tariffs (flat, time-of-use, export price or net metering, demand charge), **LCOE, NPV, IRR, simple and discounted payback**, incentives, degradation, inverter and battery replacement, CO2 avoided |
| `openpe.power.pvstudy` | **Hosting capacity** of a bus (voltage, loading, reverse flow limits) and an hour-by-hour load-flow study with a PV profile |
| `ps.add_pv(...)`, `.psys` `pv` line | PV plant as a power-system element: PQ injection in the load flow, a current-limited source in the short-circuit study (default 1.2 x rated current, no zero sequence), inverter harmonic spectrum, treated as a negative load in stability |

```python
from openpe import pvdb, weather, solarlayout, solarfin
w = weather.read_epw("Munich.epw")                       # or weather.synthetic(48.1, 11.6, 1, "temperate")
d = solarlayout.design_array(pvdb.module("550 W bifacial"), pvdb.inverter("100 kW"), kwp_target=500, dc_ac=1.2, t_min=-15, lat=w.lat)
r = d.plant(azimuth=180, horizon=[(90, 4), (180, 12), (270, 4)]).run(w)
print(r.to_text())                                       # yield, performance ratio, loss tree, P50 ... P99
r.to_html("report.html")
f = solarfin.analyze(r.hourly["p_grid"], solarfin.load_profile("commercial", 600_000),
                     solarfin.Capex(per_kwp=820, kwp=d.kwp, ac_kw=d.ac_kw), solarfin.Tariff(import_price=0.26, export_price=0.07))
print(f.to_text())
```

```bash
python -m openpe pv --library
python -m openpe pv --kwp 500 --lat 48.1 --lon 11.6 --finance --battery-kwh 100 --report report.html --plot losses.png
python -m openpe pv --weather Munich.epw --module "550 W bifacial" --inverter "100 kW" --kwp 500 --gcr 0.4 --horizon 90:4,180:12,270:4
python -m openpe pv --module vendor.PAN --inverter vendor.OND --weather pvgis_hourly.csv --lat 48.1 --lon 11.6
python -m openpe power powersystems/solar_feeder.psys                       # PV on a weak feeder: load flow, fault level, harmonics
```

**How it compares with the market tools.** The models are the textbook ones those tools use (Hay-Davies transposition, ASHRAE incidence modifier, the
single-diode module model, a quadratic inverter loss curve); no claim is made that results match a particular vendor to the percent.  Differences to
keep in mind: no spectral correction, no ray-traced bifacial rear side (a view-factor model with ground and structure shading), row-to-row shading by an
infinite-row model (no 3D scene or obstacle shading beyond a horizon profile), mismatch and soiling as loss factors, a statistical rather than measured
weather year unless you load a file, generic library devices unless you load `.PAN` / `.OND` files, no tax or debt model.  What it adds is
what those tools do not do: the converter, MPPT and control circuit simulated at switching level (netlist `P`, `MPPT`), PV inside the power-system
studies (short circuit, harmonics, stability), and the EV-charging station with solar and storage.

## Optoelectronics (LED, laser, photodiode, optocoupler, optical links, lighting)

**Circuit elements** (`openpe.optoelectronics`; netlist letters `O`, `Z`, `A`; drag-and-drop parts in the *Optoelectronics* palette category):

```
O1  a k color=white if=350m vf=3.05 eqe=0.55 droop=1.5 rth=15 cth=1m ta=25     # LED: colours red amber green blue white uv ir850 ir940 laser
O2  a k color=laser wl=650 ith=20m eta_s=0.6                                    # laser diode: no light below the threshold current
Z1  0 n light=10u wl=850 qe=0.8 cj=8p rsh=100meg                                # photodiode / solar cell; light = watts, a number or a control signal
A1  a k c e ctr=1.0 if=5m vsat=0.3 bw=50k                                       # optocoupler: LED a-k, phototransistor c-e, no electrical link
B2 PROBE popt popt(O1) gain=0.01                                                # an optical channel: 1 % of the LED's light reaches a photodiode (light=popt)
```

* **LED**: Shockley diode set from the forward voltage at the rated current (colour table or `vf=`); radiant power = external quantum efficiency
  x photon energy x current, with efficiency droop at high current and a loss with junction temperature; luminous flux from the eye's photopic
  response (or lumens per watt for phosphor white); junction temperature from the dissipated heat through `rth` and `cth` (the forward voltage
  falls 2 mV/K). Probes `popt`, `lumen`, `tj`, `eff` (wall-plug efficiency), `I`, `Vd`.
* **Laser diode**: threshold current and slope efficiency (L-I curve).
* **Photodiode**: photocurrent = responsivity (qe x wavelength / 1240, or `resp=`) x optical power x avalanche gain, in parallel with the diode, so the same part is a
  reverse-biased detector, a transimpedance-amplifier input or a solar cell. `.change 2m Z1 light=0.5m` steps the light.
* **Optocoupler**: current transfer ratio at the rated LED current, rolling off at low and high current, collector saturation below `vsat`, Early slope, dark current
  and an output bandwidth.

| File | What it shows |
|------|---------------|
| `circuits/led_driver_buck.net` | constant-current buck driver for three white power LEDs (350 mA, average-current-mode control) with thermal LED models |
| `circuits/led_pwm_dimming.net` | PWM dimming: light follows the duty ratio, the frequency sets the flicker |
| `circuits/optical_link_tia.net` | IR LED, 1 % optical coupling, photodiode, transimpedance amplifier, comparator: a data link in one simulation |

**Design tools** (`openpe.optics`, command `python -m openpe optics ...`):

| Command | What it gives |
|---|---|
| `optics led --color white --current 350m --tj 85 [--plot curves.png]` | forward voltage, optical power, lumens, efficacy and wall-plug efficiency at a junction temperature; Vf / flux / efficacy curves against current |
| `optics string --vs 24 --color white --current 350m --leds 40` | LEDs per string, number of strings, E24 ballast resistor, its loss |
| `optics driver --vs 24 --color white --current 350m` | constant-current buck driver: duty, inductor for the ripple, sense resistor |
| `optics flicker circuits/led_pwm_dimming.net --signal 'lumen(O1)'` | percent flicker, flicker index, frequency and the IEEE 1789-2015 assessment of a simulated light waveform |
| `optics lighting --flux 900 --grid 4x3 --height 2.5 --pitch 1.5 --plot map.png` | illuminance map of a luminaire array (generalised Lambertian), average, minimum, uniformity |
| `optics link --km 20 --rate 1e9` / `optics receiver` | fibre loss budget (coupling, attenuation, connectors, splices, margin), longest reach, receiver sensitivity for a bit-error rate from thermal, shot and avalanche noise |

In Python: `led_resistor`, `design_led_array`, `buck_led_driver`, `flicker_metrics`, `illuminance_map`, `led_grid`, `LinkBudget`, `free_space_power`, `Receiver`
(`noise_a`, `snr`, `q_factor`, `sensitivity`), `tia_design` (compensation capacitor and bandwidth), `opto_design` (resistors with CTR ageing margin),
`rise_time_budget`, `luminous_flux`. See `examples/25_optoelectronics.py`.

**Limits:** the LED model is a first-order behavioural model (one efficiency curve, no spectrum shift or colour point); the photodiode capacitance is a constant (not
voltage dependent) and there is no dark-current noise in the time-domain simulation (the noise analysis is in `Receiver`); the optocoupler has no isolation voltage or
leakage model; illuminance is for a horizontal work plane with downward Lambertian sources and no reflections.

## Power-converter design (topologies, small-signal models, compensators, magnetics)

OpenPE simulates converters at switching level; this layer adds the design work that comes before and around the simulation.  A specification goes in, a sized,
loop-compensated and runnable converter comes out:

```bash
python -m openpe converter boost --vin 12 --vout 24 --iout 2 --fsw 50k --rc 20m --control auto --magnetics --efficiency --bode loop.png --netlist boost.net --run
```

| Module | What it does |
|---|---|
| `openpe.converters` | `design(topology, vin, vout, iout, fsw, ...)` for **buck, boost, inverting buck-boost, SEPIC, Cuk, flyback, LLC half bridge, dual active bridge, single-phase and three-phase inverters**: duty ratio (with the diode drop and conduction losses), inductor and capacitor from the ripple targets, CCM / DCM check, switch and diode stress, loss breakdown and efficiency against load; `.netlist(control=...)` writes a runnable switching-level netlist, `.run()` simulates it |
| `openpe.smallsignal` | State-space **averaged models** (CCM, with inductor resistance and capacitor ESR) giving `Gvd`, `Gvg` and `Zout` for buck, boost, buck-boost, SEPIC, Cuk and flyback, the right-half-plane zero, `TF` algebra (series, feedback, poles, step response), loop `margins`, and **compensator design**: PI, type 2, type 3 (k-factor method) and a resonance-cancelling type 3c, with `auto_compensator` choosing the fastest design that keeps 60 degrees of phase margin and 6 dB of gain margin |
| `openpe.magnetics` | Area-product design of a gapped-ferrite **inductor**, **flyback transformer** and forward / bridge **transformer** from a generic core catalogue: turns, air gap with fringing, wire (litz-like strands past two skin depths), Dowell AC resistance, Steinmetz core loss, temperature rise; `spice_line()` gives the saturating-inductor line for the simulation |
| control blocks | `PR` (proportional-resonant, for AC regulation), `SOGI` (quadrature signal generator for single-phase PLLs), `QUANT` (digital PWM or ADC resolution), next to the existing `PI`, `TF`, `PWM`, `MPPT`, `PLL`, `SVPWM` |
| Editor: *Converter* tab | pick a topology and the specification, **Design** shows the sizing, compensator, margins, loop Bode plots and the inductor design, **Simulate** runs the generated netlist and shows the waveforms |

Closed loops use voltage-mode control with the duty ratio fed forward, so the compensator only trims: `control="auto"` designs it on the averaged model and the
netlist carries the resulting `PI` or `TF` block. The averaged models are checked against the switching simulation by small-signal injection (gain within about
1 dB). Two behaviours worth knowing: a simulated duty ratio is quantised to one step of the time grid, so the output resolution is `Gvd(0) / steps per cycle` (250 steps
per cycle are used in closed loop; raise `per=` for a high-gain boost), and the lightly damped LC resonance of a low-loss converter limits what a plain PI or type 3
can do, which is what type 3c (complex zeros on the resonance) is for.

```python
from openpe import converters as cv, smallsignal as ss, magnetics as mg
d = cv.design("boost", 12, 24, 2, 50e3, rc=0.02)
comp, margin = ss.auto_compensator(d.model.gvd, d.model.rhp_zero_hz / 5)        # type3c: crossover 625 Hz, phase margin 73 degrees
res = d.run("auto")                                                              # switching-level simulation of the generated netlist
ind = mg.design_inductor(d.parts["L"], d.stress["iL_peak"], d.stress["iL_rms"], 50e3)
print(ind.to_text(), ind.spice_line("L1", "in", "sw"))
```

Bundled netlists made this way: `circuits/converter_boost_closed_loop.net`, `converter_flyback_closed_loop.net`, `converter_sepic_closed_loop.net`, `converter_llc_halfbridge.net`,
`converter_dab.net`. See `examples/26_converter_design.py`.

**Limits:** continuous conduction only in the averaged models (no DCM or peak-current-mode models), ideal first-pass sizing of one operating point, the LLC design is
the first-harmonic approximation (fixed-frequency netlist, no frequency control loop), the DAB netlist is open loop, the inverters are open loop (modulation index from
the DC link), the core catalogue is generic, and EMI and component tolerances are not covered.

## Market comparison and the gaps this release closes

OpenPE was compared with the tools engineers actually use for power electronics and circuit work. The comparison is
based on public product information (vendor pages, manuals and reviews) and is a summary, not a benchmark: check each
vendor's current documentation before relying on a row.

| Capability | PSIM | PLECS | Simulink / Simscape | LTspice / PSpice | Simba | Typhoon HIL | **OpenPE** |
|---|---|---|---|---|---|---|---|
| Switching-converter transient, fast | yes | yes | yes | slow for large circuits | yes | real time | yes (cached MNA) |
| SPICE netlists, `.model`, `.step`, PULSE / PWL | partial | no | no | **yes** | no | no | **yes (new)** |
| Periodic steady-state (shooting) | no | **yes** | partial | no | no | no | **yes (new)** |
| Datasheet-table loss + thermal, device library | add-on | **yes** | yes | no | yes | no | **yes (new, generic parts)** |
| EMI / LISN / CISPR limits | partial | no | no | manual | no | no | **yes (new)** |
| Induction motor, PMSM, FOC / V/f drives | add-on | yes | yes | no | yes | yes | **yes (new)** |
| C code generation from the control schematic | SimCoder | PLECS Coder | Embedded Coder | no | yes | n/a | **yes (new, ANSI C)** |
| Small-signal / loop design, compensators | partial | yes | yes | AC only | yes | no | yes |
| Solar, EV, optoelectronics, power-system studies | separate | no | separate | no | no | no | built in |
| Cost | licence | licence | licence | free / licence | licence | hardware | free, open source |

Still behind the commercial tools: no hard real-time target (HIL works through a software-paced link or lock-step), no 3-D FEM magnetics
(a 2-D solver is included), no plant FMU export (controller FMUs only), and no vendor-signed device models (the built-in library holds *generic*
parts per technology class; vendor files are read from the user's own copy). Step sizes are fixed, with optional event location. The sections below describe the new pieces.

### SPICE compatibility

`PULSE(v1 v2 td tr tf pw per)`, `EXP(...)`, `PWL(t1 v1 t2 v2 ...)` sources; `.model NAME D|NPN|PNP|NMOS|PMOS(param=value ...)`
cards referenced from `D`, `Q` and `M` lines (a four-node SPICE `M` line with a bulk node works); `.include` / `.lib`
files; `.meas` as an alias of `.measure`; and parameter sweeps:

```
.param R1=100
.step param R1 list 100 1k 10k          ; or: .step param R1 100 1k 100
.tran 2u 2m
```

```python
nl = netlist.load("circuit.net")
runs = nl.run_steps()          # {100.0: Results, 1000.0: Results, ...}; several .step lines give a Cartesian product
```

### Periodic steady state

```python
from openpe.steady import steady_state
ss = steady_state(circuit, period=20e-6, dt=0.1e-6)
ss.results, ss.state, ss.converged       # one converged period and the periodic capacitor / inductor states
```

A shooting method with Anderson acceleration on the capacitor voltages and inductor currents. The buck converter above
needs 4 simulated periods instead of ~600, which is the same answer in 1/150 of the time. Circuits with stateful control
blocks (PI, filters ...) fall back to `mode="settle"` because controller states cannot be set from outside.

### Conducted EMI

```python
from openpe import emi
node = emi.add_lisn(circuit, supply="vsrc", eut="in")          # CISPR-16 50 uH / 50 ohm network
f, dbuv = emi.spectrum_dbuv(window.t, window[f"V({node})"])
print(emi.check(f, dbuv, cls="B"))                              # CISPR 32 class A/B, QP or average limit
L, C = emi.lc_filter(f_sw=100e3, attenuation_db=45, z0=2.0)    # first-guess differential-mode filter
```

The spectrum is an FFT estimate, which is a pre-compliance indication and not a quasi-peak receiver reading.

### Motors and drives

`InductionMotor` (netlist `U`) models a squirrel-cage machine with rotor-flux dynamics, so direct-on-line starting,
stall, load steps and inverter drives work; `induction_motor_params(power, vll, freq, poles)` gives nameplate-based
parameters. The PM machine now produces torque at standstill. `ABCtoDQ` / `DQtoABC` take an `offset`
(use `-pi/2` with the PM machine). Ready-made drives:

```python
from openpe import drives
c = drives.pmsm_foc(vdc=400, speed_ref=100.0, load=3.0)         # speed PI -> iq*, id* = 0, current PIs, SVPWM
c = drives.induction_vf(params=induction_motor_params(7.5e3), freq_ref=50.0)
res = c.simulate(dt=0.5e-6, t_end=0.2)                           # closed loops need ~200 steps per PWM period
```

The machine's `Te` probe follows the generator convention, so motoring torque is negative.

### Device library and loss tables

```python
from openpe import devicelib
dev = devicelib.get("SiC-1200V-40m")                            # or devicelib.Device(...) with your datasheet tables
print(devicelib.analyse(window, "Q1", dev, vdc=400, ta=60, rth_sink=0.3))
```

Conduction loss from the on-state curve, switching energy looked up at each commutation current and scaled with
voltage and temperature, and a Foster network with the electro-thermal loop closed (hot junction, higher Rds(on), more
loss). Parts: SiC MOSFET 650 V / 1.2 kV, GaN, Si MOSFET, IGBT, SiC and Si diodes. These are *generic* parts typical of
their technology, not a manufacturer's datasheet.

### C code generation

```python
from openpe import codegen
codegen.write("out", control_circuit, dt=50e-6, name="foc")      # foc.c / foc.h with foc_init() and foc_step()
```

Sensors become the input struct, duty cycles the output struct, and filters / PIs are the same Tustin and
anti-windup arithmetic as the simulation (the test compares them to 1e-12). Unsupported blocks raise an error instead
of producing wrong code.

### Discontinuous conduction models

```python
from openpe.smallsignal import dcm_model
m = dcm_model("boost", vin=12, vout=24, L=4e-6, C=100e-6, R=10.0, fsw=100e3)
print(m.to_text()); m.gvd, m.gvg            # single-pole control-to-output and line-to-output transfer functions
```

Buck, boost and buck-boost in DCM (reduced-order model). The duty ratio matches a simulation to better than 2 %. It
raises an error when the converter would be in CCM at that load, so you cannot design against the wrong model.

### Tolerance, sensitivity and worst-case analysis

```python
from openpe import tolerance as tol
spec = {"R1": 0.01, "C1": 0.2, "Vin": ("uniform", 0.05), "B3:kp": 0.05}      # name[:attribute] -> tolerance
metric = lambda res: res.last(0.5e-3).mean("V(out)")
mc = tol.monte_carlo(circuit, spec, metric, dict(dt=0.1e-6, t_end=4e-3), n=200, seed=1, workers=4, limits=(11.8, 12.2))
print(mc)                                            # mean, sigma, percentiles and yield
print(tol.sensitivity(circuit, spec, metric, sim))   # % of metric per % of parameter, ranked
print(tol.worst_case(circuit, spec, metric, sim))    # extreme corners (assumes a monotonic metric)
```

Runs are reproducible with `seed`, parallel with `workers`, and parts can share a draw with `groups=[("R1", "R2")]`.

### Grid-connected inverter

`openpe.gridtie.single_phase_inverter(p_ref=2000, q_ref=500, lcl=False, zg=0)` builds a full-bridge inverter with a
PR current regulator, SOGI synchronisation and grid-voltage feed-forward. It tracks the real and reactive power
commands to a few percent with under 1 % current THD in the test (including an LCL filter and a weak grid with
`zg=2e-3`); `gridtie.injected_power(res)` returns P and Q. Change the commands at run time with `c.at(t, "p_cmd", 1000)`.

### Reliability

`openpe.reliability`: electrolytic-capacitor life (10-degree rule with ripple self-heating), Bayerer power-cycling life
and Miner's-rule mission damage, and parts-count MTBF with an Arrhenius temperature factor. They are first-order
design-review models, not supplier lifetime data.

### HTML reports

`openpe.report.circuit_report(circuit, res, signals=[...], measures={...}, loss=..., emi_result=...)` writes a single
self-contained HTML file (embedded plots, tables, component list); use `Report` for custom layouts.

### Cross-simulator validation against ngspice

```
python -m openpe validate --ngspice        # needs ngspice on PATH (apt install ngspice); runs in CI
```

Fourteen circuits (RC and RLC transients, a diode peak rectifier, BJT bias with and without the Early effect, a level-1 MOSFET, AC
responses, coupled inductors, a three-phase diode bridge, and a buck converter in CCM and DCM) are described twice, as an OpenPE circuit and as an
ngspice netlist, simulated in both and compared: waveforms by normalised RMS difference, operating points by relative error, switching
converters by cycle averages and ripple. All agree: the linear and device-level cases to 1e-5 or better, the switching converters to
0.3 - 0.9 % on voltage and current. That shows the two solvers solve the same equations, not that either is right; the closed-form
suite below covers the second question. ngspice runs as a separate process on files written for it, and nothing of it is bundled.
Not covered: models where the two tools differ by definition (junction capacitance details, temperature, op-amp macro-models), 
and PLECS or LTspice, which are licensed and cannot be run here.

### Validation against closed-form references

```
python -m openpe validate        # 17 cases, exit status 1 if any is out of tolerance
```

Time constants, damping, rectifier averages (half-wave, bridge, three-phase), CCM buck / boost / buck-boost ratios,
filter corners, resonance, a Shockley diode bias point, transformer ratio, loss balance, thermal impedance, DC-motor
speed and a load-flow check, each against its textbook value (all within 3 %, most within 0.1 %). This checks the solver
against mathematics, not against another simulator: cross-check against LTspice or PLECS for sign-off.
`openpe.validation.run()` returns the rows for your own reports.

### Noise analysis

```python
n = circuit.noise("out", np.logspace(1, 7, 200), source="V1")      # or  .noise V(out) dec 20 10 10meg source=V1
n.onoise, n.inoise, n.rms(), n.contrib, n.dominant(1e3)
```

Thermal noise of resistors and shot noise of PN diodes through the AC small-signal matrix; an RC network returns the
textbook kT/C. BJT, MOSFET, op-amp and flicker noise are not modelled.

### Contingency analysis and voltage stability

```python
from openpe.power import contingency, pv_curve
print(contingency(ps).to_text())      # N-1: every branch / generator / utility out, voltage and loading violations, islands
print(pv_curve(ps, step=0.1).to_text())   # nose point, margin to collapse, weakest bus
```

Also in `.psys` files as `analysis contingency` and `analysis pvcurve`.

### Adaptive time stepping and event location

```python
res = circuit.simulate(dt=1e-6, t_end=12e-3, adaptive=True)      # netlist:  .tran 1u 12m adaptive=1
```

With `adaptive=True` every nominal step is split at the exact instants where a PWM carrier crosses its modulation
input (for PWM blocks that drive a switch directly) and where a diode or thyristor current crosses zero (found by
bisection to 0.25 % of the step). Output is still recorded on the uniform grid, so FFT, THD and EMI tools keep
working. A buck converter at 2 us steps (5 steps per switching period) reproduces the 25 ns reference output within
0.1 V, where the fixed grid is off by more than 0.5 V; a discontinuous-conduction buck at 0.5 us lands within 1 %
of the 10 ns reference where the fixed grid returns 9.7 V against 12.1 V. Costs extra matrix factorisations per
switching event; off by default, and with it off the results are bit-identical to before. PWM edges hidden behind a
`DEADTIME` or logic block stay on the step grid.

### Peak-current-mode control

```python
from openpe.smallsignal import peak_current_model
m = peak_current_model("buck", vin=24, vout=10, L=47e-6, C=100e-6, R=5.0, fsw=100e3, ri=0.5, se=2e4)
print(m.to_text()); m.gvc, m.gvg          # control-to-output and line-to-output transfer functions
```

Buck, boost and buck-boost in CCM. The `PeakCurrentMode` block (netlist `B1 PCM gate il vc fclk=100k ri=0.5 se=2e4`) is the
matching clock / comparator / ramp modulator for switch-level simulation. The model linearises the current-source
behaviour of the inductor (DC gain, output pole, line gain), adds the right-half-plane zero of the boost and buck-boost and the ESR
zero, and applies the Ridley sampled-data double pole at fsw/2; it reports when the duty is above 50 % without enough
ramp (subharmonic instability). Checked against simulation: buck DC gain within 1 %, boost within 3 %, and the buck's
step-response time constant within 5 % (0.2 % in the test run). The sampled-data double pole and the RHP-zero frequency are
from the literature and are not verified by simulation here.

### Behavioural sources and SPICE model libraries (clean-room, no vendor content)

```
.param gain=3 k={gain*2}
.func sq(x) {x*x}
B1 out 0 V=k*V(in)+0.1*sq(V(in))             ; also  I=...,  E1 y 0 value={...},  G1 z 0 value={...}
.lib parts.lib DIODES                         ; sections  .lib NAME ... .endl  and plain .include files
```

Expressions support `V(n)`, `V(a,b)`, `I(element)`, `time`, `.param` names, `.func` functions, `limit`, `if`, `u`, `uramp`, `pwr`, `^`, SPICE
suffixes and `{...}` arithmetic anywhere in a line. They are parsed into a restricted syntax tree (no Python beyond arithmetic can
run) and linearised by Newton iteration. Subcircuits accept `PARAMS:`; vendor-style directives that OpenPE does not use
(`.options`, `.temp`, `.save`, `.probe`, `.global` ...) and `.model` types it has no device for are skipped with a warning
instead of an error.

**Licensing.** All of this is original code written from the public SPICE syntax conventions. OpenPE ships no manufacturer model, library
or netlist and copies nothing from any simulator's source. Vendor models (MOSFET, IGBT, op-amp ...) are the vendors' copyright: download
them from the manufacturer under their terms and load them with `.lib` / `.include`; OpenPE only reads the file you point it at. Models that use
unsupported devices or encrypted content cannot be read and are skipped with a warning.

### Unbalanced load flow and optimal power flow

```python
from openpe.power import unbalanced_load_flow, opf
ps.add_load("LD", "B", 4.0, pf=0.9, phases=(0.6, 0.3, 0.1))       # share of the load on phases a, b, c
r = unbalanced_load_flow(ps); r.vuf("B"), r.zero_sequence_pct("B"), r.voltages["B"], r.current_ka("L1")
r = opf(ps, costs={"G1": (0, 20, 0.02), "G2": (0, 35, 0.01), "U": (0, 60, 0)}, method="dc")   # or "ac"
r.dispatch, r.cost, r.lmp, r.flows, r.binding
```

`unbalanced_load_flow` solves in phase coordinates (3x3 branch matrices from the sequence impedances, per-phase constant-power
loads) and equals the positive-sequence load flow for balanced data to 1e-6 pu. It does not model transformer winding
connections, phase shifts, single-phase laterals or neutral return (see the module docstring).
`opf` is a least-cost dispatch with branch limits, solved by an ADMM quadratic-programme solver written for the project; it returns
locational marginal prices from the multipliers, and the unit marginal costs equal the LMP at their buses in the tests.
`method="ac"` is a DC optimum plus AC loss compensation and a voltage / loading check, **not** a full AC-OPF (no voltage or reactive-power
optimisation). Both are available in `.psys` files (`analysis unbalanced`, `analysis opf method=ac`).

### Hardware-in-the-loop and software-in-the-loop (`openpe.hil`)

```python
plant = pe.Circuit(...)                   # power stage; the controller's outputs enter through  pe.External("duty")  blocks
ctl = pe.Circuit(...)                     # the control schematic (sensor blocks = inputs)
cc = hil.CController.from_circuit(ctl, dt, outputs=["duty"])        # generated C, compiled with gcc, called through ctypes (SIL)
res = hil.HILRunner(plant, dt, sensors=["V(out)"], actuators=["duty"], controller=cc, adaptive=True).run(8e-3)

# the same loop against a board: swap the controller for a link
dev = hil.LinkController(hil.UDPLink("192.168.1.50", 9000))          # or hil.SerialLink("/dev/ttyUSB0", 921600)  (needs pyserial)
hil.HILRunner(plant, dt, ["V(out)"], ["duty"], dev).run(1.0, realtime=True)     # paced on the wall clock; res.meta["hil"] counts overruns
```

Software mode (a Python function or the compiled generated C) and hardware mode (frames over UDP or serial) share one code path, and
the plant sees the controller's output with the same one-step delay as any control block. In the tests the compiled-C
controller reproduces the in-circuit blocks' waveform to 1e-6, and the UDP path is exercised end to end against `hil.UDPDevice`,
an emulated target (also the template for firmware: frame = `0xA55A | seq | n | n x float32 | CRC-16`).
**Not verified:** a physical board or serial adapter, and hard real-time behaviour: a general-purpose OS loop shows about a millisecond of
jitter, so use `realtime=False` (lock-step) for small steps and `realtime=True` only for slow plants or as a pacing aid.

### FMI 2.0 Co-Simulation export and import (`openpe.fmu`)

```python
fmu.export_fmu(ctl, dt=50e-6, path="buck_ctl.fmu", name="BuckCtl", outputs=["duty"])    # PLECS / Simulink / FMPy / Dymola ...
plant.add(pe.VoltageSensor("vo", "out"), fmu.FMUBlock(["duty"], ["vo"], "buck_ctl.fmu"))     # run any CS FMU as a control block
```

The export compiles the generated controller plus a hand-written FMI 2.0 interface for the platform you are on and ships the C sources, so
other platforms can be rebuilt (`gcc -shared -fPIC -I. *.c -lm`). Round trip tested: the FMU matches the Python blocks to 1e-12 in lock step.
**Not provided:** exporting a *plant* as an FMU (it would have to embed the Python runtime), Model Exchange and FMI 3.0.
Run an exported file through your tool chain's FMI compliance checker before relying on it.

### 2-D magnetic field solver (`openpe.fem`)

```python
g = fem.ee_core_inductor(center_leg=0.02, window_w=0.02, window_h=0.03, yoke=0.01, gap=4e-3, depth=0.02, turns=40, mu_r=2000, n=(240, 180))
sol = g.solve(current=2.0)                       # solver="cg" (numpy only) | "scipy" (sparse direct, faster) | "auto"
sol.inductance, sol.b_max("core"), sol.flux_linkage(); sol.to_vtk("field.vtk"); sol.plot("field.png")
```

A planar finite-volume magnetostatic solver with materials by rectangle, constant permeability or a B-H curve (Picard iteration),
windings by turns and current, and fringing included. The gapped EE core lands 1.6x above the textbook no-fringing formula, as
the fringing factor predicts, converges within 8 % between grids, and a closed ring is within 25 % of the mean-path formula. It is a 2-D
estimate: no eddy currents, no 3-D leakage, no losses (see `magnetics.py` for those), and uniform grid cells, so keep the gap at least 3 cells wide
(a warning tells you). It is **not** a replacement for a 3-D FEM package; the VTK export lets you inspect the field in ParaView.

### Performance

`python -m openpe bench` times five reference workloads. Measured on the development container (steps per second, higher is better):

| workload | before | now | speed-up |
|---|---|---|---|
| closed-loop buck (small matrix, control-dominated) | 63 000 | 59 000 | none (about 6 % slower from the extra bookkeeping) |
| RC / RL ladder, 200 nodes | 1 600 | 6 300 | 3.9x |
| RC / RL ladder, 600 nodes | 400 | 2 200 | 5.4x |
| RC / RL ladder, 1 500 nodes | 76 | 330 | 4.4x |

What changed: identical resistors, capacitors and inductors are handled by vectorised **banks** (`openpe/banks.py`), so right-hand-side
stamping, state updates and probe collection are a few numpy calls instead of one Python call per element (automatic from 8 elements of a type;
results equal the per-element path to 1e-12, tested), and circuits with 100 or more unknowns use a **sparse LU** (SciPy, optional) instead of an
explicit dense inverse (agreement 1e-9, tested). `Simulator(..., banks=False, sparse_min=10**9)` switches both off for comparison.
Small circuits did not get faster: their time is control-block and switch-state work in Python, which only compiled kernels or a different
architecture would improve. Other levers: `adaptive=True` (accurate at 5-20 steps per switching period instead of 250), `record_every`,
and `workers=` in the Monte-Carlo tools.

## Feature overview

| PSIM-style feature | OpenPE implementation |
|---|---|
| **Ideal switch models** | `Switch` (MOSFET/IGBT, optional body diode), `Diode` (optional Vf), `Thyristor` (latching SCR). Piecewise-linear on/off resistances, with automatic diode/thyristor state iteration. |
| **Fast fixed-step solver** | MNA with trapezoidal (default) or backward-Euler companion models. Each switch-state combination's matrix is inverted **once and cached**, so a converter that cycles through a few topologies costs one matrix-vector product per step. |
| **Clean switching transients** | When the topology changes, that step is recomputed with backward Euler. This suppresses the trapezoidal rule's numerical ringing. Steps with no consistent switch state (zero crossing inside the step) are resolved automatically. |
| **Separate power and control circuits** | Control blocks run once per step after the power solve (one-step delay, as in PSIM). Algebraic loops are detected and reported. |
| **Sensors** | `VoltageSensor`, `CurrentSensor`, `ProbeSensor` (any quantity, e.g. `speed(M1)`). Signal-controlled sources (`V(..., signal="x")`) take control signals back into the power circuit. |
| **Control library** | Constant, sine, triangle/sawtooth carriers, square, step, ramp, gain, sum, product, divide, abs, limiter, rate limiter, comparator (with hysteresis), logic gates, **PWM**, **dead time**, integrator, **PI / PID** with anti-windup, **transfer function** (Tustin), low-pass, unit delay, moving average, RMS meter, abc↔dq transforms, PLL. |
| **C block** | `PythonBlock(outputs, inputs, fn, state)` runs arbitrary user code with persistent state, for example a complete digital controller. `Function` covers simple algebraic expressions. |
| **Digital control** | `SampleHold` (ZOH/ADC sampling, synchronous sampling), unit delay, computation-delay modelling inside a `PythonBlock`. |
| **Magnetics** | `IdealTransformer`, `Transformer` (magnetising + leakage inductance, winding resistance), `CoupledInductors` (any coupling k). |
| **Motor drive module** | `DCMotor`, fully electro-mechanical (current *and* speed are solver unknowns). Load torque can be a constant, a function `f(t, w)` or a control signal. Probes: `I`, `speed`, `rpm`, `Te`. |
| **Sources** | DC, sine, square, step, piecewise-linear, any `f(t)`, balanced `ThreePhaseSource`, current sources. |
| **SIMVIEW-like post-processing** | `mean`, `rms`, `min/max`, `ripple`, `fft`, `harmonic`, `thd`, `power` per element, `efficiency`, `power_factor`, differential voltages `V(a,b)`, time windows, multi-panel plots, spectrum plots, CSV export. |
| **Parameter sweep** | `parameter_sweep(build, {"L": [...], "fsw": [...]}, ...)`: Cartesian sweeps, optional multiprocessing, table output. |
| **AC sweep** | `ac_sweep(...)`: frequency response by **small-signal injection into the switching circuit**, so no averaged model is needed. `plot_bode`, `tf_response` for comparison. |
| **Netlist + CLI** | SPICE-like text netlists with control blocks, `.param`, `.tran`, `.plot`, `.measure`, `.window`. `python -m openpe run file.net --plot out.png --csv out.csv`. |
| **Subcircuits** | `Circuit.subcircuit(prefix, other, port_map)` reuses any circuit as a block. |

| SPICE-class feature | OpenPE implementation |
|---|---|
| **DC operating point (`.op`)** | `circuit.op()`: capacitors open, inductors short. Newton-Raphson with SPICE junction limiting, falling back to source stepping. Prints a bias table with node voltages, branch currents and device data (Vbe, Vce, gm, region...). |
| **DC sweep (`.dc`)** | `circuit.dc("V1", values)` for I-V curves, transfer curves and line regulation. Each point starts from the previous solution. |
| **AC small-signal (`.ac`)** | `circuit.ac(freqs)`: complex MNA linearised at the operating point. `ACResult` gives `mag_db`, `phase_deg`, `transfer(out, ref)`, `peak`, `bandwidth`, `corners` (−3 dB low/high) and Bode plots. Sources take `ac=` magnitude and `ac_phase=`. |
| **Transient from the bias point** | `simulate(..., initial="op")` starts from the DC solution (SPICE default). `initial="ic"` (the default here) starts from the element initial conditions. |
| **Nonlinear semiconductors** | `PNDiode` (Shockley: Is, n, series rs, junction cj, Zener breakdown bv/ibv), `Zener`, `BJT` (Ebers-Moll transport model, NPN/PNP, βF/βR, Early voltage, cje/cjc), `MOSFET` (level-1 square law, NMOS/PMOS, λ, symmetric source/drain, cgs/cgd). |
| **Controlled sources** | `VCVS` (E), `VCCS` (G), `CCCS` (F), `CCVS` (H). F and H are controlled by any branch current: voltage source, inductor, E or H source. |
| **Op-amp** | `OpAmp`: open-loop gain, single-pole gain-bandwidth product, output resistance, smooth rail saturation. |
| **Monte Carlo** | `monte_carlo(run, nominal, tolerances, n, distribution="uniform"|"gauss")` wraps any analysis. `MonteCarloResult` gives statistics, `yield_` against spec limits and histograms. |
| **Robust convergence** | Newton with junction limiting, FET step limiting, op-amp output limiting, round-off limit-cycle detection, automatic time-step subdivision when Newton fails, and source stepping for the operating point. |

---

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

   You can also right-click any single file in `examples/`, or run `openpe/__main__.py` or `openpe/server.py` directly.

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

## Measurement instruments

`openpe.instruments` adds a bench of virtual meters and output devices, declared in the netlist with `.meter`
and read after the run over the `.window` (or the whole record).  Each reading is printed by the command line and
the Studio **Meters** tab, and returned by the editor API (`meters`).

| Instrument | Line | Reports |
|---|---|---|
| Voltmeter / ammeter | `.meter voltmeter VM V(out) [ac]` | true RMS (`ac`: AC component only), mean, peak, min, max |
| Wattmeter | `.meter wattmeter WM V(out) I(R1)` | P, Q (magnitude), S, power factor |
| Power analyser | `.meter analyzer PA V(out) I(R1) f0=50 [cycles=1]` | Vrms, Irms, P, Q, S, PF, crest factors, frequency, THD of V and I |
| Oscilloscope | `.meter scope SC V(out) [trigger=0 slope=rise]` | peak-to-peak, mean, min, max, frequency, period, crossings |
| Spectrum analyser | `.meter spectrum SA V(out) f0=50 [h=25]` | fundamental, each harmonic in % of fundamental, THD, dominant harmonic |
| Energy meter | `.meter energy EN Rload` | mean power, energy in J and Wh over the window |
| Logic indicator | `.meter indicator LED g threshold=0.5 [hyst=0.1]` | ON/OFF, duty cycle, transitions |
| Bar gauge | `.meter gauge G1 V(out) min=0 max=12` | value (final 5 % of the record) and percentage of the scale |
| Data logger | `.meter logger LG V(out) I(L1) file=out.csv [decimate=10]` | writes the samples to CSV |

```text
.meter voltmeter VM V(out)
.meter wattmeter WM V(out) I(Rload)
.meter analyzer  PA V(out) I(Rload) f0=25k
.meter indicator LED g threshold=0.5
```

```python
import openpe.instruments as I
bench, warnings = I.read_all(res.last(2e-3), nl.meters)     # res from nl.run()
print(I.report(bench))
vm = I.read(res, "voltmeter VM V(out)")
print(vm["rms"], vm["mean"])
```

A bad declaration is reported as a warning and does not stop the other instruments.  `circuits/instrumented_buck.net`
has a full bench; `examples/19_measurement_instruments.py` plots it.  The readings are checked against analytic
signals in `tests/test_instruments.py`.

## Netlist format

```text
* comment
.param vin=48 fsw=50k
Vin   in  0   DC {vin}            ; V/I: [DC v] [AC mag [ph]] [SIN(off amp f [ph]) | SQUARE v1 v2 f [duty] | STEP t v0 v1 | SIGNAL sig [gain]]
S1    in  sw  gate                ; switch: n1 n2 gate_signal [ron= roff= body_diode=1]
D1    0   sw                      ; diode: anode cathode [vf= ron= roff=]
Q1    a   k   g1                  ; thyristor
L1    sw  out 100u  ic=0
L2    a   b   1m    isat=2 lsat=100u   ; saturable inductor
C1    out 0   220u  ic=0
T1    p1 p2 s1 s2 2 lm=200u llk=2u    ; transformer, n = Np/Ns
K1    a b c d 1m 4m 0.99              ; coupled inductors L1 L2 k
M1    a 0 ra=1 la=5m ke=0.5 j=0.01 tload=tl   ; DC motor
G1    a b c 0 400 50                  ; 3-phase source, VLL rms, f
W1    a b c 0 f1 f2 vll=400 f=50 p=2 xs=1.2 ra=0.1 j=4 if=2 rf=10 lf=1 tm=tmech   ; synchronous generator (psi= for permanent magnets)
N1    a b f1 f2 vr=230 rpm=1500 if=1 ra=0.5 la=5m rf=230 lf=5 j=1 res=0.03 tm=0   ; DC generator (separate / shunt / series by wiring)
Y1    bat 0 cells=96 ah=60 soc=0.5 accel=2.4e5   ; lithium-ion battery pack: EMF(SOC) behind R, SOC probe soc(Y1)
O1    b 0 color=white if=350m rth=15 cth=1m                  ; LED / laser diode (light output, lumens, junction temperature probes)
Z1    0 n light=10u wl=850                                    ; photodiode / solar cell (light in watts, or a control signal)
A1    a k c e ctr=1.0 if=5m bw=50k                            ; optocoupler: LED a-k, phototransistor c-e
P1    pv 0 voc=37.8 isc=8.9 vmp=30.5 imp=8.2 ns=60 series=2 g=1000 t=25   ; PV panel/array (g W/m2, t degC; g and t may be a control signal; noct=45 makes t the ambient)
B5 MPPT duty vpv ipv algo=po step=0.01 ts=3m d0=0.35               ; maximum-power-point tracker (algo=po|inc) for a PV converter
* analog devices
D2    a k is=1e-14 n=1.8 rs=0.1 bv=5.6    ; Shockley diode (any of is/n/rs/bv/cj selects it)
Q2    c b e NPN is=1e-14 bf=150 vaf=100   ; BJT (NPN|PNP)
M2    d g s NMOS vto=1 kp=1m lambda=0.02  ; MOSFET (NMOS|PMOS)
E1    o 0 a b 10                          ; VCVS      G2 o 0 a b 1m   ; VCCS (5 fields)
F1    o 0 Vsense 2                        ; CCCS      H1 o 0 Vsense 1k ; CCVS
XU1   OPAMP inp inn out gain=200k gbw=1meg vmax=15 vmin=-15
* control blocks:  B<id> TYPE outputs... inputs... key=value
B1 VSENSOR  vo out 0
B2 ISENSOR  il L1
B3 SUM      err vref vo signs=+-
B4 PI       d err kp=0.05 ki=200 lo=0 hi=0.95
B5 PWM      gate d freq={fsw}
B6 TF       y u num=1 den=1e-3,1
.tran 0.2u 8m [method=trap|be] [start=t] [every=n] [init=ic|op]
.op                                ; DC operating point
.dc V1 0 5 0.01                    ; DC sweep: source start stop step
.ac dec 20 10 1meg                 ; AC analysis: dec|oct|lin points fstart fstop
.window 1m                         ; measurements over the last 1 ms
.subckt NAME ports... [p=default]  ...  .ends   ; sub-circuit;  X<name> nodes... NAME [p=value]
.losses in=Vin out=Rload           ; loss and efficiency report (devices=S1,D1 to restrict)
.change 4m Rload 3                 ; change a value at a time: .change time target value
.change 0.3 M1 tload=4             ;   or  key=value
.plot V(out),vref I(L1)            ; comma = overlay in one panel
.measure mean V(out)               ; mean | rms | max | min | pp | thd sig f0 [cycles]
.end
```

## Conventions

* Ground is node `0` (aliases `gnd`, `GND`, `ground`).
* Element current `I(X)` flows from the element's first node to its second
  *through the element* (passive sign convention). `power(X) > 0` means
  absorbed, so a source delivering power reads negative.
* Recorded automatically: every node voltage `V(n)`, every element current,
  every control signal, plus element extras such as `speed(M1)` or `Is(T1)`.
  Differential voltages: `res["V(a,b)"]`. Voltage across an element:
  `res["VE(R1)"]`.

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

## Accuracy notes and limitations

* **PWM resolution is `dt · fsw`**, as in any fixed-step simulator. Use at
  least 100–200 steps per switching period. If an exact duty cycle such as
  0.25 matters, avoid a step size that puts the switching edge exactly on
  a sample.
* Backward-Euler damping at switching instants adds a small numerical loss
  in reactive elements. It is proportional to `dt` and only visible in
  precise efficiency studies; use a smaller `dt` for those.
* Switches are ideal: conduction loss comes from `ron`/`vf`, and switching loss is a post-processed estimate
  from the `eon`/`eoff`/`erec` energies (it is not fed back into the circuit). Thermal analysis is a one-way
  Foster model driven by the device power, with no thermal feedback into `ron`.
* Only DC machines are included. AC machines can be built from the
  provided dq transforms, sources and `PythonBlock`.
* Semiconductor models are textbook-level: Shockley, Ebers-Moll and
  MOSFET level 1, with linear junction capacitances. There is no
  Gummel-Poon, BSIM or temperature sweep, and no noise or pole-zero
  analysis.
* A DC operating point does not exist when a voltage source is shorted at
  DC by an inductor or a transformer winding. Start such circuits (mains
  transformers) from initial conditions instead (`initial="ic"`).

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

## License

MIT
