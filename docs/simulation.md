# Circuit simulation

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

### Noise analysis

```python
n = circuit.noise("out", np.logspace(1, 7, 200), source="V1")      # or  .noise V(out) dec 20 10 10meg source=V1
n.onoise, n.inoise, n.rms(), n.contrib, n.dominant(1e3)
```

Thermal noise of resistors and shot noise of PN diodes through the AC small-signal matrix; an RC network returns the
textbook kT/C. BJT shot noise and MOSFET channel thermal noise are included, plus 1/f flicker noise when a device sets `kf` (and `af`). The op-amp has input voltage noise `en` and input current noise `i_n` (each can have a 1/f corner, `fce` and `fci`): `XU1 OPAMP p n out gain=1e6 gbw=10meg en=8n i_n=0.5p fce=200`. The voltage noise acts on the first gain stage, so a closed loop shapes it by the noise gain and the bandwidth; the current noise flows into both inputs and shows up as `i_n` times the source resistance. Contributions are reported as `U1.en`, `U1.in+`, `U1.in-`.

### Transfer function, poles and zeros, sensitivity, Fourier

```python
circuit.tf("out", source="V1")      # DC gain, input and output resistance           netlist: .tf V(out) V1
pz = circuit.pz("out", source="V1") # poles / zeros in rad/s, stability, DC gain      netlist: .pz V(out) V1
circuit.sens("out")                 # dV(out)/dp for every resistor and source        netlist: .sens V(out)
dc, rows, thd = res.fourier("V(out)", 1e3, n_harmonics=9)                              # netlist: .four 1k V(out) 9
```

The small-signal model `(G + sC)x = bu` is built from every element's AC stamp at the operating point (nonlinear devices contribute their
conductances and capacitances); poles and zeros are the finite roots of `det(G + sC)` and of the input/output-augmented system, found with a shifted
eigenproblem that tolerates a singular `C`. Circuits whose elements are not rational in `s` (delays) are rejected. Sensitivity perturbs each value by 1 %
(central differences), so it works for nonlinear circuits as well. The Fourier table gives amplitude, normalised amplitude and phase per harmonic and the THD.

### Loop gain and stability margins

```python
lg = circuit.loop_gain("VZ", np.logspace(1, 7, 300))        # netlist: .stab VZ dec 20 10 10meg
lg.crossover(), lg.phase_margin(), lg.gain_margin(), lg.mag_db, lg.phase_deg
```

Insert a zero-volt source `VZ` in the feedback loop, `+` node on the side that enters the forward path (`VZ q p`: q drives the loop, the signal returns at p). The analysis runs a series
voltage injection and a shunt current injection and combines them with Middlebrook's formula, so the result is exact even when the impedances on the two sides of the break are very different
(a single voltage injection is not: the test suite shows it off by 15 % at low frequency and compares the two-injection result with Bode's return ratio to 1e-6). Use `reverse=True` if the source is written the other way round.
T is positive at low frequency for negative feedback; the phase margin is 180 degrees plus the phase of T at the first unity-gain crossing.

### Diode charge storage: reverse recovery and varactors

A `.model D(...)` diode (and `PNDiode`) accepts the SPICE charge parameters `TT` (transit time), `CJO`, `VJ`, `M` and `FC`:

```
.model DM D(IS=1e-14 N=1 TT=200n CJO=3p VJ=0.8 M=0.4 FC=0.5)
```

`TT` stores a diffusion charge `tt * Id` that must be removed before the diode blocks, which gives the storage time `ts = tt ln(1 + If / Ir)` and the reverse-recovery current spike of real rectifiers
(the `I(D)` probe is the terminal current including it); `CJO` is the voltage-dependent depletion capacitance `cjo / (1 - v/vj)^m`, linearised above `fc * vj`. Both use a backward-Euler companion
model and enter the AC small-signal admittance (`tt g + C(v)`). Before this, `CJO` in a diode `.model` was read as a fixed capacitance; BJT and MOSFET models still map it to one.

### More control blocks: PLL, min / max, latch, dead band

```
B4 PLL3 th f vd a b c f0=50 vn=325 [kp= ki=]      # three-phase SRF PLL: angle (rad), frequency (Hz), d-axis voltage; at lock th is the phase angle of a (a = V cos th)
B2 PLL  th f v f0=50                              # single-phase PLL (quadrature detector with a half-cycle average)
B5 MAX  y a b c   /   B6 MIN y a b                # largest / smallest of any number of inputs
B7 SR   q set reset [set_dominant=1 ic=0]        # latch: reset wins when both are true unless set_dominant
B8 DEADBAND y x width=0.5                        # zero inside +-width, shrunk towards zero by width outside it
```

`vn` normalises the three-phase loop (use the nominal amplitude); the default gains give a 40 Hz bandwidth with damping 0.8. The output angle is one sample (`omega dt`) behind the input, as for any
sampled PLL. `PLL` was already in the library but could not be placed from a netlist.

### Voltage-dependent capacitors and MOSFET output capacitance

```
CV1 a b c0=1n vj=3 m=0.5 [fc=0.5]                 # C(v) = c0 / (1 + v/vj)^m, v from a to b: falls as a goes positive (varactor, Coss)
S1 vd sw g ron=10m coss=300p coss_vj=3 coss_m=0.5  # a switch with its nonlinear drain-source capacitance across it
```

The capacitance of a power MOSFET's drain-source junction falls several-fold between 0 V and the bus voltage, which decides how fast a half-bridge node slews during the dead time and how much energy
is needed to charge it (soft switching, ZVS). `VarCap` integrates the charge `q(v)` (backward Euler), so the charge delivered between two voltages is exact, and it contributes `C(v)` to the AC analysis. Probes
`C(CV1)` and `Q(CV1)` give the present capacitance and stored charge. Gate capacitances (`cgs`, `cgd` of the level-1 MOSFET) remain linear.

### IGBT turn-off tail

```
S1 vd sw g ron=10m vf=1.0 body_diode=1 tail=0.2 tail_tau=1u      # python: Switch(..., tail=0.2, tail_tau=1e-6)
```

After the gate turns a `Switch` off, a tail current `tail x I_off x exp(-t / tail_tau)` keeps flowing through it (from `a` to `b`) against the blocking voltage: the charge left in the IGBT's base. `I(S1)` shows it and
`v i` integrates to the extra turn-off loss, about `Vdc x tail x I_off x tail_tau` (the tests agree within 8 %). It enters only the right-hand side, so the
cached matrices are unchanged and simulations run at the same speed. The tail is not added to the `eoff` energy table (use one or the other), and it flows even if the voltage reverses.

### Timers, one-shot, counter, multiplexer, peak hold

```
B2 ONDELAY  y x delay=200u         # 1 only after x has been true for 200 us (debounce, trip filter, start-up sequencing); drops with x
B3 OFFDELAY y x delay=300u         # rises with x and holds 1 for 300 us after it falls (fan overrun, ride-through)
B4 ONESHOT  y x width=100u         # rising edge starts a fixed-width pulse; not retriggerable
B5 COUNTER  n x [reset] [modulo=3] # counts rising edges; reset input clears it, modulo wraps it (divider / pulse skipper)
B6 MUX      y sel a b c            # picks input number round(sel) (0-based, clamped)
B7 PEAK     y x tau=5m             # peak detector: rises at once, decays with tau (tau=0 holds forever), never below x
```

Inputs above 0.5 are true. Timing is evaluated on the simulation steps, so delays and widths resolve to one step.

### Relays and contactors

```
RLY1 c1 c2 a b rcoil=120 lcoil=0.1 ipull=50m idrop=20m ron=10m roff=1e9
```

A coil (`rcoil` in series with `lcoil`) between `c1` and `c2` and a contact between `a` and `b`. The contact closes when the coil current reaches `ipull` and opens when it falls to `idrop`: the coil's
inductance sets the operate time (`L/R ln(1 / (1 - ipull R / V))` from a step), its resistance the holding current, and the gap between the two thresholds gives hysteresis, so a noisy or slowly ramping supply does not
make it chatter. Probes: `S(RLY1)` (1 closed), `I(RLY1)` contact current, `I(RLY1_coil)`. The contact conducts in both directions; contact bounce, arcing and mechanical travel time are not modelled.

### Exporting and re-importing results

```python
res.to_csv("run.csv", ["V(out)", "I(L1)"]);   Results.from_csv("run.csv")     # round trip for plotting and measuring later
res.to_npz("run.npz");                       Results.from_npz("run.npz")     # NumPy archive (all signals by default)
res.to_pwl("V(out)", "vout.txt", tscale=1e-3, t_start=5e-3, max_points=5000)   # a source file: V2 x 0 PWL(file=vout.txt tscale=1m)
```

`to_pwl` cuts the waveform from `t_start` (shifted to zero) and can thin it, so a settled converter output becomes the supply of the next stage. Two more measurement kinds read harmonics: `harm SIG F0 [N] [CYCLES]`
is the amplitude of the N-th harmonic (`harm V(out) 50 3 2`) and `hphase` its phase; `ripple SIG` is the peak-to-peak value.

### Three-phase transformer banks

```
T31 a b c a2 b2 c2 group=Dy11 vll1=11k vll2=400 n2=0 lm=50 llk=2m rp=0.05 rs=0.01 [isat= lsat= rc=] [n=] [n1=]
```

Three single-phase transformers (each with the magnetising and winding options of `T`) connected as a star or delta bank with the vector group `group` (`Yy0`, `Dd0`, `Yd1`, `Yd11`, `Dy1`, `Dy11`, `Yy6`, `Dd6`). The
secondary line voltages lag (clock 1), lead (clock 11) or oppose (clock 6) the primary by 30 or 180 degrees for phase sequence a-b-c; the tests measure the displacement and the ratio of every group. Give the winding ratio
`n` (Np / Ns), or the rated line voltages `vll1` and `vll2` and the star factor `sqrt 3` is applied for you. Star points are `n1` / `n2` (default: internal floating points; give `0` to ground one). A bank with a delta and no winding
resistance or leakage would be a loop of ideal voltage sources, so a micro-ohm `rs` is added in that case.

### Multi-winding transformers

```
TM1 p 0 w1=a,ct,5 w2=ct,b,5 lm=5 llk=1m rp=0.1 isat=3          # centre-tapped secondary: two windings sharing the node ct
TM2 pri 0 w1=s1,0,4,20m,10u w2=s2,0,1,5m,2u lm=1m               # w<k>=a,b,n[,rs,llk]: secondary nodes, turns ratio Np/Ns (dot on a), winding resistance and leakage
```

One primary and any number of secondaries: each secondary is an ideal transformer across the shared magnetising node, so ampere-turns balance whatever the loads, and the magnetising branch (`lm`, `isat`, `lsat`, `rc`) and
the primary `rp` / `llk` behave as in the two-winding `T` element. Centre-tapped rectifiers, push-pull stages, flybacks with a bias winding and isolated multi-output supplies follow. Coupling between individual secondaries is
through the common core only (their leakage inductances are independent); `MultiWindingTransformer` in `openpe.core.elements` is the Python class.

### Transformer saturation and core loss

```
T1 p 0 s 0 10 lm=2 llk=5m rp=0.1 rs=10m isat=1.5 lsat=0.2 rc=20k
```

`isat` (magnetising current at the knee, referred to the primary) makes the magnetising inductance `lm` saturate towards `lsat` (default `0.1 lm`), which reproduces inrush when a transformer is switched on at a voltage zero
(the flux offset drives the core into saturation: roughly 5 times the linear peak in the bundled test), and the peaky no-load current of an overexcited core. `rc` is a parallel core-loss resistance (`V_rms^2 / rc` of heat).
Both need `lm`. Hysteresis and remanence are not modelled.

### Local-truncation-error step control

```
.tran 0.5u 10u lte=1 lte_rel=1e-3 lte_abs=1u        # python: circuit.simulate(0.5e-6, 10e-6, lte=True, lte_rel=1e-3)
```

`dt` is the output interval and the largest step; steps land on every output time and on scheduled `.change` times. Each step is solved once whole and once as two halves, the difference (Richardson estimate, divided by 3 for
trapezoidal or 1 for backward Euler) is compared with `lte_rel * |x| + lte_abs`, and the step is halved and repeated until it passes (it doubles again after a very accurate one). The more accurate half-step solution is
kept. A 5 V edge with a 1 ns rise inside a 0.5 us output step is resolved to 1.6 mV instead of 96 mV, a smooth RC response needs only a few extra steps, and `stats["lte_rejected"]` counts the rejections. It works with nonlinear devices
and `.stop`, but not with control blocks (their sampling needs a fixed step; use `adaptive=1` for switching converters) or the hardware-in-the-loop hook.

### Junction FET

```
J1 d g s NJF vto=-2 beta=1m lam=0.02 is=1e-14        # or  J1 d g s JM  with  .model JM NJF(VTO=-2 BETA=1m LAMBDA=0.02)
```

Shichman-Hodges JFET (`NJF` n-channel, `PJF` p-channel, `Vto` negative / positive respectively): `Id = beta (Vgs - Vto)^2 (1 + lam Vds)` in saturation (`Idss = beta Vto^2`), `beta Vds (2 (Vgs - Vto) - Vds)` in the
triode region, zero below pinch-off. The gate is two PN junctions to the source and drain (reverse leakage `2 is`, forward conduction about 0.6 V), so a forward-biased gate loads its driver as a real part does.
The small-signal gain is `gm = 2 beta (Vgs - Vto)`. It is a macromodel of a square-law MOSFET core and two diodes; `I(J1)` is the drain current. Junction capacitances and temperature effects are not modelled.

### Varistors and thermistors

```
MOV1 a 0 vref=300 iref=1m alpha=30     # metal-oxide varistor: i = iref (|v| / vref)^alpha, symmetric; ten times the current costs about 8 % more voltage
NTC1 out 0 r25=10k b=3950               # R = r25 exp(b (1/T - 1/298.15)); PTC1 flips the trend; temp=... fixes the temperature, otherwise .temp / set_temperature
```

The varistor clamps a surge (the 400 V / 100 ohm example holds 365 V at 0.35 A) and is an open circuit well below `vref`; `P(MOV1)` integrates to the absorbed energy (there is no thermal model of the
varistor). Thermistors follow the circuit temperature, so a `.step param T` sweep gives an NTC sensor curve; self-heating is not modelled.

### Named and derived measurements

```
.measure vout = mean V(out)          # give a measurement a name
.measure pout = power RL
.measure pin  = power V1
.measure eff  = pout / abs(pin)      # an expression of earlier names, numbers, + - * / **, parentheses and abs sqrt log log10 exp min max
```

Names appear in the `openpe run` output, in the table of a `.step` sweep and in the Studio / server results; a measurement that fails (an unknown name, a signal that does not exist) is reported
as NaN with a warning and does not stop the others. Division by zero gives NaN. The expression evaluator accepts only arithmetic and the listed functions. `openpe.analysis.measures.evaluate(res, measures)` is the Python entry.

### Sources from measured or simulated data

```
V1 in 0 PWL(file=trace.csv tscale=1m vscale=1 repeat=20m)     # two columns time, value; a header or comment lines are skipped
```

A `PWL(file=...)` source reads a CSV or whitespace-separated file (relative paths are resolved against the netlist's folder); `tscale` / `vscale` convert units, `tcol` / `vcol` pick the
columns and `repeat` makes the data periodic. From Python, `PWL.from_csv(path)` does the same and `PWL.from_results(res, "V(out)")` replays a simulated waveform as a source, so one stage can be simulated
at its own time step and then drive the next, or a measured line voltage can drive a converter.

### Real inductors and capacitors

```
L1 in sw 10u dcr=20m cp=5p rp=10k          # winding resistance, winding capacitance (self-resonance), parallel loss resistance
C1 out 0 100u esr=10m esl=5n rleak=1meg   # equivalent series resistance and inductance, leakage
```

An `L` line with `dcr`, `cp` or `rp`, or a `C` line with `esr`, `esl` or `rleak`, becomes a macromodel of ordinary primitives (`RealInductor`, `RealCapacitor` in `openpe.core.devices`; plain `L` and `C`
lines are unchanged). The inductor self-resonates at `1 / (2 pi sqrt(L cp))` with its peak impedance limited by `rp`; the capacitor has its series resonance at `1 / (2 pi sqrt(esl C))` with `|Z| = esr` there,
which is what sets switching-ripple voltage and the high-frequency attenuation of a filter. The inductor or capacitor keeps the element's name, so `I(L1)` and `V` across `C1` are those of the ideal part rather than the terminals.

### Electro-thermal coupling

```python
from openpe.analysis.electrothermal import electrothermal
r = electrothermal(circuit, {"S1": {"rth": 1.2, "tc_ron": 0.006}, "D1": {"rth": 2.0}}, dt=1e-7, t_end=2e-3, window=0.5e-3, ta=60.0)
r.tj, r.loss, r.ron, r.converged, r.runaway, r.history, r.results
```

A silicon MOSFET's on-resistance rises about 0.6 % per kelvin, which raises its loss, which raises its temperature. The loop runs the transient, takes the mean power of each listed switch or diode over the window
(`v i` plus switching energy), sets `Tj = Ta + Rth P` (or the sum of `stages=[(r, c), ...]`), updates `Ron = Ron25 (1 + tc_ron (Tj - 25))` and repeats until Tj moves less than 0.05 K. A loop whose temperature keeps
rising or passes `tj_max` is reported as thermal runaway. It finds the steady state (the thermal time constants are not simulated in the loop); the Foster waveform of the final run comes from `Results.junction_temperature`.
The result matches the analytic fixed point of a resistive test circuit to within 0.6 K.

### Checking a netlist: `openpe check`

```
openpe check net.cir          # exit status 1 if anything is found
```

```
[vloop] loop of voltage-defined branches: V1 , V2 (voltage sources, inductors and controlled voltage sources fix the voltage between their nodes)
[floating] node(s) b have no DC path to ground (elements: C1, C2): add a large resistor to ground or an initial condition
[isource-cut] node(s) a are driven only by current sources (elements: C1, I1): the DC voltage is undefined, add a resistor to ground
[unknown-node] .measure refers to node 'zz', which is not in the circuit
```

The structural checks (`circuit.check()` / `netlist.check()`) look for floating nodes, loops of voltage sources, inductors and controlled voltage sources, current-source cut-sets and a missing ground; the
netlist check also reports signals named by `.measure`, `.plot`, `.stop`, `.four`, `.tf`, `.pz` and `.sens` that do not exist. The same explanation is appended to the solver's "singular circuit matrix" error. The checks
are conservative (semiconductors and switches count as conducting), so they never flag a valid circuit (the bundled example circuits are a regression test for that), but they cannot see a problem that only appears
for one particular on / off state.

### Transmission line

```
TL1 a b z0=50 td=5n         # lossless line (a plain T is the transformer): characteristic impedance 50 ohm, one-way delay 5 ns (python: devices.TransmissionLine("T1", "a", "b", 50.0, 5e-9))
```

A single-ended lossless line (both ports against ground) solved by the method of characteristics: every port is `1/Z0` in parallel with the wave that left the other end `td` ago, so delay, reflections from
any termination and ringing are exact to the time step (the delay is interpolated linearly and must be at least one step). At DC it is a straight connection, and in AC the exact two-port gives
quarter-wave transformers, half-wave repeaters and stubs (`openpe.core.devices.TransmissionLine` docstring has the formulas). Probes `I1(TL1)`, `I2(TL1)` are the currents into each port. Poles and zeros are not
defined for it (it is not rational in `s`) and are rejected. `r=` gives the total series resistance of the conductors, lumped as `r/2` at each end of the lossless core (good while `r` is small against `z0`); dielectric loss and frequency-dependent (skin-effect) loss are not modelled.

### MOSFET weak inversion

The level-1 MOSFET cuts off sharply at its threshold. `nsub` (a `MOSFET(...)` argument or `NSUB=` in a `.model NMOS/PMOS`) switches on a smooth weak-inversion model,
`Id = beta/2 (veff(Vgs - Vth)^2 - veff(Vgs - Vth - Vds)^2)` with `veff(v) = 2 n Vt ln(1 + exp(v / (2 n Vt)))`: the usual triode and saturation square law above threshold, an exponential below it with one decade
per `nsub * 60 mV` (`nsub = 1` is the ideal slope, 1.2 to 1.6 is typical), and `1 - exp(-Vds / n Vt)` at small drain voltage. It gives the off-state leakage of CMOS gates, a continuous gm through
threshold (good for convergence) and the analytic derivatives used by the Newton solver. The default (`nsub` not given) is unchanged.

### BJT charge storage

`BJT` (and `.model NPN/PNP(...)`) takes `TF` and `TR` (forward and reverse transit times: diffusion charges `tf i_f` and `tr i_r` on the base-emitter and base-collector junctions) and, with `VJE` / `VJC`
given, voltage-dependent depletion capacitances `CJE` / `CJC` with grading `MJE` / `MJC` and `FC`. Without `VJE` / `VJC` the capacitances stay linear as before. The charges use a backward-Euler companion model
in the transient and add `tf gm + C` to the small-signal admittance, so the current gain rolls off at `fT = 1 / (2 pi tf)` (the AC test reproduces `|h21| = fT / f`) and a base-current step rises with the
time constant `beta tf`. The `I(Q)` and `Ib(Q)` probes report the junction currents only: the displacement currents of the charges are not added to them (unlike the diode probe).

### Parameter sweeps (`.step`) from the command line

```
.param RV=1k
.step param RV list 500 1k 2k          # several .step lines make a Cartesian product
.tran 10u 5m
.measure cross V(out) 2.5 rise
.measure final V(out)
```

A `.step` also sweeps the other analyses: with `.ac`, `.noise`, `.op`, `.tf`, `.pz`, `.zin`, `.sp` and the rest, `openpe run` prints one block per parameter value (`--- RV = 2000 ---`) and saves one plot per value (`<plot>_step0_ac.png`, ...).

`openpe run net.cir --workers 4 --csv table.csv --plot overlay.png` runs one transient per point (in parallel with `--workers`, on Linux and macOS), prints a table with a row per step value
and a column per `.measure`, writes it to CSV and overlays the first plotted signal of every run. From Python: `nl.step_table(workers=4)` returns `(header, rows, runs)` and
`nl.run_steps(workers=4)` the raw `{value: Results}`.

`.step` can also name a component or control block directly, as in LTspice: `.step R2 list 1k 2k 3k` or `.step V1 5 15 5` replaces that component's value for each point (a `.param` with the same name
wins; a name that is neither raises an error when the sweep runs).

Several values sweep the temperature: `.temp -40 27 125` or `.step temp list -40 27 125` / `.step temp -40 125 55` run the netlist once per temperature (a table of the `.measure` values against `temp`
for a transient, one block per value for the other analyses, and a Cartesian product with other `.step` lines).

### Choosing a state of a bistable circuit: `.nodeset`

```
.nodeset V(q)=3 V(qb)=0
```

A latch, a flip-flop or an oscillator's bias has several DC solutions; without help Newton's method may land on the unstable symmetric one. `.nodeset` solves first with the listed nodes pulled towards
their values (through 1 S), then releases them and solves freely from that point, so the circuit settles in the nearby stable state. It applies to the operating point and to transients that start from it (`init=op`); linear
circuits have a single solution and ignore it. (`.ic` is different: it sets initial capacitor voltages for a transient.)

### Solver options

```
.options reltol=1e-4 abstol=1n vntol=1u gmin=1e-12 itl4=100 method=trap temp=85 tnom=27
```

`reltol`, `abstol` and `vntol` set the Newton convergence tolerances, `gmin` the conductance added from every node to ground, `itl4` the Newton iteration limit, `method` the integration rule
(`trap`, or `euler` / `be`; `gear` is approximated by backward Euler with a warning) and `temp` / `tnom` the circuit and nominal temperatures. The options apply to every analysis
(operating point, DC, AC, noise, transfer function, poles and zeros, and so on) and to the transient, where an explicit setting on the `.tran` line wins. Other options are reported once as ignored.

### Temperature

```
.temp 85                              # circuit temperature in degC (nominal 27); R1 a b 1k tc1=3.9e-3 tc2=0 sets a resistor's coefficients
.param T=27   /   .temp {T}   /   .step param T list -40 27 125
```

`circuit.set_temperature(85.0)` does the same from Python. Resistors follow `R(1 + tc1 dT + tc2 dT^2)`; diodes and BJTs get the thermal voltage `kT/q` and the SPICE saturation-current law
`Is (T/Tn)^(xti/n) exp((T/Tn - 1) Eg / (n Vt))` (a silicon diode drops about 2 mV/K); MOSFETs lose mobility as `T^-1.5` and their threshold magnitude falls 2 mV/K. Capacitors, inductors, sources, Zener
breakdown and magnetic saturation keep their values. Values are always derived from the nominal ones, so repeated calls do not drift. See `openpe/core/thermal.py` for the equations.

### Stop conditions

```
.tran 10u 20m
.stop V(out) > 15            # or I(L1) > 30, Vce(Q1) < 0.2 ...: any node voltage, device probe or control signal; several lines combine with OR
```

`circuit.simulate(..., stop_when=["V(out) > 15", ("I(L1)", ">", 30)])` does the same from Python. The run ends at the first step a condition holds (that point is recorded), `res.stopped` holds
`{time, signal, op, level, value, step}` (or `None` if the end time was reached), and `openpe run` prints it. Useful for overvoltage and overcurrent trips, start-up time measurements and
shortening a long run once a result is known. The trip time is resolved to the time step.

### Network parameters and Touchstone export

```python
sp = circuit.sparams(["in", ("out", "0")], np.logspace(3, 9, 200), z0=50)   # netlist: .sp dec 20 1k 1g z0=50 P(in) P(out) file=net.s2p
sp.s_db(2, 1), sp.s_phase_deg(2, 1), sp.return_loss_db(1), sp.vswr(1), sp.is_passive()
sp.z, sp.y, sp.s                       # arrays of shape (frequency, port, port)
sp.to_touchstone("net.s2p", "ma")      # ri | ma | db; two-port data in the file order S11 S21 S12 S22
```

Each port is a node (against ground) or a `(plus, minus)` pair. Column j of Z is the response to 1 A into port j with the other ports open and every independent source zeroed; Y is the inverse and
`S = (Z - z0)(Z + z0)^-1` for a real reference impedance. Passivity (largest singular value of S at or below 1) is checked by `is_passive()`; `LoopGain`, `Impedance`, `SParams` and
`Sweep2D` have `plot()`, and the first two `to_csv()`.

### Monte Carlo, worst case and initial conditions from a netlist

```
.tran 10u 20m
.window 5m
.ic V(out)=2                                         # capacitors from the node to ground start at 2 V (warns if there is none)
.mc 100 mean V(out) R1=1% R2=1% C1=20% seed=3 limits=7.4,7.6 workers=4
.worst mean V(out) R1=1% R2=1% C1=20%
```

`.mc` draws every listed part within its tolerance (Gaussian, sigma = tolerance / 3; `NAME:attr=tol` selects a parameter of a multi-parameter part), runs the transient for each and
reports mean, sigma, extremes, percentiles and the yield inside `limits`; `.worst` finds the corners that push the same metric each way (one-at-a-time sensitivities, then the extreme
corners, assuming the metric is monotonic in each part). The metric is any `.measure` kind, evaluated over the `.window`. The Python API is `openpe.analysis.tolerance`.

### Tolerance analysis over any analysis

In a netlist with only an `.op` the metric is the signal itself: `.mc 200 V(out) R1=1% R2=1% limits=7.4,7.6` gives the yield of a bias point. From Python, `tolerance.monte_carlo` and `worst_case` accept
a function in place of the transient settings, so the same machinery covers every analysis:

```python
tol.monte_carlo(rc, {"R1": 0.01, "C1": 0.10}, lambda a: a.bandwidth("V(out)"), lambda c: c.ac(freqs, source="V1"), n=200)     # corner frequency
tol.monte_carlo(loop, {"C2": 0.2}, lambda g: g.phase_margin(), lambda c: c.loop_gain("VZ", freqs), n=100)                   # phase margin
```

### Impedance, root locus and group delay

```python
z = circuit.zin("out", np.logspace(3, 7, 400))            # netlist: .zin V(out) dec 50 1k 10meg ; node pair with n="b"
z.mag, z.phase_deg, z.resonances()                         # series (minimum) and parallel (maximum) resonances
rl = circuit.root_locus("out", "V1", "R1", [10, 100, 1e3]) # poles / zeros for each value; "G1.gm" names a parameter of a multi-parameter part
rl.stable_range(), rl.stability_boundary(), rl.plot(save="locus.png")
ac = circuit.ac(freqs, source="V1"); ac.group_delay("out") # -d(phase)/d(omega), seconds
```

`zin` injects 1 A between two nodes with every independent source zeroed (a voltage source is a short, a current source an open circuit), so it gives the impedance a converter
or filter presents to its neighbours: output impedance of a regulator, input impedance of an EMI filter against a negative-resistance load, resonances of a bus capacitor with its cable.

### Waveform measurements and nested sweeps

`.measure` (and `openpe.analysis.measures.measure`) also reads `freq`, `period`, `duty`, `integ`, `cross SIG LEVEL [rise|fall] [N]`, `at SIG TIME`, `maxat` and `minat`, for example
`.measure duty V(sw) 2.5` or `.measure cross V(out) 11.4 rise` (settling instant of a converter). Frequency and period come from the rising crossings of a level (default: the mid-level between the
extremes), edges are linearly interpolated between stored samples, so accuracy is limited by the record step.

A nested DC sweep takes two sources: `.dc VG 1 3 1 VDD 0 5 0.1` (netlist) or `circuit.dc2("VG", [1, 2, 3], "VDD", values)`; the first source is the outer variable and
the result is a `Sweep2D` whose arrays have shape (outer, inner): device characteristic families such as `Id(Vds)` for several `Vgs`.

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
