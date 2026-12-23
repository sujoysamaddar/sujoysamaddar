# Power electronics: converters, machines and drives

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

### Grid-connected inverter

`openpe.gridtie.single_phase_inverter(p_ref=2000, q_ref=500, lcl=False, zg=0)` builds a full-bridge inverter with a
PR current regulator, SOGI synchronisation and grid-voltage feed-forward. It tracks the real and reactive power
commands to a few percent with under 1 % current THD in the test (including an LCL filter and a weak grid with
`zg=2e-3`); `gridtie.injected_power(res)` returns P and Q. Change the commands at run time with `c.at(t, "p_cmd", 1000)`.

### Reliability

`openpe.reliability`: electrolytic-capacitor life (10-degree rule with ripple self-heating), Bayerer power-cycling life
and Miner's-rule mission damage, and parts-count MTBF with an Arrhenius temperature factor. They are first-order
design-review models, not supplier lifetime data.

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
