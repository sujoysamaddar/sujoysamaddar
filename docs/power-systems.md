# Power-system studies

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

### Contingency analysis and voltage stability

```python
from openpe.power import contingency, pv_curve
print(contingency(ps).to_text())      # N-1: every branch / generator / utility out, voltage and loading violations, islands
print(pv_curve(ps, step=0.1).to_text())   # nose point, margin to collapse, weakest bus
```

Also in `.psys` files as `analysis contingency` and `analysis pvcurve`.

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
