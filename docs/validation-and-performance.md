# Validation, accuracy and performance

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

### Performance

`python -m openpe bench` times five reference workloads. Measured on the development container (steps per second, higher is better):

| workload | before | now | speed-up |
|---|---|---|---|
| closed-loop buck (small matrix, control-dominated) | 63 000 | 59 000 | none (about 6 % slower from the extra bookkeeping) |
| RC / RL ladder, 200 nodes | 1 600 | 6 300 | 3.9x |
| RC / RL ladder, 600 nodes | 400 | 2 200 | 5.4x |
| RC / RL ladder, 1 500 nodes | 76 | 330 | 4.4x |

What changed: identical resistors, capacitors and inductors are handled by vectorised **banks** (`openpe/core/banks.py`), so right-hand-side
stamping, state updates and probe collection are a few numpy calls instead of one Python call per element (automatic from 8 elements of a type;
results equal the per-element path to 1e-12, tested), and circuits with 100 or more unknowns use a **sparse LU** (SciPy, optional) instead of an
explicit dense inverse (agreement 1e-9, tested). `Simulator(..., banks=False, sparse_min=10**9)` switches both off for comparison.
Small circuits did not get faster: their time is control-block and switch-state work in Python, which only compiled kernels or a different
architecture would improve. Other levers: `adaptive=True` (accurate at 5-20 steps per switching period instead of 250), `record_every`,
and `workers=` in the Monte-Carlo tools.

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
