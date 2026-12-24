# VLSI and ULSI design tools

Early-stage architecture and circuit exploration for integrated circuits. Package: `openpe.vlsi`.

**Scope.** Generic, illustrative technology data (180 nm to 7 nm, from public scaling trends; **not** any foundry's PDK) and abstractions from transistor level up to a gate-level design:
this is a design-exploration and teaching toolkit. It is **not** a physical-design or sign-off flow: no layout, DRC / LVS, parasitic extraction, synthesis, placement and routing, no
foundry models, no clock-tree synthesis. Python limits the size of designs: 10^5 - 10^6 gates is practical for static timing and short simulations (about 3 x 10^5 events per second), but
true ULSI sizes of 10^7 gates and beyond are out of reach.

| Level | Module | Contents |
|---|---|---|
| Technology | `tech` | Nodes with Vdd, Vth, alpha, drive current, gate and wire capacitance and resistance, leakage; derived FO4 delay, gate density, switching energy, critical wire length; `scaling_table()` |
| Transistor | `cmos` | Alpha-power-law MOSFET (`AlphaMOS`) for the circuit solver, inverter / NAND / NOR builders, VTC with noise margins, FO4 and ring-oscillator measurements |
| Cells | `cells` | Logical-effort cell library (delay, input capacitance, area, leakage, flip-flop timing) |
| Gate level | `logic`, `generators` | Event-driven logic simulator (0 / 1 / X, inertial delays, race-free flip-flops, VCD output), structural-Verilog subset with hierarchy, adders, multipliers, counters, LFSRs |
| Timing | `sta` | Static timing: load-dependent delays, arrival and required times, setup and hold, critical path, fmax, combinational-loop detection, delay annotation for the simulator |
| Power | `power` | Dynamic power from simulated or probabilistic switching activity, short-circuit allowance, clock power, leakage |
| Interconnect | `interconnect` | Elmore delay, distributed RC lines (0.38 R C, checked against an RC-ladder simulation), repeater insertion |
| Sizing | `sizing` | Logical-effort path sizing, optimal stage count, buffer chains |
| Variation | `variation` | PVT corners, edge delays at skewed corners, Pelgrom mismatch, Monte-Carlo path delay |
| Design for test | `dft` | Stuck-at fault list, bit-parallel fault simulation, random-then-exhaustive test generation with redundancy proofs, pattern compaction, scan-chain insertion |
| Clock tree | `clock` | H-tree buffering of N sinks: levels, buffers, wire length, insertion delay, skew from variation, power |
| Power delivery | `powergrid` | Resistive-mesh IR drop with pads and hotspots; electromigration lifetime (Black's equation) |
| Reliability | `reliability` | NBTI / HCI threshold drift, delay and fmax loss, guardband, lifetime against a delay budget |
| Placement | `placement` | Simulated-annealing placement (HPWL), placement-derived wire capacitance fed back to static timing |
| Voltage scaling | `dvfs` | Frequency against supply, dynamic + leakage power, sub-threshold energy minimum, lowest voltage for a frequency target, power-gating break-even |
| Memory | `memory` | 6T SRAM hold and read static noise margin from butterfly curves, cell ratio, mismatch |

## Examples

```python
from openpe.vlsi import tech, cells, logic, sta, power, generators
t = tech.get("28nm")
lib = cells.CellLib(t)
mult = generators.array_multiplier(16)               # about 1 400 gates
rep = sta.analyze(mult, lib, clock_period=2e-9)       # critical path, slack, fmax
print(rep.to_text())
act = power.activity_probabilistic(mult)
print(power.estimate(mult, lib, act, f_clk=500e6).to_text())

from openpe.vlsi import cmos, memory
cmos.inverter_vtc(t)                  # switching threshold, noise margins, gain
cmos.fo4_delay(t)                     # transistor-level FO4 (ps)
memory.snm(t, "read", beta=1.5)       # SRAM read noise margin
```

```
python -m openpe vlsi scaling                                   # the scaling table
python -m openpe vlsi timing add8.v --top add8 --node 28nm --clock-ps 500
python -m openpe vlsi atpg add8.v --top add8                    # stuck-at test patterns, coverage, redundant faults
python -m openpe vlsi place add8.v --top add8                   # annealed placement wirelength
python -m openpe vlsi age --node 28nm --years 10 --temp 105    # NBTI / HCI delay degradation
```

## How far to trust it

* The calibrated logical-effort FO4 agrees with the transistor-level measurement within 15 % at all eight nodes (the tests keep it within 35 %); absolute numbers are +-30 % illustrations.
* `AlphaMOS` is a delay and transfer-curve model: no body effect, no short-channel threshold roll-off, and leakage budgets come from the node's `ioff` table, not from the model's sub-threshold tail.
* Static timing uses lumped per-fan-out wire capacitance, one clock and one corner; hold analysis derates the fastest path by a fixed factor.
* Probabilistic activity assumes independent signals; simulated activity counts glitches. Expect the two to differ by up to a few times on reconvergent logic.
* Test generation is random-then-exhaustive (blocks up to about 20 controllable inputs); it is not PODEM. Faults are on nets (stem faults), not fan-out branches.
* The clock tree, power grid, placement and ageing models are early-estimate abstractions: no CTS, no multi-layer extraction, no legalisation or routing, and reliability coefficients are illustrative, not foundry data.
* Verilog support is the structural subset listed in `openpe/vlsi/logic.py`; behavioural constructs raise an error rather than being ignored.
