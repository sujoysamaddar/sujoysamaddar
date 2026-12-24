# Market comparison

## Positioning against commercial and open-source tools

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
parts per technology class; vendor files are read from the user's own copy). Step sizes are fixed unless adaptive stepping with event location is switched on. Details of the newer pieces are in [Circuit simulation](simulation.md), [Power electronics](power-electronics.md), [Power-system studies](power-systems.md) and [Co-simulation](co-simulation.md).
