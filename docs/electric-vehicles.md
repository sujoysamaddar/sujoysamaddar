# Electric vehicles

Two sides, one package (`openpe.ev`): the **charging station** (chargers, smart-charging policies, storage, solar, distribution; see [Energy systems](energy-systems.md)) and the **vehicle** itself, described here.

| Topic | Module | What it gives you |
|---|---|---|
| Drive cycles | `drivecycle` | Speed / grade traces: constant, synthetic urban / highway / mixed, or your own regulatory cycle from CSV; mean speed, idle share, acceleration metrics |
| Traction motor | `motormap` | Interior or surface permanent-magnet machine with inverter: torque-speed envelope with field weakening, efficiency and loss map, three presets (50, 100, 200 kW class) |
| Powertrain | `powertrain` | Road load, driveline, motor map, battery and regenerative braking blending: Wh/km and range on a cycle, steady-speed consumption, 0-100 km/h, top speed, gradeability, cold and hot ambient |
| Battery management | `bms` | Thevenin cell model, extended Kalman filter SOC estimator (against Coulomb counting), passive balancing, current / voltage / temperature derating and fault flags |
| Ageing | `aging` | Calendar and cycling capacity fade (temperature, depth of discharge, SOC), years to 80 %, range after ageing |
| On-board charger | `obc` | Single- or three-phase PFC + isolated DC-DC sizing with an efficiency estimate; EVSE pilot-duty current and state signalling |
| Closed-loop simulation | `vehiclesim` | Driver model (PI speed follower with motor, battery and comfort acceleration limits), wind, altitude, coolant-loop thermal management, Monte-Carlo range spread (P10/P50/P90), bridge to the station simulator |
| Depot / fleet | `fleet` | Scheduled routes, chargers under a site power limit, time-of-use tariff and demand charge; as-soon-as-possible, valley-filling, vehicle-to-grid and a receding-horizon linear-programming optimiser (energy cost plus peak charge under the site limit) with cost, peak, readiness and battery throughput |
| Cell-level pack | `packsim` | String of cells with capacity, resistance and SOC spread: usable capacity set by the weakest cell, passive balancing |
| Trip planner | `trip` | Route energy per leg, charging stops chosen along the route, charge times from the pack's own taper (a 350 kW charger does not speed up a 150 kW car) |

```python
from openpe.ev import powertrain, drivecycle, trip
car = powertrain.EV.preset("sedan")
r = car.simulate(drivecycle.mixed(), soc0=0.9, t_amb=-5)
print(r.summary())                       # Wh/km, range, regeneration share, SOC
car.acceleration_time(0, 100), car.max_speed_kmh(), car.cruise_consumption(120)
plan = trip.plan_trip(car, [trip.Segment(400, 120)], [trip.Charger(180, 150, "Plaza"), trip.Charger(320, 250, "Hub")])
print(plan.to_text())
```

```
python -m openpe vehicle --car suv --cycle urban --temp -5 --age-years 8 --obc 11 --grid 3ph400 --trip 150:110,200:120 --chargers 140:150,330:250
```

## How far to trust it

* The vehicle presets and motor maps are **typical of their class, not of any product**; replace the fields with data for a real vehicle. Quasi-static: no motor or inverter transients, a single fixed gear ratio, no wind.
* Regulatory cycles (WLTP, UDDS, NEDC, ...) are not bundled; load them with `drivecycle.from_csv`. The built-in cycles are synthetic and give sensitivities, not homologation figures.
* Ageing coefficients are generic and give about 80 % capacity after 8 years at 25 C; fit them to cell test data before relying on a specific number. Resistance growth and low-temperature lithium plating are modelled with generic coefficients (`resistance_factor`, `power_fade`, `plating_loss`).
* The trip planner uses steady-speed consumption per leg and a greedy stop strategy; traffic, charger availability and queues are not modelled (use the station simulation for those).
* Charger and EVSE signalling follow the published pilot-duty relation; the charger sizing is first-pass textbook design, not a certified design.
