# EV charging and solar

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
the station policies are rule-based (the depot simulation in [Electric vehicles](electric-vehicles.md) has an LP optimiser); charger communication (OCPP) and payment are not modelled.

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
