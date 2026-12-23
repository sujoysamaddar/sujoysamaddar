# Optoelectronics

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
