# Schematic editor and OpenPE Studio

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
* **Newer simulator devices in the palette:** varistor (MOV), NTC / PTC thermistor, varactor, JFET, relay (coil and contact), transmission line and the three-phase transformer bank with its vector
  group. Two examples use them: *Surge clamp (varistor)* and *Matched transmission line*.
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

### HTML reports

`openpe.report.circuit_report(circuit, res, signals=[...], measures={...}, loss=..., emi_result=...)` writes a single
self-contained HTML file (embedded plots, tables, component list); use `Report` for custom layouts.
