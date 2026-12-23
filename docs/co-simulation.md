# Co-simulation: hardware-in-the-loop and FMI

### Hardware-in-the-loop and software-in-the-loop (`openpe.hil`)

```python
plant = pe.Circuit(...)                   # power stage; the controller's outputs enter through  pe.External("duty")  blocks
ctl = pe.Circuit(...)                     # the control schematic (sensor blocks = inputs)
cc = hil.CController.from_circuit(ctl, dt, outputs=["duty"])        # generated C, compiled with gcc, called through ctypes (SIL)
res = hil.HILRunner(plant, dt, sensors=["V(out)"], actuators=["duty"], controller=cc, adaptive=True).run(8e-3)

# the same loop against a board: swap the controller for a link
dev = hil.LinkController(hil.UDPLink("192.168.1.50", 9000))          # or hil.SerialLink("/dev/ttyUSB0", 921600)  (needs pyserial)
hil.HILRunner(plant, dt, ["V(out)"], ["duty"], dev).run(1.0, realtime=True)     # paced on the wall clock; res.meta["hil"] counts overruns
```

Software mode (a Python function or the compiled generated C) and hardware mode (frames over UDP or serial) share one code path, and
the plant sees the controller's output with the same one-step delay as any control block. In the tests the compiled-C
controller reproduces the in-circuit blocks' waveform to 1e-6, and the UDP path is exercised end to end against `hil.UDPDevice`,
an emulated target (also the template for firmware: frame = `0xA55A | seq | n | n x float32 | CRC-16`).
**Not verified:** a physical board or serial adapter, and hard real-time behaviour: a general-purpose OS loop shows about a millisecond of
jitter, so use `realtime=False` (lock-step) for small steps and `realtime=True` only for slow plants or as a pacing aid.

### FMI 2.0 Co-Simulation export and import (`openpe.fmu`)

```python
fmu.export_fmu(ctl, dt=50e-6, path="buck_ctl.fmu", name="BuckCtl", outputs=["duty"])    # PLECS / Simulink / FMPy / Dymola ...
plant.add(pe.VoltageSensor("vo", "out"), fmu.FMUBlock(["duty"], ["vo"], "buck_ctl.fmu"))     # run any CS FMU as a control block
```

The export compiles the generated controller plus a hand-written FMI 2.0 interface for the platform you are on and ships the C sources, so
other platforms can be rebuilt (`gcc -shared -fPIC -I. *.c -lm`). Round trip tested: the FMU matches the Python blocks to 1e-12 in lock step.
**Not provided:** exporting a *plant* as an FMU (it would have to embed the Python runtime), Model Exchange and FMI 3.0.
Run an exported file through your tool chain's FMI compliance checker before relying on it.
