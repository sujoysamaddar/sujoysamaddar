# Embedded controllers

Models for what a microcontroller does to a control loop, and tools to turn a control schematic into firmware. Package: `openpe.embedded`.

| Topic | Module | What it gives you |
|---|---|---|
| ADC, DAC | `peripherals` | Sampling instants, conversion latency, quantisation (`bits`, `vref`), offset, gain error, noise in LSB, bipolar range, output as volts or codes |
| Digital PWM timer | `peripherals.DigitalPWM` | Duty quantised to timer ticks (`timer_clock`, `f_pwm`), up or up/down counting, shadow-register update at the period start, dead band in ticks, exact edges with `adaptive=True` |
| Protection | `peripherals.TripZone`, `Watchdog` | Comparator trip with latch, reset and leading-edge blanking; hardware watchdog that fires when the firmware stops kicking it |
| Fixed point | `fixedpoint` | `QFormat` (any 8-, 16-, 32-bit Q-format, saturating or wrapping), `FixedGain`, `FixedSum`, `FixedPI`, `FixedQuantizer`: integer arithmetic exactly as C does it, including the integrator dead zone |
| CPU timing and memory | `timing` | Cycle, RAM and flash estimate per block for MCU profiles (Cortex-M0/M4F/M7, C2000-class, 8-bit), CPU load against the control period, maximum control rate, `ComputationDelay` block for the interrupt latency, phase margin lost to delay |
| Communication | `comms` | `CommLink` (CAN / UART / fieldbus): frame time from bit rate, latency, bus load, packet loss; `can_frame_bits` worst-case frame length with bit stuffing |
| Real-time scheduling | `scheduler` | Fixed-priority preemptive tasks: utilisation, exact worst-case response times (blocking, release jitter), event-driven run with measured response-time jitter and deadline misses, rate-monotonic priorities, hand-over to `ComputationDelay`; `openpe rtos` |
| Digital filters | `dsp` | Butterworth / notch biquads, FIR, coefficient quantisation and pole shift, stability check, bit-exact integer filter and C code |
| Integrity | `crc` | CRC-8/16/32 catalogue (check values verified), Fletcher-16, burst / Hamming-distance checks, C source |
| MCU power | `mcupower` | Average current, battery life, wake-up cost, best clock (race to idle) |
| Firmware | `firmware`, `fixed_codegen` | C controller (float or Q-format), `hal.h`, interrupt skeleton `main.c`, host test harness, Makefile and `BUDGET.txt` |

## Closed-loop with the real limits

```python
c = buck_power_stage()
c.add(pe.VoltageSensor("vo", "out", gain=1 / 16),
      ADC("vadc", "vo", bits=12, vref=1.0, fs=100e3, conv_time=1.5e-6, noise_lsb=0.5),
      FixedSum("e", ["ref", "vadc"], "+-", QFormat(1, 14)),
      FixedPI("d", "e", kp=0.05, ki=400, q=QFormat(1, 14), lo=0, hi=0.9, ts=10e-6),
      ComputationDelay("dd", "d", latency=3e-6),
      DigitalPWM("gh", "dd", f_pwm=100e3, timer_clock=100e6, dead_ticks=5, out_comp="gl"))
res = c.simulate(0.5e-6, 12e-3, adaptive=True)
```

The bundled `circuits/embedded_buck_digital.net` is this loop as a netlist (blocks `ADC`, `FXSUM`, `FXPI`, `DELAYC`, `DPWM`, `TRIP`, `WDOG`, `LINK`, `FXGAIN`, `FXQ`).
It regulates 12 V with a small limit cycle caused by the ADC step and the fixed-point integrator dead zone, which is the behaviour a real digital loop shows and an
ideal analog block hides.

## Budgets before you write firmware

```
python -m openpe firmware circuits/embedded_buck_digital.net --dt 10u --mcu generic-cortex-m0-48MHz --fixed 1.14 --budget
```

prints the per-block cycle count, the CPU load, RAM and flash use and the highest control rate that keeps the core below 70 % load. The cycle tables are typical
instruction costs per core family, good to about a factor of two: measure on the target for sign-off. Add your own `Mcu` for another part.

## Firmware generation

```
python -m openpe firmware circuits/embedded_buck_digital.net --dt 10u --fixed 1.14 --out fw --name dbuck
cd fw && make host && printf "2000\n2000\n" | ./host_test      # sensor codes in, compare-register ticks out
```

The generated step function is bit-identical to the Python blocks (the tests compile it and compare every output code over random and saturating inputs, for 8-, 16- and 32-bit words).
`hal.h` lists the four functions your target must supply (`hal_adc_read`, `hal_pwm_write`, `hal_watchdog_kick`, `hal_fault_active`) and fills in the ADC scale and timer period from
the schematic; call `control_isr()` from the timer interrupt. **Not generated:** vendor register-level drivers, startup code, linker scripts and RTOS glue, because they cannot be verified
without the hardware. Hardware-in-the-loop runs against a board are described in [Co-simulation](co-simulation.md).

## Real-time check

```
python -m openpe rtos current:50u:18u speed:1m:60u comms:5m:400u
```

Exit status 1 when a task set is not schedulable. Priorities default to rate-monotonic. The measured mean and jitter of a task's response feed `ComputationDelay` (`scheduler.computation_delay`), so the control loop sees the scheduling effects.

## Limits

Single-clock-domain, periodic-interrupt model: no preemption between tasks, cache or flash wait states, DMA or interrupt latency jitter beyond `ComputationDelay(jitter=...)`.
Peripherals are behavioural models, not register-accurate for any vendor's part.
