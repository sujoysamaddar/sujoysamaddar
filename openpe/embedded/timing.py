"""CPU timing and memory budget of a control schematic on a microcontroller, and the computation delay it causes.

    from openpe.embedded import timing
    mcu = timing.get_mcu("generic-cortex-m4f-168MHz")
    est = timing.estimate(control_circuit, mcu, fixed=False)
    est.cycles, est.time_s(mcu), est.cpu_load(mcu, ts=50e-6), est.ram_bytes, est.flash_bytes
    print(timing.report(control_circuit, mcu, ts=50e-6))            # per-block table, CPU load, verdict
    plant.add(timing.ComputationDelay("duty_d", "duty", latency=est.time_s(mcu)))   # the controller's real latency inside the loop

The numbers are **estimates** from a table of typical instruction costs per core family (:data:`MCUS`) and an operation count per block, plus a fixed
interrupt entry / exit and I/O overhead.  They are good to within a factor of about two for planning (does a 100 kHz loop fit a Cortex-M0?), not for sign-off:
measure the real execution time with a cycle counter on the target.  Add your own :class:`Mcu` for another part.
"""
from dataclasses import dataclass, field

from ..controls import blocks as ctl
from ..controls.blocks import Block


@dataclass
class Mcu:
    name: str
    clock_hz: float
    has_fpu: bool
    ram_kb: float
    flash_kb: float
    cyc_fadd: float            # single-precision float operations (hardware FPU or software library)
    cyc_fmul: float
    cyc_fdiv: float
    cyc_ftrig: float           # sin / cos
    cyc_fsqrt: float
    cyc_iadd: float            # 32-bit integer operations
    cyc_imul: float
    cyc_idiv: float
    cyc_mem: float = 1.0       # one load or store
    isr_overhead: int = 40     # interrupt entry + exit + context save
    io_cycles: int = 30        # per ADC read or PWM write
    word_bits: int = 32
    note: str = ""


MCUS = {m.name: m for m in (
    Mcu("generic-cortex-m4f-168MHz", 168e6, True, 192, 1024, 1, 1, 14, 90, 14, 1, 1, 12, 1, 40, 30, 32,
        "typical Cortex-M4F: single-cycle FPU add / multiply, iterative divide and square root, software sin / cos"),
    Mcu("generic-c2000-200MHz", 200e6, True, 204, 1024, 1, 1, 10, 30, 10, 1, 1, 20, 1, 30, 20, 32,
        "typical C2000-class DSP with FPU and hardware trigonometric / divide assistance"),
    Mcu("generic-cortex-m0-48MHz", 48e6, False, 8, 64, 55, 65, 190, 900, 250, 1, 1, 60, 2, 50, 40, 32,
        "typical Cortex-M0 without FPU: software floating point, no hardware divide"),
    Mcu("generic-cortex-m7-480MHz", 480e6, True, 1024, 2048, 1, 1, 14, 70, 14, 1, 1, 12, 1, 36, 25, 32,
        "typical Cortex-M7: dual-issue core, double-precision FPU, cache"),
    Mcu("generic-8bit-16MHz", 16e6, False, 2, 32, 120, 150, 400, 1800, 500, 6, 40, 200, 3, 60, 60, 8,
        "typical 8-bit AVR-class core: software float and multi-cycle integer multiply"),
)}


def get_mcu(name):
    try:
        return MCUS[name]
    except KeyError:
        raise KeyError(f"unknown MCU {name!r}; known: {', '.join(MCUS)}") from None


# (adds, multiplies, divides, trig, sqrt, memory accesses, state words) per block step, in operations of the working arithmetic
_COSTS = {
    ctl.Constant: (0, 0, 0, 0, 0, 1, 0), ctl.Gain: (0, 1, 0, 0, 0, 2, 0), ctl.Sum: (1, 0, 0, 0, 0, 3, 0), ctl.Product: (0, 1, 0, 0, 0, 3, 0),
    ctl.Divide: (0, 0, 1, 0, 0, 3, 0), ctl.Abs: (0, 0, 0, 0, 0, 2, 0), ctl.Limiter: (2, 0, 0, 0, 0, 3, 0), ctl.PI: (3, 2, 0, 0, 0, 6, 2),
    ctl.PID: (5, 4, 0, 0, 0, 10, 3), ctl.Integrator: (2, 1, 0, 0, 0, 4, 2), ctl.UnitDelay: (0, 0, 0, 0, 0, 2, 1), ctl.LowPass: (2, 2, 0, 0, 0, 6, 1),
    ctl.TransferFunction: (4, 4, 0, 0, 0, 10, 2), ctl.PR: (6, 6, 0, 0, 0, 14, 4), ctl.Comparator: (1, 0, 0, 0, 0, 3, 1),
    ctl.SVPWM: (6, 1, 0, 0, 0, 10, 0), ctl.ABCtoDQ: (6, 8, 0, 2, 0, 10, 0), ctl.DQtoABC: (3, 6, 0, 2, 0, 8, 0),
    ctl.SampleHold: (0, 0, 0, 0, 0, 3, 1), ctl.PWM: (0, 0, 0, 0, 0, 2, 0), ctl.VoltageSensor: (0, 1, 0, 0, 0, 1, 0), ctl.CurrentSensor: (0, 1, 0, 0, 0, 1, 0),
    ctl.ProbeSensor: (0, 1, 0, 0, 0, 1, 0), ctl.SOGI: (4, 6, 0, 0, 0, 12, 2), ctl.MovingAverage: (2, 1, 0, 0, 0, 6, 8), ctl.RMSMeter: (2, 2, 0, 0, 1, 6, 4),
    ctl.MPPT: (6, 3, 1, 0, 0, 14, 5), ctl.PeakCurrentMode: (2, 1, 0, 0, 0, 5, 2), ctl.PLL: (6, 6, 0, 2, 0, 14, 4),
}
_DEFAULT = (2, 2, 0, 0, 0, 6, 1)
_BYTES_PER_OP = 6                    # typical code size per arithmetic operation including loads / stores around it


@dataclass
class BlockEstimate:
    name: str
    kind: str
    cycles: float
    state_words: int
    code_bytes: int


@dataclass
class Estimate:
    mcu: Mcu
    blocks: list = field(default_factory=list)
    overhead_cycles: float = 0.0
    fixed: bool = False

    @property
    def cycles(self):
        return self.overhead_cycles + sum(b.cycles for b in self.blocks)

    def time_s(self, mcu=None):
        return self.cycles / (mcu or self.mcu).clock_hz

    def cpu_load(self, mcu=None, ts=None):
        """Fraction of the CPU used by the control interrupt at sampling period ``ts`` (1.0 = fully busy)."""
        return self.time_s(mcu) / ts

    @property
    def ram_bytes(self):
        return sum(b.state_words for b in self.blocks) * (self.mcu.word_bits // 8 if self.fixed else 4) + 64

    @property
    def flash_bytes(self):
        return sum(b.code_bytes for b in self.blocks) + 256

    def max_sample_rate(self, headroom=0.7):
        """Highest control rate (Hz) that keeps the CPU below ``headroom`` of its capacity."""
        return headroom / self.time_s()


def estimate(control, mcu, fixed=False):
    """Cycle, RAM and flash estimate of one control-interrupt execution of ``control``'s blocks on ``mcu`` (``fixed=True``: Q-format integers)."""
    est = Estimate(mcu, fixed=fixed)
    est.overhead_cycles = mcu.isr_overhead
    for b in control.blocks:
        a, m, d, tr, sq, mem, st = _COSTS.get(type(b), _DEFAULT)
        if isinstance(b, (ctl.VoltageSensor, ctl.CurrentSensor, ctl.ProbeSensor)):
            est.overhead_cycles += mcu.io_cycles                       # ADC read
        if isinstance(b, ctl.PWM):
            est.overhead_cycles += mcu.io_cycles                       # compare-register write
        if fixed:
            cyc = a * mcu.cyc_iadd + m * (mcu.cyc_imul + 2 * mcu.cyc_iadd) + d * mcu.cyc_idiv + tr * 30 * mcu.cyc_imul + sq * 40 * mcu.cyc_imul
            if mcu.word_bits < 32:
                cyc *= (32 // mcu.word_bits) ** 2                      # multi-word arithmetic on a narrow core
        else:
            cyc = a * mcu.cyc_fadd + m * mcu.cyc_fmul + d * mcu.cyc_fdiv + tr * mcu.cyc_ftrig + sq * mcu.cyc_fsqrt
        cyc += mem * mcu.cyc_mem
        est.blocks.append(BlockEstimate(b.outputs[0], type(b).__name__, cyc, st, int((a + m + d + tr * 8 + sq * 4 + mem) * _BYTES_PER_OP)))
    return est


def report(control, mcu, ts, fixed=False):
    est = estimate(control, mcu, fixed)
    lines = [f"{mcu.name}: {mcu.clock_hz / 1e6:.0f} MHz, {'fixed-point' if fixed else 'floating-point'} control loop at {1 / ts / 1e3:.1f} kHz",
             f"{'block':<16}{'type':<18}{'cycles':>8}"]
    for b in est.blocks:
        lines.append(f"{b.name:<16}{b.kind:<18}{b.cycles:8.0f}")
    load = est.cpu_load(ts=ts)
    verdict = "OK" if load < 0.7 else "TIGHT (above 70 %)" if load < 1.0 else "DOES NOT FIT"
    lines += [f"{'interrupt + I/O':<34}{est.overhead_cycles:8.0f}", f"total {est.cycles:.0f} cycles = {est.time_s() * 1e6:.2f} us, CPU load {100 * load:.1f} % -> {verdict}",
              f"RAM {est.ram_bytes} B of {mcu.ram_kb * 1024:.0f} B, flash {est.flash_bytes} B of {mcu.flash_kb * 1024:.0f} B; maximum control rate at 70 % load {est.max_sample_rate() / 1e3:.1f} kHz"]
    if est.ram_bytes > mcu.ram_kb * 1024 or est.flash_bytes > mcu.flash_kb * 1024:
        lines.append("MEMORY BUDGET EXCEEDED")
    return "\n".join(lines)


class ComputationDelay(Block):
    """Models the time the firmware needs between reading the sensors and updating the PWM registers: the output follows the input ``latency`` seconds
    late (sample-accurate, linear interpolation between the two nearest samples for a fractional step), with optional random ``jitter`` (RMS, s)."""

    def __init__(self, out, inp, latency, jitter=0.0, seed=0, ic=0.0):
        super().__init__(out, inp)
        self.latency, self.jitter, self.seed, self.ic = float(latency), float(jitter), int(seed), float(ic)

    def init(self, ctx):
        import numpy as np
        self.rng = np.random.default_rng(self.seed)
        self.hist = [(-1e9, self.ic)]

    def step(self, u, ctx):
        self.hist.append((ctx.t, u[0]))
        lat = max(self.latency + (self.rng.normal(0.0, self.jitter) if self.jitter else 0.0), 0.0)
        tq = ctx.t - lat
        h = self.hist
        while len(h) > 2 and h[1][0] <= tq - 4 * ctx.dt:
            h.pop(0)
        if tq <= h[0][0]:
            return h[0][1]
        for k in range(len(h) - 1, 0, -1):
            if h[k - 1][0] <= tq:
                t0, y0 = h[k - 1]
                t1, y1 = h[k]
                if t1 == t0:
                    return y1
                return y0 + (y1 - y0) * min((tq - t0) / (t1 - t0), 1.0)
        return h[0][1]


def delay_phase_margin_loss(latency, crossover_hz, sample_period=None):
    """Phase (degrees) a computation delay plus the zero-order hold takes away at the loop crossover frequency: 360 f (latency + Ts / 2)."""
    return 360.0 * crossover_hz * (latency + (sample_period or 0.0) / 2.0)
