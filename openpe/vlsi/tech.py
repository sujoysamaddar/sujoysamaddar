"""Generic CMOS technology nodes (illustrative, from public scaling trends; **not** any foundry's data).

    from openpe.vlsi import tech
    t = tech.get("65nm")
    t.vdd, t.vth, t.idsat_n, t.cg, t.fo4_ps, t.gate_density_per_mm2

Each node lists supply, threshold, drive current per micron of width, gate capacitance per micron, wire resistance / capacitance per micron and the
velocity-saturation index of the alpha-power-law MOSFET model.  Derived figures (FO4 inverter delay, gate density, dynamic energy per gate, leakage
per gate, the wire length at which RC delay equals one gate delay) are computed from those, so the scaling trends (Dennard scaling and its end,
leakage growth, interconnect-dominated delay) can be explored consistently.  Treat absolute numbers as +-30 % illustrations.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Technology:
    name: str
    lmin_um: float             # minimum gate length
    vdd: float                 # nominal supply (V)
    vth: float                 # threshold voltage (V)
    alpha: float               # velocity-saturation index of the alpha-power law (2 = long channel, 1 = fully saturated)
    idsat_n: float             # NMOS saturation current at Vgs = Vdd (uA per um of width)
    idsat_p: float             # PMOS
    cg: float                  # gate + overlap + junction capacitance seen by a driver (fF per um of width)
    wire_r: float              # local-metal resistance (ohm per um)
    wire_c: float              # local-metal capacitance (fF per um)
    cell_height_tracks: int = 9
    pitch_um: float | None = None     # contacted poly pitch
    lambda_clm: float = 0.1    # channel-length modulation (1/V)
    ioff_na_um: float = 1.0    # off-state leakage per um of width at Vgs = 0, Vds = Vdd, 25 C (nA/um), high-performance flavour

    @property
    def w_unit(self):
        """Width of a minimum-size NMOS used by the cell models (um): 4 x Lmin."""
        return 4.0 * self.lmin_um

    @property
    def ion_per_um_a(self):
        return self.idsat_n * 1e-6

    @property
    def r_on_n(self):
        """Effective switching resistance of a unit NMOS (ohm): 0.75 Vdd / Idsat (the usual average over the swing)."""
        return 0.75 * self.vdd / (self.idsat_n * 1e-6 * self.w_unit)

    @property
    def c_gate_unit(self):
        """Input capacitance of a unit inverter (NMOS w_unit + PMOS 2 w_unit), farad."""
        return self.cg * 1e-15 * 3.0 * self.w_unit

    @property
    def tau(self):
        """Delay unit of logical effort (s): R_on C_in of a unit inverter times 0.4.  The factor is calibrated against the transistor-level FO4 measurement of
        :func:`openpe.vlsi.cmos.fo4_delay` (the 0.75 Vdd / Idsat average resistance overestimates the 50 % delay of a velocity-saturated device); the test suite
        keeps the two within 35 %."""
        return 0.4 * self.r_on_n * self.c_gate_unit

    @property
    def fo4_ps(self):
        """Fan-out-of-4 inverter delay: tau (parasitic 1 + effort 4) ~ 5 tau (ps)."""
        return 5.0 * self.tau * 1e12

    @property
    def gate_pitch_um(self):
        return self.pitch_um if self.pitch_um else 4.0 * self.lmin_um

    @property
    def nand2_area_um2(self):
        return (3.0 * self.gate_pitch_um) * (self.cell_height_tracks * 2.5 * self.lmin_um * (1.0 if self.lmin_um > 0.04 else 1.2))

    @property
    def gate_density_per_mm2(self):
        """NAND2-equivalent gates per mm^2 at 60 % utilisation."""
        return 0.6 * 1e6 / self.nand2_area_um2

    @property
    def energy_per_switch_fj(self):
        """Dynamic energy of one NAND2-equivalent transition driving a fan-out of 3: C V^2 (fJ)."""
        c = 3.0 * self.c_gate_unit + 0.5 * self.c_gate_unit
        return c * self.vdd ** 2 * 1e15

    @property
    def unit_inverter_leakage_a(self):
        """Leakage of a unit inverter (A): the off device's current, NMOS w_unit when the output is high and PMOS 2 w_unit when low, averaged."""
        return self.ioff_na_um * 1e-9 * 1.5 * self.w_unit

    def wire_critical_length_um(self):
        """Length at which a distributed RC wire's delay 0.38 R C L^2 equals one FO4 delay: beyond it interconnect, not gates, sets the speed."""
        return math.sqrt(self.fo4_ps * 1e-12 / (0.38 * self.wire_r * self.wire_c * 1e-15))


_NODES = (
    Technology("180nm", 0.18, 1.8, 0.45, 1.5, 600, 270, 1.6, 0.12, 0.20, ioff_na_um=0.02),
    Technology("130nm", 0.13, 1.2, 0.35, 1.4, 800, 350, 1.3, 0.25, 0.20, ioff_na_um=0.3),
    Technology("90nm", 0.09, 1.0, 0.30, 1.3, 900, 400, 1.1, 0.45, 0.19, ioff_na_um=2),
    Technology("65nm", 0.065, 1.0, 0.30, 1.3, 1000, 450, 1.0, 0.80, 0.19, ioff_na_um=10),
    Technology("45nm", 0.045, 1.0, 0.30, 1.25, 1100, 550, 0.9, 1.5, 0.18, ioff_na_um=30),
    Technology("28nm", 0.028, 0.9, 0.30, 1.2, 1200, 600, 0.8, 2.5, 0.18, ioff_na_um=50),
    Technology("14nm", 0.020, 0.8, 0.30, 1.2, 1400, 1100, 0.7, 5.0, 0.17, ioff_na_um=60),
    Technology("7nm", 0.016, 0.75, 0.30, 1.15, 1500, 1300, 0.6, 12.0, 0.17, ioff_na_um=70),
)
NODES = {t.name: t for t in _NODES}


def get(name):
    try:
        return NODES[name]
    except KeyError:
        raise KeyError(f"unknown node {name!r}; available: {', '.join(NODES)}") from None


def scaling_table(names=None):
    """Rows of derived figures per node (for the scaling discussion): node, Vdd, FO4 (ps), gates/mm^2 (millions), energy/switch (fJ), critical wire length (um)."""
    return [(t.name, t.vdd, t.fo4_ps, t.gate_density_per_mm2 / 1e6, t.energy_per_switch_fj, t.wire_critical_length_um())
            for t in (get(n) for n in (names or NODES))]
