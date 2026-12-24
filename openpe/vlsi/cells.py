"""Standard-cell timing / area / power model from logical effort.

    lib = CellLib(tech.get("65nm"))
    lib.delay("NAND2", size=2, c_load=10e-15)         # seconds
    lib.cell("NAND2").g, .p, .area_nand2, lib.input_cap("NAND2", size=2)

A cell's delay is ``tau * (p + g * C_load / C_in)`` where ``tau`` is the process delay unit (:attr:`Technology.tau`), ``p`` the parasitic delay and ``g`` the logical effort
(Sutherland, Sproull, Harris: *Logical Effort*).  ``size`` scales drive and input capacitance together.  Flip-flops carry clock-to-Q, setup and hold in units of tau.
Areas are in NAND2-equivalents (times ``Technology.nand2_area_um2`` for um^2), leakage in units of a minimum inverter's leakage.  Numbers are generic.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Cell:
    name: str
    inputs: int
    g: float                  # logical effort (per input)
    p: float                  # parasitic delay (tau)
    cin_unit: float           # input capacitance of a size-1 cell, in unit-inverter input capacitances
    area_nand2: float
    leak: float               # relative leakage of a size-1 cell (unit inverter = 1)
    func: str = ""            # boolean function: 'not', 'and', 'or', 'nand', 'nor', 'xor', 'xnor', 'buf'
    sequential: bool = False


CELLS = {c.name: c for c in (
    Cell("INV", 1, 1.0, 1.0, 1.0, 0.67, 1.0, "not"),
    Cell("BUF", 1, 1.0, 2.0, 1.0, 1.0, 2.0, "buf"),
    Cell("NAND2", 2, 4 / 3, 2.0, 4 / 3, 1.0, 1.6, "nand"),
    Cell("NAND3", 3, 5 / 3, 3.0, 5 / 3, 1.5, 2.3, "nand"),
    Cell("NAND4", 4, 2.0, 4.0, 2.0, 2.0, 3.0, "nand"),
    Cell("NOR2", 2, 5 / 3, 2.0, 5 / 3, 1.0, 1.7, "nor"),
    Cell("NOR3", 3, 7 / 3, 3.0, 7 / 3, 1.5, 2.6, "nor"),
    Cell("AND2", 2, 4 / 3, 3.0, 4 / 3, 1.5, 2.6, "and"),
    Cell("AND3", 3, 5 / 3, 4.0, 5 / 3, 2.0, 3.3, "and"),
    Cell("OR2", 2, 5 / 3, 3.0, 5 / 3, 1.5, 2.7, "or"),
    Cell("OR3", 3, 7 / 3, 4.0, 7 / 3, 2.0, 3.6, "or"),
    Cell("XOR2", 2, 4.0, 4.0, 4.0, 2.5, 4.5, "xor"),
    Cell("XNOR2", 2, 4.0, 4.0, 4.0, 2.5, 4.5, "xnor"),
    Cell("DFF", 1, 1.0, 3.0, 2.0, 4.5, 8.0, "", True),
)}

DFF_SETUP_TAU = 2.0
DFF_HOLD_TAU = 0.5
DFF_CLK_TO_Q_P = 3.0        # parasitic part of clock-to-Q (tau); the load-dependent part follows the usual formula with g = 1


def cell_for(func, n_inputs):
    """Library cell implementing a primitive with ``n_inputs`` inputs (the 'func' names are the Verilog primitives)."""
    if func in ("not", "buf"):
        return CELLS["INV" if func == "not" else "BUF"]
    name = {"and": "AND", "or": "OR", "nand": "NAND", "nor": "NOR", "xor": "XOR", "xnor": "XNOR"}[func] + str(n_inputs)
    if name not in CELLS:
        raise KeyError(f"no library cell {name}: decompose wide gates into {name[:-1]}2 / 3 trees")
    return CELLS[name]


class CellLib:
    def __init__(self, tech):
        self.tech = tech
        self.tau = tech.tau
        self.c_unit = tech.c_gate_unit              # input capacitance of the unit inverter (F)

    def cell(self, name):
        return CELLS[name]

    def input_cap(self, name, size=1.0):
        return CELLS[name].cin_unit * size * self.c_unit

    def delay(self, name, size=1.0, c_load=0.0):
        c = CELLS[name]
        return self.tau * (c.p + c.g * c_load / (c.cin_unit * size * self.c_unit)) if not c.sequential else self.clk_to_q(size, c_load)

    def clk_to_q(self, size=1.0, c_load=0.0):
        return self.tau * (DFF_CLK_TO_Q_P + 1.0 * c_load / (size * self.c_unit))

    def setup(self):
        return DFF_SETUP_TAU * self.tau

    def hold(self):
        return DFF_HOLD_TAU * self.tau

    def area_um2(self, name, size=1.0):
        return CELLS[name].area_nand2 * size ** 0.7 * self.tech.nand2_area_um2      # area grows slower than drive (shared diffusion / routing)

    def energy_fj(self, name, size=1.0):
        """Switching energy of the cell's own internal + output-diffusion capacitance for one output transition (fJ)."""
        c = CELLS[name]
        return (c.p * 0.5 + 1.0) * size * self.c_unit * self.tech.vdd ** 2 * 1e15 * 0.5
