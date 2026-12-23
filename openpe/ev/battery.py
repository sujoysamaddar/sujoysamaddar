"""Lithium-ion battery pack model for electric vehicles and stationary storage.

A pack is an open-circuit voltage that follows the state of charge, behind a series resistance (the same
model as the circuit-level ``Battery`` element).  On top of that it gives what a charging station needs:

    pack.max_charge_power()      constant-current / constant-voltage limit at the present SOC and temperature
    pack.charge(p_kw, dt_h)      apply a terminal power (positive charges, negative discharges); returns what
                                 was really accepted, and updates the SOC and the pack temperature

Charging is limited by the C-rate, by the maximum cell voltage (the constant-voltage ceiling), by a taper above
80 % state of charge (down to 15 % of the full current at 100 %, as real charge curves do), and by temperature
derating (cold below 5 degC, hot above 40 degC).
"""
import math

from ..core.batterymodel import cell_ocv


class BatteryPack:
    V_NOM_CELL = 3.7
    TAPER_START = 0.8

    def __init__(self, capacity_kwh, cells=96, soc=0.2, c_rate=1.5, discharge_c_rate=2.0, v_max_cell=4.2,
                 v_min_cell=3.1, r_scale=1.0, eta_charge=0.99, t_amb=25.0, temp=None):
        if capacity_kwh <= 0 or cells < 1:
            raise ValueError("capacity_kwh must be > 0 and cells >= 1")
        self.capacity_kwh, self.cells = float(capacity_kwh), int(cells)
        self.q_ah = self.capacity_kwh * 1000.0 / (self.cells * self.V_NOM_CELL)
        self.r = self.cells * 0.0008 * 60.0 / self.q_ah * r_scale          # pack resistance (ohm)
        self.soc = min(1.0, max(0.0, float(soc)))
        self.c_rate, self.discharge_c_rate = float(c_rate), float(discharge_c_rate)
        self.v_max, self.v_min = v_max_cell * self.cells, v_min_cell * self.cells
        self.eta_charge = float(eta_charge)
        self.t_amb = float(t_amb)
        self.temp = float(t_amb if temp is None else temp)
        self.c_th = self.capacity_kwh / 0.15 * 1000.0                        # J/K (about 1 kJ/kg.K, 0.15 kWh/kg)
        self.ua = self.c_th / (40 * 60.0)                                     # W/K: 40 minute cooling time constant
        self.heat_kwh = 0.0                                                   # resistive loss accumulated (kWh)
        self.throughput_kwh = 0.0                                             # energy through the terminals (kWh)

    # ---------------------------------------------------------------- state functions
    def ocv(self, soc=None):
        return self.cells * cell_ocv(self.soc if soc is None else soc)

    def energy_kwh(self):
        return self.soc * self.capacity_kwh

    def thermal_derate(self, temp=None):
        t = self.temp if temp is None else temp
        if t > 40.0:
            return max(0.0, 1.0 - (t - 40.0) / 20.0)
        if t < 5.0:
            return max(0.25, 1.0 - (5.0 - t) / 15.0 * 0.75)
        return 1.0

    def max_charge_current(self):
        """Charging current limit (A): C-rate, thermal derating and the constant-voltage ceiling."""
        taper = 1.0 if self.soc <= self.TAPER_START else \
            1.0 - 0.85 * (self.soc - self.TAPER_START) / (1.0 - self.TAPER_START)
        i_cc = self.c_rate * self.q_ah * self.thermal_derate() * taper
        i_cv = (self.v_max - self.ocv()) / self.r
        return max(0.0, min(i_cc, i_cv))

    def max_charge_power(self):
        """Largest terminal power (kW) the pack accepts now."""
        i = self.max_charge_current()
        return (self.ocv() + i * self.r) * i / 1000.0

    def max_discharge_power(self):
        """Largest power (kW) the pack can deliver now (C-rate and minimum-voltage limits)."""
        i = min(self.discharge_c_rate * self.q_ah * self.thermal_derate(), (self.ocv() - self.v_min) / self.r)
        i = max(0.0, i)
        return (self.ocv() - i * self.r) * i / 1000.0

    def current_for_power(self, p_kw):
        """Current (A, positive when charging) for a terminal power in kW: solves P = (E + I R) I."""
        p = p_kw * 1000.0
        e = self.ocv()
        if p >= 0:
            return (-e + math.sqrt(e * e + 4.0 * self.r * p)) / (2.0 * self.r)
        disc = e * e + 4.0 * self.r * p          # discharge: P = (E - I R) I with I > 0
        return -(e - math.sqrt(max(disc, 0.0))) / (2.0 * self.r)

    # ---------------------------------------------------------------- stepping
    def charge(self, p_kw, dt_h):
        """Apply ``p_kw`` at the terminals for ``dt_h`` hours (negative = discharge).  Returns the power
        actually exchanged (kW), clipped to what the pack accepts / delivers and to a full or empty pack."""
        if p_kw >= 0:
            p = min(p_kw, self.max_charge_power())
            room = (1.0 - self.soc) * self.q_ah / max(self.eta_charge, 1e-9)       # Ah the pack can still take
            i = self.current_for_power(p)
            if i * dt_h > room:                                                      # do not overfill within the step
                i = room / dt_h if dt_h > 0 else 0.0
        else:
            p = max(p_kw, -self.max_discharge_power())
            i = self.current_for_power(p)                                            # negative
            if -i * dt_h > self.soc * self.q_ah:
                i = -self.soc * self.q_ah / dt_h if dt_h > 0 else 0.0
        v = self.ocv() + i * self.r
        p_real = v * i / 1000.0
        dsoc = (i * self.eta_charge if i > 0 else i) * dt_h / self.q_ah
        self.soc = min(1.0, max(0.0, self.soc + dsoc))
        loss_w = i * i * self.r
        self.heat_kwh += loss_w * dt_h / 1000.0
        self.throughput_kwh += abs(p_real) * dt_h
        dt_s = dt_h * 3600.0
        self.temp += (loss_w - self.ua * (self.temp - self.t_amb)) * dt_s / self.c_th
        return p_real

    def time_to_reach(self, soc_target, max_hours=24.0, dt_min=1.0):
        """Hours to charge from the present SOC to ``soc_target`` at the pack's own limit (a copy is simulated)."""
        sim = BatteryPack(self.capacity_kwh, self.cells, self.soc, self.c_rate, self.discharge_c_rate,
                          self.v_max / self.cells, self.v_min / self.cells, 1.0, self.eta_charge, self.t_amb, self.temp)
        sim.r = self.r
        t = 0.0
        while sim.soc < soc_target - 1e-9 and t < max_hours:
            if sim.charge(sim.max_charge_power(), dt_min / 60.0) <= 1e-9:
                break
            t += dt_min / 60.0
        return t
