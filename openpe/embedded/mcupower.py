"""Microcontroller energy and battery-life estimate from an activity profile.

    p = McuPower(v_dd=3.3, i_run_ma_per_mhz=0.12, i_sleep_ua=3.0, i_deep_ua=0.4, wake_energy_uj=2.0)
    life = p.battery_life_days(clock_mhz=48, active_fraction=0.03, wakeups_per_s=100, peripherals_ma=0.2, battery_mah=1000)
    p.average_current_ua(...)                    # time-weighted over run, sleep and the wake-up cost
    p.best_clock(cycles_per_period=20_000, period_s=0.01, clocks=[8, 16, 48, 96])      # lowest-energy clock that still meets the deadline

Run current scales with clock frequency, sleep currents are fixed, every wake-up costs a fixed energy.  Running fast and sleeping longer ("race to idle") wins whenever the sleep current is small
compared with the run current per MHz, which ``best_clock`` evaluates directly.  Defaults describe a generic low-power Cortex-M class part, not a datasheet: replace them with your device's figures.
"""
from dataclasses import dataclass


@dataclass
class McuPower:
    v_dd: float = 3.3
    i_run_ma_per_mhz: float = 0.12
    i_static_ma: float = 0.3             # clock-independent run current (regulators, flash, oscillator)
    i_sleep_ua: float = 3.0
    i_deep_ua: float = 0.4
    wake_energy_uj: float = 2.0
    wake_time_us: float = 8.0

    def run_current_ma(self, clock_mhz):
        return self.i_static_ma + self.i_run_ma_per_mhz * clock_mhz

    def average_current_ua(self, clock_mhz, active_fraction, wakeups_per_s=0.0, peripherals_ma=0.0, deep_sleep=False):
        if not 0.0 <= active_fraction <= 1.0:
            raise ValueError("active_fraction must be between 0 and 1")
        i_sleep = self.i_deep_ua if deep_sleep else self.i_sleep_ua
        i_run = (self.run_current_ma(clock_mhz) + peripherals_ma) * 1000.0
        wake_ua = self.wake_energy_uj * wakeups_per_s / self.v_dd                       # uJ/s = uW -> uA
        return active_fraction * i_run + (1.0 - active_fraction) * i_sleep + wake_ua

    def battery_life_days(self, battery_mah, **kw):
        return battery_mah * 1000.0 / self.average_current_ua(**kw) / 24.0

    def energy_per_period_uj(self, clock_mhz, cycles, period_s, peripherals_ma=0.0, deep_sleep=False):
        t_run = cycles / (clock_mhz * 1e6)
        if t_run + self.wake_time_us * 1e-6 > period_s:
            return None
        i_sleep = self.i_deep_ua if deep_sleep else self.i_sleep_ua
        e_run = (self.run_current_ma(clock_mhz) + peripherals_ma) * 1e-3 * self.v_dd * t_run * 1e6
        e_sleep = i_sleep * 1e-6 * self.v_dd * (period_s - t_run) * 1e6
        return e_run + e_sleep + self.wake_energy_uj

    def best_clock(self, cycles_per_period, period_s, clocks, peripherals_ma=0.0):
        """(clock MHz, energy per period in uJ) with the lowest energy among ``clocks`` that finish the work within the period; ``None`` if none does."""
        best = None
        for c in clocks:
            e = self.energy_per_period_uj(c, cycles_per_period, period_s, peripherals_ma)
            if e is not None and (best is None or e < best[1]):
                best = (c, e)
        return best
