"""Traction-motor torque envelope and efficiency map for a permanent-magnet synchronous machine (surface or interior magnets) with its inverter.

    m = TractionMotor.preset("pmsm-100kW")
    m.max_torque(w_rad_s)                 # N m available at that mechanical speed (current and voltage limits, field weakening)
    m.base_speed_rpm, m.max_speed_rpm, m.peak_power_kw
    m.efficiency(torque, w_rad_s)         # motor + inverter, motoring (T > 0) or generating (T < 0)
    m.loss_w(torque, w_rad_s)

Model.  dq-frame machine, ``Te = 1.5 p (psi iq + (Ld - Lq) id iq)``, constraints ``id^2 + iq^2 <= Imax^2`` and ``we^2 ((Ld id + psi)^2 + (Lq iq)^2) <= Vmax^2`` (stator resistance drop
neglected), solved on a grid of current magnitude and angle for every speed: that gives the maximum-torque-per-ampere region, the field-weakening region and the
power-limited region at high speed.  At each torque and speed the current vector with the lowest total loss that meets the voltage limit is taken (copper, iron, inverter
conduction and switching, and mechanical friction / windage).  Loss coefficients are generic defaults (copper from ``rs``, iron ``~ we^1.5 psi_s^2``, inverter from device
parameters) and the numbers are those of a typical design of the stated rating, not of a particular product; replace the fields with measured data for a real motor.
Temperature effects (magnet flux and resistance drift) are not modelled.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class TractionMotor:
    name: str
    p: int                    # pole pairs
    psi: float                # magnet flux linkage (Wb, peak)
    ld: float                 # d- and q-axis inductances (H); lq > ld for interior magnets
    lq: float
    rs: float                 # phase resistance (ohm)
    i_max: float              # peak phase current limit (A)
    vdc: float                # DC-link voltage (V)
    k_iron: float = 0.0       # iron-loss coefficient: P_fe = k_iron * we^1.5 * psi_s^2 (W, with we in rad/s)
    k_fric: float = 0.0       # mechanical loss: k_fric * w_m^2 (W)
    inv_v0: float = 0.8       # inverter device threshold voltage (V)
    inv_r: float = 3e-3       # inverter device on-resistance (ohm)
    inv_ksw: float = 5e-6     # switching loss: P = ksw * Vdc * I_peak (W per V A), fsw folded in
    w_max_rpm: float = 12000.0

    def __post_init__(self):
        self.v_max = 0.95 * self.vdc / math.sqrt(3.0)            # peak phase voltage with 5 % margin (space-vector modulation)
        self._build()

    # ------------------------------------------------------------------------------------------ construction
    @classmethod
    def preset(cls, name):
        try:
            return _PRESETS[name]()
        except KeyError:
            raise KeyError(f"unknown motor {name!r}; presets: {', '.join(_PRESETS)}") from None

    def _grid(self, w):
        """Candidate (id, iq, torque, voltage-feasible, total loss) arrays at mechanical speed ``w`` (rad/s)."""
        i = np.linspace(0.0, self.i_max, 90)[:, None]
        beta = np.linspace(0.0, math.radians(100.0), 120)[None, :]       # angle from the q axis towards -d
        idq = -i * np.sin(beta)
        iqq = i * np.cos(beta)
        te = 1.5 * self.p * (self.psi * iqq + (self.ld - self.lq) * idq * iqq)
        we = self.p * w
        fd, fq = self.ld * idq + self.psi, self.lq * iqq
        psi_s = np.hypot(fd, fq)
        v = we * psi_s
        ok = v <= self.v_max + 1e-9
        loss = (1.5 * self.rs * i ** 2 + self.k_iron * abs(we) ** 1.5 * psi_s ** 2 + self.k_fric * w ** 2
                + 3.0 * (self.inv_v0 * (2.0 / math.pi) * i + 0.5 * self.inv_r * i ** 2) + self.inv_ksw * self.vdc * i * 3.0)
        return te, ok, loss

    def _build(self):
        self.w_grid = np.linspace(0.0, self.w_max_rpm * 2 * math.pi / 60.0, 70)
        self.t_env = np.zeros_like(self.w_grid)
        for k, w in enumerate(self.w_grid):
            te, ok, _ = self._grid(w)
            self.t_env[k] = te[ok].max() if ok.any() else 0.0
        self.t_peak = float(self.t_env.max())
        self.t_grid = np.linspace(0.0, self.t_peak, 60)
        self.loss_map = np.full((len(self.w_grid), len(self.t_grid)), np.nan)
        for k, w in enumerate(self.w_grid):
            te, ok, loss = self._grid(w)
            te_f, loss_f = te[ok], loss[ok]
            order = np.argsort(te_f)
            te_s, loss_s = te_f[order], loss_f[order]
            # lowest loss among points near each torque target
            for j, t in enumerate(self.t_grid):
                if t > self.t_env[k] + 1e-9:
                    continue
                sel = (te_s >= t - 0.012 * self.t_peak) & (te_s <= t + 0.012 * self.t_peak)
                if sel.any():
                    self.loss_map[k, j] = loss_s[sel].min()
        # fill outside the envelope with the last valid value (callers must respect max_torque)
        for k in range(len(self.w_grid)):
            row = self.loss_map[k]
            if np.isnan(row).all():
                self.loss_map[k] = self.loss_map[k - 1] if k else 0.0
            else:
                good = ~np.isnan(row)
                row[~good] = np.interp(self.t_grid[~good], self.t_grid[good], row[good])

    # ------------------------------------------------------------------------------------------ queries
    @property
    def base_speed_rpm(self):
        """Speed above which the torque envelope starts to fall (end of the constant-torque region)."""
        k = int(np.argmax(self.t_env < 0.985 * self.t_peak))
        return float(self.w_grid[k] * 60 / (2 * math.pi)) if k else self.w_max_rpm

    @property
    def max_speed_rpm(self):
        return self.w_max_rpm

    @property
    def peak_power_kw(self):
        return float(np.max(self.t_env * self.w_grid) / 1000.0)

    def max_torque(self, w):
        return float(np.interp(abs(w), self.w_grid, self.t_env))

    def loss_w(self, torque, w):
        w = min(abs(w), self.w_grid[-1])
        t = min(abs(torque), self.t_peak)
        row = np.array([np.interp(t, self.t_grid, self.loss_map[k]) for k in (np.searchsorted(self.w_grid, w) - 1, np.searchsorted(self.w_grid, w))]
                       if 0 < np.searchsorted(self.w_grid, w) < len(self.w_grid) else [np.interp(t, self.t_grid, self.loss_map[min(np.searchsorted(self.w_grid, w), len(self.w_grid) - 1)])] * 2)
        k = np.searchsorted(self.w_grid, w)
        if 0 < k < len(self.w_grid):
            f = (w - self.w_grid[k - 1]) / (self.w_grid[k] - self.w_grid[k - 1])
            return float(row[0] * (1 - f) + row[1] * f)
        return float(row[0])

    def efficiency(self, torque, w):
        """Motor + inverter efficiency (0..1): output / input when motoring, output (electrical) / input (mechanical) when generating."""
        pm = abs(torque) * abs(w)
        if pm < 1.0:
            return 0.0
        loss = self.loss_w(torque, w)
        return pm / (pm + loss) if torque >= 0 else max(pm - loss, 0.0) / pm


def _pmsm_100kw():
    # interior-magnet traction machine: 4 pole pairs, 360 V DC link; about 100 kW / 290 N m peak, base speed about 3000 rpm
    # (the 50 kW and 200 kW presets land at about 49 kW / 180 N m / 2400 rpm and 190 kW / 440 N m / 4000 rpm)
    return TractionMotor("pmsm-100kW", p=4, psi=0.08, ld=0.00025, lq=0.0005, rs=0.008, i_max=420.0, vdc=360.0,
                         k_iron=4.0e-3, k_fric=2.0e-4, w_max_rpm=14000.0)


def _pmsm_200kw():
    return TractionMotor("pmsm-200kW", p=4, psi=0.08, ld=0.0003, lq=0.0005, rs=0.005, i_max=600.0, vdc=700.0,
                         k_iron=6.0e-3, k_fric=3.0e-4, w_max_rpm=16000.0)


def _pmsm_50kw():
    return TractionMotor("pmsm-50kW", p=4, psi=0.07, ld=0.0004, lq=0.0007, rs=0.015, i_max=300.0, vdc=300.0,
                         k_iron=2.5e-3, k_fric=1.2e-4, w_max_rpm=12000.0)


_PRESETS = {"pmsm-50kW": _pmsm_50kw, "pmsm-100kW": _pmsm_100kw, "pmsm-200kW": _pmsm_200kw}
