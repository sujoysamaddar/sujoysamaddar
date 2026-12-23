"""Optoelectronics design tools: photometry, LED strings and drivers, flicker, illuminance, optical links and photodetector receivers.

    led_resistor(vs=12, vf=3.0, i=20e-3, n=3)                 # series resistor for 3 LEDs on 12 V (E24 value, dissipation, efficiency)
    design_led_array(vs=24, vf=3.05, i_led=0.35, total_current=2.0)   # LEDs per string, strings, ballast
    buck_led_driver(vin=24, vled=9.2, i_led=0.35, fsw=200e3)  # duty, inductor, capacitor for a constant-current buck driver
    flicker_metrics(t, light)                                 # percent flicker, flicker index, frequency, IEEE 1789 risk
    illuminance_map(leds, ...)                                # lux on a plane from an array of Lambertian LEDs, uniformity
    LinkBudget(...)                                           # fibre or free-space optical link: loss budget, margin, reach
    Receiver(resp=0.8, rf=10e3, bw=100e6).sensitivity(ber=1e-9)   # photodetector receiver noise, SNR, BER, minimum power
    tia_design(cin=20e-12, rf=100e3, gbw=100e6)               # transimpedance amplifier: compensation capacitor, bandwidth, noise
    opto_design(vcc=5, ic=2e-3, ctr=0.5)                      # optocoupler input and output resistors with CTR margin

Conventions: powers in watts (dBm helpers provided), wavelengths in nm, angles in degrees, lengths in metres unless the name says km.
The LED light output, forward voltage, thermal behaviour and the photodiode and optocoupler circuit models live in
``openpe.optoelectronics`` (netlist letters O, Z and A); this module is the design and analysis layer around them.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.eseries import nearest
from .optoelectronics import LM_PER_W, eye_v

Q_E = 1.602176634e-19
K_B = 1.380649e-23


# ------------------------------------------------------------------------------------ photometry
def luminous_flux(p_opt_w, wl_nm, lm_per_w=None):
    """Luminous flux (lm) of ``p_opt_w`` watts of (near) monochromatic light; ``lm_per_w`` overrides the photopic value (e.g. 300 for phosphor white)."""
    return (lm_per_w if lm_per_w is not None else LM_PER_W * eye_v(wl_nm)) * p_opt_w


def watts_from_lumens(lm, wl_nm, lm_per_w=None):
    k = lm_per_w if lm_per_w is not None else LM_PER_W * eye_v(wl_nm)
    if k < 1e-3:
        raise ValueError(f"{wl_nm} nm is outside the visible range: no luminous flux")
    return lm / k


def dbm(p_w):
    return 10.0 * math.log10(max(p_w, 1e-300) / 1e-3)


def from_dbm(d):
    return 1e-3 * 10.0 ** (d / 10.0)


def led_point(color="red", current=20e-3, tj=25.0, **kw):
    """Operating point of an LED at a forward current, from the circuit model: dict of vf, p_elec, p_opt, lumen, efficacy (lm/W), wall-plug efficiency."""
    from .optoelectronics import LED
    d = LED("D", "a", "k", color=color, **kw)
    vt = d.n * d.vt25
    vd = vt * math.log(current / d.is_25 + 1.0) - d.tc_vf * (tj - 25.0)
    vf = vd + current * d.rs
    p_el = vf * current
    d.tj = tj
    p_opt = d.optical_power(current, tj)
    lm = d.lm_per_w * p_opt
    return {"vf": vf, "p_elec": p_el, "p_opt": p_opt, "lumen": lm, "efficacy": lm / p_el if p_el else 0.0, "wallplug": p_opt / p_el if p_el else 0.0,
            "wl": d.wl}


# ------------------------------------------------------------------------------------ LED strings and drivers
def led_resistor(vs, vf, i, n=1, series="E24"):
    """Series resistor for ``n`` LEDs in series from a supply ``vs``: exact value, the nearest standard value, its dissipation and the
    efficiency (LED power over supply power)."""
    drop = vs - n * vf
    if drop <= 0:
        raise ValueError(f"the supply ({vs:g} V) must exceed the LED voltage ({n * vf:g} V)")
    r = drop / i
    r_std = nearest(r, series)
    i_act = drop / r_std
    return {"r": r, "r_std": r_std, "i_actual": i_act, "p_resistor": i_act ** 2 * r_std, "p_led": n * vf * i_act,
            "efficiency": n * vf / vs, "drop": drop}


def design_led_array(vs, vf, i_led, total_current=None, n_leds=None, headroom=0.5, series="E24"):
    """Arrange LEDs for a supply: how many in series (leaving ``headroom`` volts for the ballast or driver), how many strings give
    ``total_current`` (or ``n_leds`` in all), and the ballast resistor per string."""
    n_ser = max(int((vs - headroom) // vf), 1)
    if total_current is not None:
        strings = max(int(round(total_current / i_led)), 1)
    elif n_leds is not None:
        strings = max(int(round(n_leds / n_ser)), 1)
    else:
        strings = 1
    res = led_resistor(vs, vf, i_led, n_ser, series) if vs - n_ser * vf > 0.05 else None
    return {"series": n_ser, "strings": strings, "leds": n_ser * strings, "current_total": strings * i_led,
            "ballast": res, "efficiency": n_ser * vf / vs, "p_led": n_ser * strings * vf * i_led}


def buck_led_driver(vin, vled, i_led, fsw=200e3, ripple=0.3, vripple_pp=None, eff=0.93):
    """Constant-current buck driver for an LED string of ``vled`` volts: duty ratio, inductor for ``ripple`` (peak-to-peak as a fraction of the LED
    current), the sense resistor for a 200 mV reference and, for an output capacitor, the capacitance that keeps the LED current ripple down
    given the LED dynamic resistance."""
    if vled >= vin:
        raise ValueError("a buck driver needs vin above the LED string voltage")
    d = vled / (vin * eff)
    di = ripple * i_led
    ind = (vin - vled) * d / (fsw * di)
    r_sense = 0.2 / i_led
    return {"duty": d, "L": ind, "ripple_a": di, "r_sense": r_sense, "p_sense": 0.2 * i_led, "p_led": vled * i_led,
            "p_in": vled * i_led / eff, "i_peak": i_led + di / 2.0}


# ------------------------------------------------------------------------------------ flicker
def flicker_metrics(t, light, window=None):
    """Flicker of a light waveform (luminous flux or intensity against time): percent flicker 100 (max - min) / (max + min), flicker index (area above
    the mean over the total area), the dominant frequency, and the IEEE 1789-2015 assessment.  ``window`` = (t0, t1) restricts the analysis to a
    settled interval."""
    t, y = np.asarray(t, float), np.asarray(light, float)
    if window:
        m = (t >= window[0]) & (t <= window[1])
        t, y = t[m], y[m]
    if len(t) < 8:
        raise ValueError("not enough samples in the analysis window")
    hi, lo = float(y.max()), float(y.min())
    pct = 100.0 * (hi - lo) / (hi + lo) if hi + lo > 0 else 0.0
    mean = float(np.trapezoid(y, t) / (t[-1] - t[0]))
    above = np.clip(y - mean, 0.0, None)
    area_total = float(np.trapezoid(y, t))
    fi = float(np.trapezoid(above, t) / area_total) if area_total > 0 else 0.0
    tu = np.linspace(t[0], t[-1], len(t))
    yu = np.interp(tu, t, y) - mean
    spec = np.abs(np.fft.rfft(yu * np.hanning(len(yu))))
    freqs = np.fft.rfftfreq(len(yu), (tu[-1] - tu[0]) / (len(tu) - 1))
    f = float(freqs[1 + int(np.argmax(spec[1:]))]) if len(spec) > 2 and spec[1:].max() > 1e-12 * max(mean, 1e-30) else 0.0
    return {"percent": pct, "index": fi, "frequency": f, "mean": mean, "ieee1789": ieee1789_risk(pct, f)}


def ieee1789_risk(percent, freq):
    """IEEE 1789-2015 recommended practice: modulation below 0.025 x f (f < 90 Hz) or 0.08 x f (90 Hz to 1.25 kHz) is low risk; below 0.01 x f (f < 90 Hz)
    or 0.0333 x f is 'no observable effect'; above 1.25 kHz there is no limit."""
    if percent <= 0.01:
        return "no observable effect"
    if freq <= 0:
        return "constant light" if percent < 1 else "very slow modulation"
    if freq > 1250:
        return "no observable effect (above 1.25 kHz)"
    low, none = (0.025 * freq, 0.01 * freq) if freq < 90 else (0.08 * freq, 0.0333 * freq)
    return "no observable effect" if percent <= none else "low risk" if percent <= low else "above the recommended limit"


# ------------------------------------------------------------------------------------ illumination
def lambertian_order(half_angle_deg):
    """Order m of the generalised Lambertian pattern cos^m(theta) from the half-intensity angle."""
    return -math.log(2.0) / math.log(math.cos(math.radians(half_angle_deg)))


def luminous_intensity(flux_lm, half_angle_deg):
    """On-axis luminous intensity (cd) of a source with a Lambertian pattern of the given half-angle."""
    m = lambertian_order(half_angle_deg)
    return flux_lm * (m + 1.0) / (2.0 * math.pi)


def illuminance_map(leds, x_range=(-2.0, 2.0), y_range=(-2.0, 2.0), n=41, z=0.0):
    """Illuminance (lux) on a horizontal plane at height ``z`` from LEDs pointing straight down.  ``leds`` is a list of dicts with x, y, height (m above the
    plane's origin level), flux (lm), half_angle (deg).  Returns grid arrays and the uniformity figures."""
    xs, ys = np.linspace(*x_range, n), np.linspace(*y_range, n)
    X, Y = np.meshgrid(xs, ys)
    E = np.zeros_like(X)
    for d in leds:
        h = d["height"] - z
        if h <= 0:
            raise ValueError("every LED must be above the work plane")
        m = lambertian_order(d.get("half_angle", 60.0))
        i0 = luminous_intensity(d["flux"], d.get("half_angle", 60.0))
        r2 = (X - d["x"]) ** 2 + (Y - d["y"]) ** 2 + h * h
        cos_t = h / np.sqrt(r2)
        E += i0 * cos_t ** m * cos_t / r2
    return {"x": xs, "y": ys, "E": E, "avg": float(E.mean()), "min": float(E.min()), "max": float(E.max()),
            "uniformity": float(E.min() / E.mean()), "min_max": float(E.min() / E.max())}


def led_grid(nx, ny, pitch, height, flux, half_angle=60.0):
    """A regular nx x ny array of identical downlights centred on the origin."""
    return [{"x": (i - (nx - 1) / 2) * pitch, "y": (j - (ny - 1) / 2) * pitch, "height": height, "flux": flux, "half_angle": half_angle}
            for i in range(nx) for j in range(ny)]


# ------------------------------------------------------------------------------------ optical links
@dataclass
class LinkBudget:
    """Loss budget of a fibre link: transmitter power, coupling, fibre attenuation per km, connectors, splices and margin, against the receiver
    sensitivity.  ``length_km`` can be solved for (``max_length_km``)."""
    tx_dbm: float = -3.0
    rx_sensitivity_dbm: float = -30.0
    fibre_db_per_km: float = 0.35
    length_km: float = 10.0
    coupling_db: float = 3.0
    connectors: int = 2
    connector_db: float = 0.5
    splices: int = 0
    splice_db: float = 0.1
    margin_db: float = 3.0
    extra: list = field(default_factory=list)          # [(label, dB), ...]

    def losses(self, length_km=None):
        L = self.length_km if length_km is None else length_km
        rows = [("source-to-fibre coupling", self.coupling_db), (f"fibre {L:g} km at {self.fibre_db_per_km:g} dB/km", self.fibre_db_per_km * L),
                (f"{self.connectors} connectors", self.connectors * self.connector_db), (f"{self.splices} splices", self.splices * self.splice_db)]
        return rows + list(self.extra)

    @property
    def total_loss_db(self):
        return sum(v for _, v in self.losses())

    @property
    def rx_dbm(self):
        return self.tx_dbm - self.total_loss_db

    @property
    def power_margin_db(self):
        """Received power above the receiver sensitivity (before the safety margin)."""
        return self.rx_dbm - self.rx_sensitivity_dbm

    @property
    def spare_db(self):
        return self.power_margin_db - self.margin_db

    @property
    def max_length_km(self):
        fixed = self.total_loss_db - self.fibre_db_per_km * self.length_km
        return max((self.tx_dbm - self.rx_sensitivity_dbm - self.margin_db - fixed) / self.fibre_db_per_km, 0.0)

    def to_text(self):
        out = [f"{'item':<38}{'loss (dB)':>10}"]
        out += [f"{lab:<38}{v:>10.2f}" for lab, v in self.losses()]
        out += [f"{'total':<38}{self.total_loss_db:>10.2f}",
                f"transmit {self.tx_dbm:.1f} dBm -> receive {self.rx_dbm:.1f} dBm; receiver needs {self.rx_sensitivity_dbm:.1f} dBm",
                f"power margin {self.power_margin_db:.1f} dB, {self.spare_db:+.1f} dB after the {self.margin_db:g} dB safety margin: " +
                ("link closes" if self.spare_db >= 0 else "link does NOT close"),
                f"longest length that still closes: {self.max_length_km:.1f} km"]
        return "\n".join(out)


def free_space_power(p_tx_w, half_angle_deg, distance_m, rx_area_m2, rx_angle_deg=0.0, tx_angle_deg=0.0, optical_gain=1.0):
    """Power received over a free-space (line-of-sight) link from a Lambertian transmitter: P_rx = P_tx (m+1)/(2 pi d^2) cos^m(phi) A cos(psi) g."""
    m = lambertian_order(half_angle_deg)
    return (p_tx_w * (m + 1.0) / (2.0 * math.pi * distance_m ** 2) * math.cos(math.radians(tx_angle_deg)) ** m * rx_area_m2 *
            math.cos(math.radians(rx_angle_deg)) * optical_gain)


def rise_time_budget(*rise_times_s):
    """Total rise time (root of the sum of squares) and the bandwidth it allows (0.35 / t_r)."""
    tr = math.sqrt(sum(t * t for t in rise_times_s))
    return tr, 0.35 / tr


def ber_from_q(q):
    return 0.5 * math.erfc(q / math.sqrt(2.0))


def q_from_ber(ber):
    lo, hi = 0.0, 40.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if ber_from_q(mid) > ber:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class Receiver:
    """Photodetector receiver: responsivity (A/W), transimpedance or load resistor ``rf`` (ohm), noise bandwidth ``bw`` (Hz), dark current, temperature,
    avalanche gain ``m`` with excess-noise factor index ``x`` (F = M^x), and an extra amplifier noise factor."""
    resp: float = 0.8
    rf: float = 10e3
    bw: float = 100e6
    idark: float = 1e-9
    temp_k: float = 300.0
    m: float = 1.0
    x: float = 0.3
    nf: float = 1.0

    def thermal_a(self):
        return math.sqrt(4.0 * K_B * self.temp_k * self.bw * self.nf / self.rf)

    def shot_a(self, iph):
        f = self.m ** self.x if self.m > 1 else 1.0
        return math.sqrt(2.0 * Q_E * (iph + self.idark) * self.m * self.m * f * self.bw)

    def noise_a(self, iph=0.0):
        """Total rms noise current (A) at a mean photocurrent ``iph``, referred to the detector."""
        return math.sqrt(self.thermal_a() ** 2 + self.shot_a(iph) ** 2)

    def snr(self, p_w):
        """Electrical signal-to-noise ratio (power) for a mean optical power: (M R P)^2 / noise^2."""
        iph = self.resp * p_w
        return (self.m * iph) ** 2 / self.noise_a(iph) ** 2

    def q_factor(self, p_avg_w, extinction=1e-3):
        """Q of an on-off keyed signal with mean power ``p_avg_w`` and extinction ratio ``extinction`` (P0/P1)."""
        p1 = 2.0 * p_avg_w / (1.0 + extinction)
        p0 = extinction * p1
        i1, i0 = self.resp * p1, self.resp * p0
        s1, s0 = self.noise_a(i1), self.noise_a(i0)
        return self.m * (i1 - i0) / (s1 + s0)

    def sensitivity(self, ber=1e-9, extinction=1e-3):
        """Minimum mean optical power (W) for a bit-error rate, by bisection on the Q factor."""
        q = q_from_ber(ber)
        lo, hi = 1e-15, 1.0
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if self.q_factor(mid, extinction) < q:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)


def tia_design(cin, rf, gbw, cf=None):
    """Transimpedance amplifier with feedback resistor ``rf``, input capacitance ``cin`` (photodiode + amplifier) and an op-amp of gain-bandwidth ``gbw``:
    the compensation capacitor for a maximally flat (Butterworth) response, the -3 dB bandwidth with the capacitor used (``cf``, default the optimum), whether
    that peaks, the 10-90 % rise time and the resistor's noise current density."""
    cf_opt = math.sqrt(cin / (2.0 * math.pi * rf * gbw))
    cf = cf_opt if cf is None else float(cf)
    f_flat = math.sqrt(gbw / (2.0 * math.pi * rf * cin))           # bandwidth of the optimally compensated stage
    f_pole = 1.0 / (2.0 * math.pi * rf * cf)
    return {"cf_opt": cf_opt, "cf": cf, "bandwidth": min(f_pole, f_flat) if cf >= cf_opt else f_flat, "peaking": cf < 0.9 * cf_opt,
            "f_feedback_pole": f_pole, "f_flat": f_flat, "noise_density_a_rthz": math.sqrt(4.0 * K_B * 300.0 / rf), "rise_time": 0.35 / min(f_pole, f_flat)}


def opto_design(vcc, ic, ctr, vdrive=5.0, vf=1.2, vsat=0.3, ctr_margin=0.5):
    """Optocoupler resistors: the LED current needed for output current ``ic`` with the transfer ratio derated by ``ctr_margin`` (ageing and
    tolerance), the LED resistor from ``vdrive`` and the output pull-up from ``vcc``."""
    i_f = ic / (ctr * ctr_margin)
    return {"i_led": i_f, "r_led": (vdrive - vf) / i_f, "r_led_std": nearest((vdrive - vf) / i_f, "E24"), "r_load": (vcc - vsat) / ic,
            "r_load_std": nearest((vcc - vsat) / ic, "E24"), "p_led": i_f * vf}


# ------------------------------------------------------------------------------------ plots
def plot_illuminance(result, save=None):
    from ..core.plotstyle import style
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    with style():
        fig, ax = plt.subplots(figsize=(6.2, 5))
        im = ax.pcolormesh(result["x"], result["y"], result["E"], shading="auto", cmap="viridis")
        cs = ax.contour(result["x"], result["y"], result["E"], colors="white", linewidths=0.6, alpha=0.6)
        ax.clabel(cs, fmt="%.0f", fontsize=7)
        fig.colorbar(im, label="illuminance (lux)")
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"average {result['avg']:.0f} lux, min/avg {result['uniformity']:.2f}")
        ax.grid(False)
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=140)
    return fig


def plot_led_curves(color="white", currents=None, temps=(25, 60, 100), save=None, **kw):
    """Forward voltage, luminous flux and efficacy against current at several junction temperatures."""
    from ..core.plotstyle import CURVES, style
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    currents = np.logspace(-3, 0, 60) if currents is None else currents
    with style():
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
        for k, tj in enumerate(temps):
            pts = [led_point(color, float(i), tj, **kw) for i in currents]
            c = CURVES[k % len(CURVES)]
            ax[0].plot([p["vf"] for p in pts], currents * 1e3, color=c, label=f"{tj:g} degC")
            ax[1].plot(currents * 1e3, [p["lumen"] for p in pts], color=c)
            ax[2].plot(currents * 1e3, [p["efficacy"] for p in pts], color=c)
        ax[0].set_xlabel("forward voltage (V)")
        ax[0].set_ylabel("current (mA)")
        ax[0].set_yscale("log")
        ax[0].legend()
        ax[1].set_xlabel("current (mA)")
        ax[1].set_ylabel("luminous flux (lm)")
        ax[1].set_xscale("log")
        ax[2].set_xlabel("current (mA)")
        ax[2].set_ylabel("efficacy (lm/W)")
        ax[2].set_xscale("log")
        fig.suptitle(f"{color} LED", fontsize=10)
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=140)
    return fig
