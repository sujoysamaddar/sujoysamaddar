"""Simulation results and waveform post-processing (a SIMVIEW-like toolbox):
windowing, mean / RMS / ripple, FFT, THD, power factor, average power,
efficiency, plotting and CSV export."""
import csv
import math

import numpy as np

from .plotstyle import modern, soft_fill


class Results:
    def __init__(self, t, data, meta=None):
        self.t = np.asarray(t)
        self.data = data
        self.meta = meta or {}

    # ------------------------------------------------------------------
    def __getitem__(self, name):
        if name in self.data:
            return self.data[name]
        if name == "t" or name == "time":
            return self.t
        if f"V({name})" in self.data:
            return self.data[f"V({name})"]
        if name.startswith("V(") and name.endswith(")") and "," in name:
            a, b = (s.strip() for s in name[2:-1].split(","))
            return self._node(a) - self._node(b)
        if name.startswith("VE(") and name.endswith(")"):
            return self.voltage_across(name[3:-1])
        raise KeyError(f"{name!r} not recorded. Available: {', '.join(self.names)}")

    def __contains__(self, name):
        try:
            self[name]
            return True
        except KeyError:
            return False

    @property
    def names(self):
        return list(self.data.keys())

    def _node(self, n):
        if n in ("0", "gnd", "GND", "ground"):
            return np.zeros_like(self.t)
        return self.data[f"V({n})"]

    def voltage_across(self, element):
        """Voltage across a two-terminal element (first node minus second)."""
        nodes = self.meta["element_nodes"][element]
        return self._node(nodes[0]) - self._node(nodes[1])

    # ------------------------------------------------------------------
    def window(self, t0=None, t1=None):
        """Return the results restricted to t0 <= t <= t1."""
        m = np.ones_like(self.t, dtype=bool)
        if t0 is not None:
            m &= self.t >= t0 - 1e-15
        if t1 is not None:
            m &= self.t <= t1 + 1e-15
        return Results(self.t[m], {k: v[m] for k, v in self.data.items()}, self.meta)

    def last(self, duration):
        """Window of the final ``duration`` seconds (e.g. N whole periods)."""
        return self.window(self.t[-1] - duration + 0.5 * self._dt(), None)

    def _dt(self):
        return float(self.t[1] - self.t[0]) if len(self.t) > 1 else self.meta.get("dt", 1.0)

    # ------------------------------------------------------------------
    def mean(self, name):
        return float(np.mean(self[name]))

    def rms(self, name):
        return float(np.sqrt(np.mean(np.square(self[name]))))

    def min(self, name):
        return float(np.min(self[name]))

    def max(self, name):
        return float(np.max(self[name]))

    def ripple(self, name):
        """Peak-to-peak value."""
        y = self[name]
        return float(np.max(y) - np.min(y))

    def final(self, name):
        return float(self[name][-1])

    def step_info(self, name, t_step=None, final=None, band=0.02):
        """Step-response metrics of a signal after a step at ``t_step``
        (default: the start of the record).

        Returns a dict with ``initial`` (value just before the step), ``final``
        (default: mean of the last 5 % of the record), ``rise_time`` (10-90 %),
        ``delay_time`` (to 50 %), ``peak``, ``peak_time``, ``overshoot_pct`` (of
        the step size, 0 if none) and ``settling_time`` (until the signal stays
        within ``band`` of the final value; nan if it never settles).  Times are
        measured from ``t_step``.  Works for falling steps too."""
        t, y = self.t, np.asarray(self[name], float)
        t0 = float(t[0]) if t_step is None else float(t_step)
        k0 = int(np.searchsorted(t, t0 - 1e-12))
        if k0 >= len(t) - 3:
            raise ValueError(f"step_info: t_step={t0:g} s is at the end of the record")
        initial = float(y[max(k0 - 1, 0)])
        tt, yy = t[k0:] - t0, y[k0:]
        fin = float(final) if final is not None else float(np.mean(yy[-max(3, len(yy) // 20):]))
        delta = fin - initial
        if abs(delta) < 1e-12 * max(1.0, abs(fin)):
            raise ValueError(f"step_info: {name} does not change after t={t0:g} s")
        z = (yy - initial) / delta                        # 0 -> 1, whichever direction the step goes

        def cross(level):
            idx = np.nonzero(z >= level)[0]
            if not len(idx):
                return float("nan")
            k = int(idx[0])
            if k == 0:
                return float(tt[0])
            return float(tt[k - 1] + (level - z[k - 1]) * (tt[k] - tt[k - 1]) / (z[k] - z[k - 1]))

        kpk = int(np.argmax(z))
        outside = np.nonzero(np.abs(z - 1.0) > band)[0]
        if not len(outside):
            settle = 0.0
        elif outside[-1] + 1 < len(tt):
            settle = float(tt[outside[-1] + 1])
        else:
            settle = float("nan")
        return {"initial": initial, "final": fin, "rise_time": cross(0.9) - cross(0.1), "delay_time": cross(0.5),
                "peak": float(yy[kpk]), "peak_time": float(tt[kpk]),
                "overshoot_pct": max(0.0, float(z[kpk]) - 1.0) * 100.0, "settling_time": settle}

    def avg_power(self, v, i):
        """Average of v(t)*i(t) for two recorded quantities."""
        return float(np.mean(self[v] * self[i]))

    def power(self, element):
        """Average power absorbed by an element (negative = delivered)."""
        return float(np.mean(self.voltage_across(element) * self[f"I({element})"]))

    def loss_report(self, devices=None, input=None, output=None):
        """Per-device conduction and switching losses (and efficiency when
        ``input`` and ``output`` are given).  See :mod:`openpe.losses`."""
        from ..analysis.losses import loss_report
        return loss_report(self, devices, input, output)

    def junction_temperature(self, device, rth=None, cth=None, ta=25.0, stages=None):
        """Junction temperature (deg C) of a device from a Foster thermal model."""
        from ..analysis.losses import junction_temperature
        return junction_temperature(self, device, rth, cth, ta, stages)

    def efficiency(self, out_elements, in_elements):
        """Efficiency = sum(power absorbed by out_elements) /
        sum(power delivered by in_elements)."""
        pout = sum(self.power(e) for e in _list(out_elements))
        pin = -sum(self.power(e) for e in _list(in_elements))
        return pout / pin if pin else float("nan")

    def power_factor(self, v, i):
        """True power factor = P / (Vrms * Irms)."""
        return self.avg_power(v, i) / (self.rms(v) * self.rms(i))

    # ------------------------------------------------------------------
    def fft(self, name, f0=None, cycles=None):
        """Single-sided amplitude spectrum.

        If f0 and cycles are given only the last ``cycles`` periods of f0 are
        analysed (for an exact harmonic bin spacing of f0/cycles).
        Returns (freqs, amplitudes, phases_deg).
        """
        y, dt = self[name], self._dt()
        if f0 is not None:
            cycles = cycles or 1
            n = int(round(cycles / (f0 * dt)))
            if n > len(y):
                raise ValueError("not enough data for the requested number of cycles")
            y = y[-n:]
        n = len(y)
        spec = np.fft.rfft(y) / n
        amp = np.abs(spec)
        amp[1:] *= 2
        if n % 2 == 0:
            amp[-1] /= 2
        freqs = np.fft.rfftfreq(n, dt)
        return freqs, amp, np.degrees(np.angle(spec))

    def harmonic(self, name, f0, h=1, cycles=1):
        """Amplitude and phase (deg, sine reference) of harmonic h of f0."""
        y, dt = self[name], self._dt()
        n = int(round(cycles / (f0 * dt)))
        y = y[-n:]
        tt = self.t[-n:]
        w = 2 * math.pi * f0 * h
        a = 2 * np.mean(y * np.sin(w * tt))
        b = 2 * np.mean(y * np.cos(w * tt))
        return float(math.hypot(a, b)), float(math.degrees(math.atan2(b, a)))

    @property
    def stopped(self):
        """``None`` if the run reached its end time, else the ``.stop`` condition that ended it (time, signal, op, level, value)."""
        return self.meta.get("stopped")

    def fourier(self, name, f0, n_harmonics=9, cycles=1):
        """SPICE-style Fourier table (.four): DC component and, for harmonics 1..n, amplitude, normalised amplitude and phase (deg, cosine reference);
        returns ``(dc, rows, thd)`` with rows ``(harmonic, frequency, amplitude, normalised, phase)`` and the THD ratio from the listed harmonics."""
        y, dt = self[name], self._dt()
        n = int(round(cycles / (f0 * dt)))
        y, tt = y[-n:], self.t[-n:]
        dc = float(np.mean(y))
        rows = []
        for h in range(1, n_harmonics + 1):
            w = 2 * math.pi * f0 * h
            a = 2 * np.mean(y * np.cos(w * tt))
            b = 2 * np.mean(y * np.sin(w * tt))
            rows.append((h, f0 * h, float(math.hypot(a, b)), 0.0, float(math.degrees(math.atan2(-b, a)))))
        a1 = rows[0][2] or float("nan")
        rows = [(h, f, amp, amp / a1, ph) for h, f, amp, _, ph in rows]
        thd = math.sqrt(sum(r[2] ** 2 for r in rows[1:])) / a1 if a1 == a1 and a1 > 0 else float("nan")
        return dc, rows, float(thd)

    def thd(self, name, f0, cycles=1, n_harmonics=50):
        """Total harmonic distortion (ratio, not %) relative to the
        fundamental f0, using harmonics 2..n_harmonics."""
        freqs, amp, _ = self.fft(name, f0, cycles)
        df = freqs[1] - freqs[0]
        h1 = amp[int(round(f0 / df))]
        hs = [amp[int(round(k * f0 / df))] for k in range(2, n_harmonics + 1)
              if int(round(k * f0 / df)) < len(amp)]
        return float(math.sqrt(sum(a * a for a in hs)) / h1)

    # ------------------------------------------------------------------
    def summary(self, names=None, file=None):
        names = names or self.names
        lines = [f"{'signal':<22}{'mean':>12}{'rms':>12}{'min':>12}{'max':>12}{'p-p':>12}"]
        for n in names:
            lines.append(f"{n:<22}{self.mean(n):12.5g}{self.rms(n):12.5g}{self.min(n):12.5g}"
                         f"{self.max(n):12.5g}{self.ripple(n):12.5g}")
        text = "\n".join(lines)
        print(text, file=file)
        return text

    def to_pwl(self, name, path, tscale=1.0, vscale=1.0, t_start=None, max_points=None):
        """Write one waveform as a two-column PWL file (``time value``) that ``V1 a 0 PWL(file=...)`` or ``PWL.from_csv`` reads back: a result of one simulation becomes the source of the next.
        ``t_start`` cuts the file from that time (shifted to zero); ``max_points`` thins it by keeping evenly spaced samples."""
        t, y = np.asarray(self.t, float), np.asarray(self[name], float)
        if t_start is not None:
            m = t >= t_start
            t, y = t[m] - t_start, y[m]
        if max_points and len(t) > max_points:
            idx = np.unique(np.linspace(0, len(t) - 1, int(max_points)).round().astype(int))
            t, y = t[idx], y[idx]
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"* {name}\n")
            for a, b in zip(t, y):
                f.write(f"{a / tscale:.10g} {b / vscale:.10g}\n")

    def to_npz(self, path, names=None):
        """NumPy archive with ``time`` and the chosen signals (all by default) plus the signal names, for Python post-processing."""
        names = names or self.names
        np.savez(path, time=self.t, names=np.array(names), **{f"sig{k}": np.asarray(self[n], float) for k, n in enumerate(names)})

    @classmethod
    def from_npz(cls, path):
        z = np.load(path, allow_pickle=False)
        names = [str(n) for n in z["names"]]
        return cls(z["time"], {n: z[f"sig{k}"] for k, n in enumerate(names)}, {"title": "from npz"})

    @classmethod
    def from_csv(cls, path):
        """Read a file written by :meth:`to_csv` (first column ``time``) back into a :class:`Results` for plotting and measuring."""
        with open(path, newline="", encoding="utf-8") as f:
            rdr = csv.reader(f)
            head = next(rdr)
            rows = [[float(x) for x in r] for r in rdr if r]
        arr = np.array(rows)
        if not len(head) or head[0].lower() not in ("time", "t"):
            raise ValueError(f"{path}: the first column must be the time")
        return cls(arr[:, 0], {h: arr[:, k] for k, h in enumerate(head) if k > 0}, {"title": "from csv"})

    def to_csv(self, path, names=None):
        names = names or self.names
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time"] + names)
            cols = [self[n] for n in names]
            for k in range(len(self.t)):
                w.writerow([f"{self.t[k]:.9g}"] + [f"{c[k]:.9g}" for c in cols])

    @modern
    def plot(self, *groups, title=None, save=None, show=False, xlim=None, figsize=None):
        """Plot waveforms, one subplot per group.

        Each group is a signal name or a list of names to overlay:
            res.plot("V(out)", ["I(L1)", "I(D1)"], save="buck.png")
        """

        groups = groups or [[n] for n in self.names]
        groups = [[g] if isinstance(g, str) else list(g) for g in groups]
        fig, axes = _subplots(show, len(groups), 1, sharex=True,
                                 figsize=figsize or (9, 2.2 * len(groups) + 0.8), squeeze=False)
        xlabel = self.meta.get("xlabel")
        if xlabel:
            t, unit = self.t, None
        else:
            t, unit = _time_scale(self.t)
        for ax, grp in zip(axes[:, 0], groups):
            lines = [ax.plot(t, self[n], label=n)[0] for n in grp]
            ax.margins(x=0)
            if len(grp) == 1 and len(t) < 20000:
                soft_fill(ax, t, self[grp[0]], lines[0].get_color())      # soft tint under a single trace
            ax.legend(loc="upper right")
        axes[-1, 0].set_xlabel(xlabel or f"time ({unit})")
        if not xlabel:
            scale = {"s": 1, "ms": 1e3, "µs": 1e6}[unit]
            for chg in self.meta.get("changes") or []:        # mark scheduled value changes (.change / at())
                tc = chg["t"] * scale
                if t[0] <= tc <= t[-1]:
                    for ax in axes[:, 0]:
                        ax.axvline(tc, color="gray", linestyle="--", linewidth=0.9)
                    axes[0, 0].annotate(f"{chg['target']} \u2192 {chg['value']:g}", (tc, 1.0), xycoords=("data", "axes fraction"),
                                        fontsize=7, color="gray", rotation=90, va="top", ha="right")
        if xlim and not xlabel:
            s = {"s": 1, "ms": 1e3, "µs": 1e6}[unit]
            axes[-1, 0].set_xlim(xlim[0] * s, xlim[1] * s)
        fig.suptitle(title or self.meta.get("title", ""))
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=120)
        _finish(fig, show)
        return fig

    @modern
    def plot_spectrum(self, name, f0, cycles=1, fmax=None, save=None, show=False, title=None):
        f, a, _ = self.fft(name, f0, cycles)
        if fmax:
            m = f <= fmax
            f, a = f[m], a[m]
        fig, ax = _subplots(show, figsize=(9, 3.2))
        ax.bar(f, a, width=(f[1] - f[0]) * 0.8, color="#2563eb", alpha=0.85)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("amplitude")
        ax.set_title(title or f"Spectrum of {name}  (THD = {100 * self.thd(name, f0, cycles):.2f} %)")
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=120)
        _finish(fig, show)
        return fig


def _subplots(show, *args, figsize=None, **kw):
    """Create a figure without touching matplotlib's global backend.

    Saved-only figures are standalone ``Figure`` objects (no pyplot, no GUI
    backend), so saving a plot never stops later interactive windows - or an
    embedding GUI - from working.  ``show=True`` uses pyplot as usual.
    """
    if show:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=figsize)
    else:
        from matplotlib.figure import Figure
        fig = Figure(figsize=figsize)
    return fig, fig.subplots(*args, **kw)


def _finish(fig, show):
    if show:
        import matplotlib.pyplot as plt
        plt.show()
        plt.close(fig)


def _list(x):
    return [x] if isinstance(x, str) else list(x)


def _time_scale(t):
    span = float(t[-1]) if len(t) else 1.0
    if span < 2e-3:
        return t * 1e6, "µs"
    if span < 2:
        return t * 1e3, "ms"
    return t, "s"


class Sweep2D:
    """Result of a nested DC sweep: ``data[name]`` is an array of shape (len(x), len(y)), x the outer source's values, y the inner's."""

    def __init__(self, xname, x, yname, y, data):
        self.xname, self.x, self.yname, self.y, self.data = xname, x, yname, y, data

    @property
    def names(self):
        return list(self.data)

    def __getitem__(self, name):
        key = name if name in self.data else f"V({name})"
        return self.data[key]

    def plot(self, name, save=None):                                # pragma: no cover - drawing
        """One curve per outer value: e.g. ``sweep.plot("I(M1)")`` draws the Id(Vds) family."""
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        for xv, row in zip(self.x, self[name]):
            ax.plot(self.y, row, label=f"{self.xname} = {xv:g}")
        ax.set_xlabel(self.yname)
        ax.set_ylabel(name)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        if save:
            fig.savefig(save, dpi=120)
        return fig

    def curve(self, name, x_value):
        """The inner-sweep curve of a signal at the outer value nearest to ``x_value``."""
        return self[name][int(np.argmin(np.abs(self.x - x_value)))]
