"""Linear small-signal analyses about the DC operating point: transfer function (.tf), poles and zeros (.pz), DC sensitivity (.sens), loop gain (.stab), driving-point impedance (.zin), root locus and N-port network parameters (.sp).

    circuit.tf("out", source="V1")         # DC gain, input resistance seen by the source, output resistance at the node
    circuit.pz("out", source="V1")         # poles and zeros (rad/s, complex) of V(out)/source; .poles_hz, .zeros_hz, .stable, .dc_gain
    circuit.sens("out")                    # d V(out) / d parameter for every resistor and independent source, plus the normalised form
    lg = circuit.loop_gain("VZ", freqs)    # Middlebrook / Tian loop gain through a zero-volt source VZ placed in the loop; lg.phase_margin(), lg.gain_margin()

The small-signal system is ``(G + s C) x = b u`` assembled from each element's AC stamp (``G`` at w = 0, ``C`` from the term linear in jw); nonlinear devices contribute their
conductances and capacitances at the operating point.  Poles are the finite roots of ``det(G + sC) = 0``; zeros are those of the system augmented with the input and output vectors
(Cramer's rule).  Both are computed with numpy only, from a shifted eigenproblem ``(G + s0 C)^-1 C`` that copes with a singular C (algebraic nodes) by dropping the infinite roots.
Distributed or delayed elements (transmission lines, pure delays) are not rational in s and are rejected.  Sensitivity re-solves the operating point with a 1 % relative
perturbation of each parameter (central differences), so it also works for nonlinear circuits.
"""
from dataclasses import dataclass

import numpy as np

from . import elements as el


def _node_index(sim, n):
    return -1 if n in el.GROUND_NAMES else sim.node_index[n]


def _assemble(sim, source=None):
    """(G, C, b, ctx): real matrices of the s-domain model and the input vector for ``source`` (unit excitation)."""
    if source is not None:
        found = False
        for e in sim.elements:
            if hasattr(e, "ac"):
                e.ac = 1.0 if e.name == source else 0.0
                found = found or e.name == source
        if not found:
            raise ValueError(f"no independent source named {source!r}")
    ctx = sim._prepare()
    sim._operating_point(ctx)
    ctx.method = "dc"

    def stamp(w):
        Y = np.zeros((sim.size, sim.size), complex)
        rhs = np.zeros(sim.size, complex)
        for e in sim.elements:
            e.stamp_ac(Y, rhs, w, ctx)
        for i in range(len(sim.nodes)):
            Y[i, i] += sim.gmin
        return Y, rhs
    y0, b0 = stamp(0.0)
    y1, _ = stamp(1.0)
    y2, _ = stamp(2.0)
    if np.abs(y0.imag).max() > 1e-12 * max(np.abs(y0).max(), 1.0):
        raise ValueError("an element has a frequency-independent imaginary stamp: not a rational small-signal model")
    c = y1.imag
    if not np.allclose(y2.imag, 2.0 * c, rtol=1e-6, atol=1e-18) or not np.allclose(y2.real, y0.real, rtol=1e-6, atol=1e-18):
        raise ValueError("the circuit contains elements that are not rational in s (delays, transmission lines): poles and zeros are not defined")
    return y0.real, c, b0.real, ctx


@dataclass
class TransferFunction:
    gain: float                    # V(out)/source at DC
    input_resistance: float        # seen by the source (ohm); inf for a current source with no loading path
    output_resistance: float       # Thevenin resistance at the output node with all sources zeroed (ohm)
    out: str
    source: str

    def to_text(self):
        return (f"transfer function V({self.out}) / {self.source}: gain {self.gain:.6g}, input resistance {self.input_resistance:.6g} ohm, "
                f"output resistance {self.output_resistance:.6g} ohm")


def transfer_function(sim, out, source, ref="0"):
    G, C, b, ctx = _assemble(sim, source)
    o, r = _node_index(sim, out), _node_index(sim, ref)
    n = sim.size
    x = np.linalg.solve(G, b)
    pick = np.zeros(n)
    if o >= 0:
        pick[o] += 1.0
    if r >= 0:
        pick[r] -= 1.0
    gain = float(pick @ x)
    src = next(e for e in sim.elements if e.name == source)
    if src.br:
        i_in = float(x[src.br[0]])
        rin = float("inf") if abs(i_in) < 1e-30 else abs(1.0 / i_in)
    else:                                                    # current source: the voltage across it for the 1 A excitation
        a, bb = src.idx
        v = (x[a] if a >= 0 else 0.0) - (x[bb] if bb >= 0 else 0.0)
        rin = abs(float(v))
    drive = pick.copy()                                      # 1 A into the output node (relative to ref), sources zeroed
    zout = float(pick @ np.linalg.solve(G, drive))
    return TransferFunction(gain, rin, abs(zout), out, source)


@dataclass
class PoleZero:
    poles: np.ndarray              # rad/s, complex
    zeros: np.ndarray
    dc_gain: float
    out: str
    source: str

    @property
    def poles_hz(self):
        return self.poles / (2 * np.pi)

    @property
    def zeros_hz(self):
        return self.zeros / (2 * np.pi)

    @property
    def stable(self):
        return bool(np.all(self.poles.real < 1e-9 * max(np.abs(self.poles).max(initial=1.0), 1.0)))

    def to_text(self):
        def fmt(v):
            return "  " + "\n  ".join(f"{s.real:+.5g} {s.imag:+.5g}j rad/s  ({abs(s) / (2 * np.pi):.5g} Hz)" for s in v) if len(v) else "  none"
        return f"poles ({'stable' if self.stable else 'UNSTABLE'}):\n{fmt(self.poles)}\nzeros:\n{fmt(self.zeros)}\nDC gain {self.dc_gain:.6g}"


def _finite_roots(G, C, rel=1e-9):
    """Finite s with det(G + sC) = 0 from the shifted eigenproblem."""
    gs, cs = np.abs(G).max(), np.abs(C).max()
    if cs == 0.0:
        return np.array([], complex)
    s0 = gs / cs
    try:
        m = np.linalg.solve(G + s0 * C, C)
    except np.linalg.LinAlgError:
        s0 *= 1.7
        m = np.linalg.solve(G + s0 * C, C)
    mu = np.linalg.eigvals(m)
    keep = np.abs(mu) > rel * max(np.abs(mu).max(), 1e-300)
    roots = s0 - 1.0 / mu[keep]
    return roots[np.abs(roots) < 1e18]


def pole_zero(sim, out, source, ref="0"):
    G, C, b, ctx = _assemble(sim, source)
    o, r = _node_index(sim, out), _node_index(sim, ref)
    n = sim.size
    c = np.zeros(n)
    if o >= 0:
        c[o] += 1.0
    if r >= 0:
        c[r] -= 1.0
    poles = _finite_roots(G, C)
    Ga = np.zeros((n + 1, n + 1))
    Ca = np.zeros((n + 1, n + 1))
    Ga[:n, :n], Ga[:n, n], Ga[n, :n] = G, b, -c
    Ca[:n, :n] = C
    zeros = _finite_roots(Ga, Ca)
    gain = float(c @ np.linalg.solve(G, b))
    order = lambda v: v[np.argsort(np.abs(v) + 1e-12 * v.real)] if len(v) else v
    return PoleZero(order(poles), order(zeros), gain, out, source)


@dataclass
class Sensitivity:
    out: str
    value: float                   # V(out) at the operating point
    rows: dict                     # element -> (parameter value, dV/dp, normalised: dV/dp * p / V)

    def to_text(self):
        lines = [f"DC sensitivity of V({self.out}) = {self.value:.6g}", f"  {'element':<10}{'value':>14}{'dV/dp':>16}{'% per %':>12}"]
        for k, (p, d, nrm) in sorted(self.rows.items(), key=lambda kv: -abs(kv[1][2])):
            lines.append(f"  {k:<10}{p:14.6g}{d:16.6g}{nrm:12.4f}")
        return "\n".join(lines)


def sensitivity(circuit, out, rel=0.01, **sim_kw):
    """Central-difference DC sensitivity of V(out) to every resistor and independent DC source."""
    from .simulator import Simulator

    def v_out(c):
        return Simulator(c, 1e-6, 0.0, **sim_kw).operating_point()[out]
    base = v_out(circuit)
    rows = {}
    for e in circuit.elements:
        if isinstance(e, el.Resistor):
            p = float(e.r)
        elif isinstance(e, (el.VoltageSource, el.CurrentSource)) and getattr(e, "signal", None) is None:
            dc = getattr(e, "dc", None)
            p = float(dc if dc is not None else e.wave(0.0))
        else:
            continue
        if p == 0.0:
            continue
        vals = []
        for sign in (+1, -1):
            c = circuit.copy()
            c.set_value(e.name, p * (1 + sign * rel))
            vals.append(v_out(c))
        d = (vals[0] - vals[1]) / (2 * rel * p)
        rows[e.name] = (p, d, d * p / base if base else float("nan"))
    return Sensitivity(out, base, rows)


def _bode_plot(freq, mag_db, phase_deg, title, ylabel, save=None):   # pragma: no cover - drawing
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
    a1.semilogx(freq, mag_db)
    a1.set_ylabel(ylabel)
    a1.set_title(title)
    a2.semilogx(freq, phase_deg)
    a2.set_ylabel("phase (deg)")
    a2.set_xlabel("frequency (Hz)")
    for ax in (a1, a2):
        ax.grid(True, which="both", alpha=0.3)
    if save:
        fig.savefig(save, dpi=120)
    return fig


def _write_csv(path, header, columns):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in zip(*columns):
            w.writerow([f"{v:.9g}" for v in row])


@dataclass
class LoopGain:
    freq: np.ndarray
    T: np.ndarray                  # loop gain, positive for negative feedback at low frequency
    Tv: np.ndarray                 # voltage-injection ratio
    Ti: np.ndarray                 # current-injection ratio

    @property
    def mag_db(self):
        return 20 * np.log10(np.maximum(np.abs(self.T), 1e-300))

    @property
    def phase_deg(self):
        return np.degrees(np.unwrap(np.angle(self.T)))

    def _cross(self, y, level):
        d = y - level
        i = np.nonzero(d[:-1] * d[1:] <= 0)[0]
        if not len(i):
            return None
        i = i[0]
        f = 0.0 if d[i + 1] == d[i] else -d[i] / (d[i + 1] - d[i])
        return i, f

    def crossover(self):
        """Lowest frequency (Hz) at which |T| = 1 (log-interpolated), or None."""
        c = self._cross(self.mag_db, 0.0)
        if c is None:
            return None
        i, f = c
        return float(10 ** (np.log10(self.freq[i]) + f * (np.log10(self.freq[i + 1]) - np.log10(self.freq[i]))))

    def phase_margin(self):
        """Degrees: 180 + phase(T) at the crossover; None if |T| never crosses unity."""
        c = self._cross(self.mag_db, 0.0)
        if c is None:
            return None
        i, f = c
        ph = self.phase_deg
        return float(180.0 + ph[i] + f * (ph[i + 1] - ph[i]))

    def gain_margin(self):
        """dB: -|T| where the phase first crosses -180 degrees; None if it does not."""
        c = self._cross(self.phase_deg, -180.0)
        if c is None:
            return None
        i, f = c
        m = self.mag_db
        return float(-(m[i] + f * (m[i + 1] - m[i])))

    def plot(self, save=None):                                      # pragma: no cover - drawing
        return _bode_plot(self.freq, self.mag_db, self.phase_deg, "Loop gain", "|T| (dB)", save)

    def to_csv(self, path):
        _write_csv(path, ["freq_hz", "mag_db", "phase_deg"], [self.freq, self.mag_db, self.phase_deg])

    def to_text(self):
        pm, gm, fc = self.phase_margin(), self.gain_margin(), self.crossover()
        return (f"loop gain: DC {self.mag_db[0]:.1f} dB, crossover " + (f"{fc:.4g} Hz" if fc else "none in range") + ", phase margin "
                + (f"{pm:.1f} deg" if pm is not None else "n/a") + ", gain margin " + (f"{gm:.1f} dB" if gm is not None else "n/a"))


def loop_gain(sim, source, freqs, reverse=False):
    """Loop gain by the Middlebrook / Tian two-injection method (exact for any impedance at the break).

    ``source`` names a zero-volt independent voltage source inserted in the loop with its + node on the side that drives the forward path (``VoltageSource("VZ", q, p)``: q enters the
    loop, p is where the signal comes back out).  A voltage injection in series gives ``Tv = -V(p)/V(q)``; a current injection into q with the source shorted gives ``Ti = Iz / (1 - Iz)``
    from the current Iz through the source; ``T = (Tv Ti - 1) / (Tv + Ti + 2)``.  ``reverse=True`` swaps the roles of the two nodes.
    """
    vz = next((e for e in sim.elements if e.name == source), None)
    if vz is None or not vz.br or not hasattr(vz, "wave"):
        raise ValueError(f"{source!r} is not an independent voltage source")
    ctx = sim._prepare()
    sim._operating_point(ctx)
    ctx.method = "dc"
    q, p = vz.idx if not reverse else vz.idx[::-1]
    if q < 0 or p < 0:
        raise ValueError("both nodes of the injection source must be non-ground nodes")
    k = vz.br[0]
    freqs = np.asarray(freqs, float)
    tv, ti = np.zeros(len(freqs), complex), np.zeros(len(freqs), complex)
    for n, f in enumerate(freqs):
        w = 2 * np.pi * f
        Y = np.zeros((sim.size, sim.size), complex)
        scratch = np.zeros(sim.size, complex)
        for e in sim.elements:
            e.stamp_ac(Y, scratch, w, ctx)
        for i in range(len(sim.nodes)):
            Y[i, i] += sim.gmin
        rv = np.zeros(sim.size, complex)
        rv[k] = 1.0 if not reverse else -1.0
        xv = np.linalg.solve(Y, rv)
        tv[n] = -xv[p] / xv[q]
        ri = np.zeros(sim.size, complex)
        ri[q] = 1.0
        iz = np.linalg.solve(Y, ri)[k]
        if reverse:
            iz = -iz
        ti[n] = iz / (1.0 - iz)
    return LoopGain(freqs, (tv * ti - 1.0) / (tv + ti + 2.0), tv, ti)


@dataclass
class Impedance:
    freq: np.ndarray
    z: np.ndarray                  # complex driving-point impedance (ohm)
    p: str
    n: str

    @property
    def mag(self):
        return np.abs(self.z)

    @property
    def phase_deg(self):
        return np.degrees(np.unwrap(np.angle(self.z)))

    def plot(self, save=None):                                      # pragma: no cover - drawing
        return _bode_plot(self.freq, 20 * np.log10(np.maximum(self.mag, 1e-300)), self.phase_deg, f"Impedance between {self.p} and {self.n}", "|Z| (dB ohm)", save)

    def to_csv(self, path):
        _write_csv(path, ["freq_hz", "re_ohm", "im_ohm", "mag_ohm", "phase_deg"], [self.freq, self.z.real, self.z.imag, self.mag, self.phase_deg])

    def resonances(self):
        """Frequencies (Hz) of impedance extrema: ``[(f, |Z|, 'series' | 'parallel')]`` (minima are series resonances, maxima parallel / anti-resonances)."""
        m = np.log(np.maximum(self.mag, 1e-300))
        out = []
        for i in range(1, len(m) - 1):
            if m[i] < m[i - 1] and m[i] < m[i + 1]:
                out.append((float(self.freq[i]), float(self.mag[i]), "series"))
            elif m[i] > m[i - 1] and m[i] > m[i + 1]:
                out.append((float(self.freq[i]), float(self.mag[i]), "parallel"))
        return out

    def to_text(self):
        r = self.resonances()
        return (f"impedance between {self.p} and {self.n}: |Z| {self.mag[0]:.4g} ohm at {self.freq[0]:.4g} Hz to {self.mag[-1]:.4g} ohm at {self.freq[-1]:.4g} Hz"
                + "".join(f"\n  {k} resonance at {f:.4g} Hz, |Z| = {z:.4g} ohm" for f, z, k in r))


def impedance(sim, p, n, freqs):
    """Driving-point impedance between nodes ``p`` and ``n`` (ground by default): a 1 A AC current into ``p`` out of ``n`` with every independent source zeroed, ``Z = V(p) - V(n)``."""
    ip, inn = _node_index(sim, p), _node_index(sim, n)
    if ip < 0 and inn < 0:
        raise ValueError("both terminals are ground")
    ctx = sim._prepare()
    sim._operating_point(ctx)
    ctx.method = "dc"
    freqs = np.asarray(freqs, float)
    z = np.zeros(len(freqs), complex)
    drive = np.zeros(sim.size, complex)
    if ip >= 0:
        drive[ip] += 1.0
    if inn >= 0:
        drive[inn] -= 1.0
    for k, f in enumerate(freqs):
        Y = np.zeros((sim.size, sim.size), complex)
        scratch = np.zeros(sim.size, complex)
        for e in sim.elements:
            e.stamp_ac(Y, scratch, 2 * np.pi * f, ctx)
        for i in range(len(sim.nodes)):
            Y[i, i] += sim.gmin
        x = np.linalg.solve(Y, drive)
        z[k] = (x[ip] if ip >= 0 else 0.0) - (x[inn] if inn >= 0 else 0.0)
    return Impedance(freqs, z, p, n)


@dataclass
class RootLocus:
    parameter: str
    values: np.ndarray
    poles: list                    # per value, array of complex poles (rad/s)
    zeros: list

    def stable_range(self):
        """(first, last) parameter value with all poles in the left half plane, or None."""
        ok = [v for v, p in zip(self.values, self.poles) if np.all(p.real < 0)]
        return (float(min(ok)), float(max(ok))) if ok else None

    def stability_boundary(self):
        """Parameter value where the stability changes (linear interpolation of the largest real part), or None."""
        mr = np.array([p.real.max() if len(p) else -np.inf for p in self.poles])
        for i in range(len(mr) - 1):
            if mr[i] * mr[i + 1] < 0:
                f = mr[i] / (mr[i] - mr[i + 1])
                return float(self.values[i] + f * (self.values[i + 1] - self.values[i]))
        return None

    def plot(self, save=None):                       # pragma: no cover - drawing
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        for v, p in zip(self.values, self.poles):
            ax.plot(p.real, p.imag, "x", ms=4, color="C0")
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("real (rad/s)")
        ax.set_ylabel("imaginary (rad/s)")
        ax.set_title(f"Root locus against {self.parameter}")
        if save:
            fig.savefig(save, dpi=120)
        return fig


def root_locus(circuit, out, source, parameter, values, ref="0", **sim_kw):
    """Poles and zeros of V(out)/source for each value of a component ``parameter`` (a name accepted by ``Circuit.set_value``, or ``"name.attribute"`` such as ``"G1.gm"``)."""
    from .simulator import Simulator
    values = np.asarray(values, float)
    poles, zeros = [], []
    for v in values:
        c = circuit.copy()
        if "." in parameter:                                     # 'G1.gm': a named parameter of a multi-parameter component
            name, attr = parameter.rsplit(".", 1)
            c.set_value(name, **{attr: float(v)})
        else:
            c.set_value(parameter, float(v))
        pz = pole_zero(Simulator(c, 1e-6, 0.0, **sim_kw), out, source, ref)
        poles.append(pz.poles)
        zeros.append(pz.zeros)
    return RootLocus(parameter, values, poles, zeros)


@dataclass
class SParams:
    """N-port network parameters versus frequency: ``z`` (open-circuit impedance), ``y`` (short-circuit admittance) and ``s`` (scattering, reference ``z0``) arrays of shape (nfreq, N, N)."""
    freq: np.ndarray
    z: np.ndarray
    y: np.ndarray
    s: np.ndarray
    z0: float
    ports: list

    def s_db(self, i, j):
        """|S_ij| in dB for 1-based port numbers, e.g. ``s_db(2, 1)`` is the forward gain."""
        return 20 * np.log10(np.maximum(np.abs(self.s[:, i - 1, j - 1]), 1e-300))

    def s_phase_deg(self, i, j):
        return np.degrees(np.unwrap(np.angle(self.s[:, i - 1, j - 1])))

    def return_loss_db(self, port=1):
        return -self.s_db(port, port)

    def vswr(self, port=1):
        g = np.abs(self.s[:, port - 1, port - 1])
        return (1 + g) / np.maximum(1 - g, 1e-12)

    def is_passive(self, tol=1e-9):
        """True if the largest singular value of S stays at or below 1 at every frequency."""
        return bool(all(np.linalg.svd(m, compute_uv=False).max() <= 1 + tol for m in self.s))

    def to_touchstone(self, path, fmt="ri"):
        """Write a Touchstone file (``.s1p`` / ``.s2p`` / ...), frequencies in Hz, S parameters in real / imaginary ('ri'), magnitude / angle ('ma') or dB / angle ('db') form."""
        fmt = fmt.lower()
        n = len(self.ports)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(f"! OpenPE {n}-port S parameters\n# HZ S {fmt.upper()} R {self.z0:g}\n")
            for k, f in enumerate(self.freq):
                vals = []
                m = self.s[k]
                idx = [(a, b) for a in range(n) for b in range(n)]
                if n == 2:                                    # Touchstone orders two-port data S11 S21 S12 S22
                    idx = [(0, 0), (1, 0), (0, 1), (1, 1)]
                for a, b in idx:
                    v = m[a, b]
                    if fmt == "ri":
                        vals += [v.real, v.imag]
                    elif fmt == "ma":
                        vals += [abs(v), np.degrees(np.angle(v))]
                    else:
                        vals += [20 * np.log10(max(abs(v), 1e-300)), np.degrees(np.angle(v))]
                fh.write(f"{f:.9g} " + " ".join(f"{x:.9g}" for x in vals) + "\n")

    def plot(self, save=None):                           # pragma: no cover - drawing
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        n = len(self.ports)
        fig, ax = plt.subplots(figsize=(7, 4))
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                ax.semilogx(self.freq, self.s_db(i, j), label=f"S{i}{j}")
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("dB")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        if save:
            fig.savefig(save, dpi=120)
        return fig


def network_params(sim, ports, freqs, z0=50.0):
    """Z, Y and S parameters of a linear N-port.  ``ports`` is a list of node names or ``(plus, minus)`` pairs; column j of Z comes from a 1 A AC current into port j with every independent source
    zeroed and the other ports open.  ``S = (Z - z0 I)(Z + z0 I)^-1`` for a real reference impedance (singular Z, e.g. a series-only network, is handled through the Y or the Z form as available)."""
    pairs = [(pp, "0") if isinstance(pp, str) else tuple(pp) for pp in ports]
    idx = [(_node_index(sim, a), _node_index(sim, b)) for a, b in pairs]
    if any(a < 0 and b < 0 for a, b in idx):
        raise ValueError("a port needs at least one non-ground node")
    ctx = sim._prepare()
    sim._operating_point(ctx)
    ctx.method = "dc"
    freqs = np.asarray(freqs, float)
    n = len(pairs)
    zs, ys, ss = (np.zeros((len(freqs), n, n), complex) for _ in range(3))
    eye = np.eye(n)
    for k, f in enumerate(freqs):
        Y = np.zeros((sim.size, sim.size), complex)
        scratch = np.zeros(sim.size, complex)
        for e in sim.elements:
            e.stamp_ac(Y, scratch, 2 * np.pi * f, ctx)
        for i in range(len(sim.nodes)):
            Y[i, i] += sim.gmin
        rhs = np.zeros((sim.size, n), complex)
        for j, (a, b) in enumerate(idx):
            if a >= 0:
                rhs[a, j] += 1.0
            if b >= 0:
                rhs[b, j] -= 1.0
        x = np.linalg.solve(Y, rhs)
        zm = np.zeros((n, n), complex)
        for i, (a, b) in enumerate(idx):
            zm[i] = (x[a] if a >= 0 else 0.0) - (x[b] if b >= 0 else 0.0)
        zs[k] = zm
        ys[k] = np.linalg.inv(zm)
        ss[k] = (zm - z0 * eye) @ np.linalg.inv(zm + z0 * eye)
    return SParams(freqs, zs, ys, ss, float(z0), pairs)
