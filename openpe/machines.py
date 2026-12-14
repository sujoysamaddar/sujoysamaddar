"""Generator elements for circuit simulation.

``SynchronousGenerator``  three-phase machine with a wound field (excitation winding on two terminals) or permanent
                          magnets: per-phase voltage behind a synchronous reactance, rotor angle and speed as states,
                          prime-mover torque input, electromagnetic torque back on the shaft.
``DCGenerator``           armature and field windings with flux saturation and residual magnetism: separate, shunt
                          (self-excited, builds up from the residual flux) or series excitation, by how the field
                          terminals are wired.

Both are ordinary circuit elements, so everything else in the simulator applies: the excitation can come from a
rectifier or a PWM converter, an automatic voltage regulator or a speed governor can be built from control blocks
(`ProbeSensor` reads ``speed(W1)``, ``Ia(W1)``; a signal-controlled source feeds the field), the stator can drive any
load or a stiff network, and values can be changed at run time (`.change 0.5 W1 tm=40`).

Sign convention (the simulator's): an element's current flows from its first node to its second through the element,
so a generator that delivers power has a *negative* terminal current.

Model limits.  Round rotor: one synchronous reactance per phase (no saliency, no damper windings, so no subtransient
behaviour; a sudden short circuit shows the DC offset and the decay to Ef / Xs).  The back-EMF and torque couplings use
the previous time step's rotor angle, speed and field current, which keeps the solver's cached matrices valid and is
accurate when the time step is much shorter than the electrical period and the inertia is not tiny.
"""
import math

from .elements import Element

TWO_PI = 2.0 * math.pi
_PHASE = (0.0, -TWO_PI / 3.0, TWO_PI / 3.0)


def _tm_value(t_mech, ctx, w):
    """Prime-mover torque: a number, f(t, w), or the name of a control signal (N.m, positive drives the machine)."""
    if isinstance(t_mech, str):
        return ctx.signals.get(t_mech, 0.0)
    if callable(t_mech):
        return float(t_mech(ctx.t, w))
    return float(t_mech)


def _sat(i, i_sat):
    """Magnetising characteristic: linear for small currents, saturating towards i_sat (None = linear)."""
    return i if not i_sat else i_sat * math.tanh(i / i_sat)


def _node_v(x, k):
    return x[k] if k >= 0 else 0.0


class SynchronousGenerator(Element):
    """Three-phase synchronous machine (generator or motor).

    Nodes: a, b, c, n (neutral; "0" for a grounded star) and, for a wound field, f1, f2.

    rated_vll, freq   rated line-to-line voltage (V rms) and frequency (Hz) at rated field current
    pole_pairs        pole pairs p (electrical speed = p x mechanical speed)
    xs, ra            synchronous reactance and stator resistance, ohm per phase
    j, bf             rotor inertia (kg m^2) and friction (N m s/rad)
    if_rated          field current that gives the rated no-load voltage at rated speed; rf, lf the field winding
    if_sat            optional saturation of the field characteristic (None = linear)
    psi               peak flux linkage per phase (Wb): a permanent-magnet machine (no field terminals)
    t_mech            prime-mover torque: number, f(t, w) or control-signal name
    w0, theta0, if0   initial speed (rad/s, default synchronous), rotor electrical angle (rad), field current (A)

    Probes: I(W) = phase-a current, Ia/Ib/Ic, If, speed (rad/s), rpm, freq (Hz electrical), Te (N m), Pe (W, air-gap
    power delivered by the machine: positive when generating), Ea (phase-a EMF), theta.
    """

    def __init__(self, name, a, b, c, n="0", f1=None, f2=None, rated_vll=400.0, freq=50.0, pole_pairs=2, xs=1.0, ra=0.05,
                 j=1.0, bf=0.0, if_rated=1.0, rf=10.0, lf=1.0, if_sat=None, psi=None, t_mech=0.0, w0=None, theta0=0.0, if0=0.0):
        self.pm = psi is not None
        if not self.pm and (f1 is None or f2 is None):
            raise ValueError("a wound-field generator needs field terminals f1 f2 (or give psi= for permanent magnets)")
        super().__init__(name, a, b, c, n, *([] if self.pm else [f1, f2]))
        self.n_branch = 4 if self.pm else 5
        self.rated_vll, self.freq, self.p = float(rated_vll), float(freq), int(pole_pairs)
        if self.p < 1 or self.freq <= 0 or j <= 0:
            raise ValueError("pole_pairs >= 1, freq > 0 and j > 0 are required")
        self.we0 = TWO_PI * self.freq
        self.xs, self.ra, self.j, self.bf = float(xs), float(ra), float(j), float(bf)
        self.ls = self.xs / self.we0
        self.rf, self.lf, self.if_sat = float(rf), float(lf), (None if if_sat is None else float(if_sat))
        self.if_rated, self.if0 = float(if_rated), float(if0)
        e_pk = math.sqrt(2.0) * self.rated_vll / math.sqrt(3.0)
        if self.pm:
            self.psi = float(psi)
            self.mf = 0.0
        else:
            self.psi = 0.0
            self.mf = e_pk / (self.we0 * _sat(self.if_rated, self.if_sat))        # mutual field-stator inductance
        self.t_mech = t_mech
        self.w_sync = self.we0 / self.p
        self.w0 = self.w_sync if w0 is None else float(w0)
        self.theta0 = float(theta0)

    # ---- model --------------------------------------------------------------------------------
    def emf(self, theta, w, i_f):
        """Phase EMFs (V) for a rotor electrical angle, mechanical speed and field current."""
        we = self.p * w
        pk = self.psi * we if self.pm else self.mf * we * _sat(i_f, self.if_sat)
        return tuple(pk * math.cos(theta + ph) for ph in _PHASE)

    def init(self, ctx):
        self.w, self.th, self.i_f, self.v_f = self.w0, self.theta0, self.if0, 0.0
        self.i = (0.0, 0.0, 0.0)
        self.v = (0.0, 0.0, 0.0)
        self.e = self.emf(self.th, self.w, self.i_f)
        self.te = 0.0
        self._tm = 0.0

    def _rs(self, ctx):
        if ctx.method == "dc":
            return self.ra, self.rf
        return (self.ra + (2.0 if ctx.method == "trap" else 1.0) * self.ls / ctx.dt,
                (self.rf + (2.0 if ctx.method == "trap" else 1.0) * self.lf / ctx.dt))

    def stamp_A(self, A, ctx):
        nodes = self.idx
        rs, rfe = self._rs(ctx)
        for k in range(3):
            a, n, kb = nodes[k], nodes[3], self.br[k]
            if a >= 0:
                A[a, kb] += 1
                A[kb, a] += 1
            if n >= 0:
                A[n, kb] -= 1
                A[kb, n] -= 1
            A[kb, kb] -= rs
        kw = self.br[-1]
        if not self.pm:
            f1, f2, kf = nodes[4], nodes[5], self.br[3]
            if f1 >= 0:
                A[f1, kf] += 1
                A[kf, f1] += 1
            if f2 >= 0:
                A[f2, kf] -= 1
                A[kf, f2] -= 1
            A[kf, kf] -= rfe
        if ctx.method == "dc":
            A[kw, kw] += 1.0                                   # speed held at w0 for the operating point
        else:
            A[kw, kw] += self.j / ctx.dt + self.bf

    def stamp_b(self, rhs, ctx):
        dt = ctx.dt
        kw = self.br[-1]
        if ctx.method == "dc":
            e1 = self.emf(self.th, self.w, self.i_f)
            for k in range(3):
                rhs[self.br[k]] += e1[k]
            if not self.pm:
                rhs[self.br[3]] += 0.0
            rhs[kw] += self.w0
            self._tm = _tm_value(self.t_mech, ctx, self.w)
            return
        th1 = self.th + self.p * self.w * dt                   # rotor angle predicted from the last speed
        e1 = self.emf(th1, self.w, self.i_f)
        trap = ctx.method == "trap"
        for k in range(3):
            if trap:
                rhs[self.br[k]] += e1[k] + self.e[k] - self.v[k] + (self.ra - 2.0 * self.ls / dt) * self.i[k]
            else:
                rhs[self.br[k]] += e1[k] - self.ls / dt * self.i[k]
        if not self.pm:
            kf = self.br[3]
            if trap:
                rhs[kf] += -self.v_f + (self.rf - 2.0 * self.lf / dt) * self.i_f
            else:
                rhs[kf] += -self.lf / dt * self.i_f
        self._tm = _tm_value(self.t_mech, ctx, self.w)
        w_floor = max(abs(self.w), 1e-3 * self.w_sync)
        te_lag = -sum(self.e[k] * self.i[k] for k in range(3)) / w_floor
        rhs[kw] += self.j / dt * self.w + self._tm - te_lag

    def update(self, x, ctx):
        n = self.idx[3]
        self.v = tuple(_node_v(x, self.idx[k]) - _node_v(x, n) for k in range(3))
        self.i = tuple(float(x[self.br[k]]) for k in range(3))
        w1 = float(x[self.br[-1]])
        self.th = (self.th + self.p * 0.5 * (self.w + w1) * ctx.dt) % TWO_PI
        self.w = w1
        if not self.pm:
            self.i_f = float(x[self.br[3]])
            self.v_f = _node_v(x, self.idx[4]) - _node_v(x, self.idx[5])
        self.e = self.emf(self.th, self.w, self.i_f)
        self.te = -sum(self.e[k] * self.i[k] for k in range(3)) / max(abs(self.w), 1e-3 * self.w_sync)

    def current(self, x):
        return float(x[self.br[0]])

    def voltage(self, x):
        return _node_v(x, self.idx[0]) - _node_v(x, self.idx[3])

    def probes(self, x):
        nm = self.name
        out = {f"I({nm})": self.i[0], f"Ia({nm})": self.i[0], f"Ib({nm})": self.i[1], f"Ic({nm})": self.i[2],
               f"speed({nm})": self.w, f"rpm({nm})": self.w * 60.0 / TWO_PI, f"freq({nm})": self.p * self.w / TWO_PI,
               f"Te({nm})": self.te, f"Pe({nm})": self.te * self.w, f"Ea({nm})": self.e[0], f"theta({nm})": self.th}
        if not self.pm:
            out[f"If({nm})"] = self.i_f
        return out


class DCGenerator(Element):
    """DC machine with armature and field windings (generator or motor).

        armature   v(a) - v(b) = e + Ra i + La di/dt          e = kv * phi(if) * w
        field      v(f1) - v(f2) = Rf if + Lf dif/dt           phi = tanh-saturated field current + residual flux
        shaft      J dw/dt = Tm + kv * phi * i - B w            (i < 0 while generating)

    Wire the field to make the machine separately excited (field terminals on another source), shunt (field across the
    armature: self-excited, builds up from the residual flux) or series (field in the armature path).

    v_rated, rpm_rated, if_rated  armature voltage at that speed and field current (sets the constant kv)
    residual          residual flux as a fraction of the rated flux (needed for a shunt machine to start)
    Probes: I(N) = armature current, If, speed, rpm, Te, Ea, flux.
    """
    n_branch = 3

    def __init__(self, name, a, b, f1, f2, v_rated=230.0, rpm_rated=1500.0, if_rated=1.0, ra=0.5, la=5e-3, rf=100.0, lf=10.0,
                 j=0.5, bf=0.0, if_sat=None, residual=0.02, t_mech=0.0, w0=None, if0=0.0):
        super().__init__(name, a, b, f1, f2)
        self.ra, self.la, self.rf, self.lf = float(ra), float(la), float(rf), float(lf)
        self.j, self.bf, self.if_rated, self.if_sat = float(j), float(bf), float(if_rated), (None if if_sat is None else float(if_sat))
        self.w_rated = float(rpm_rated) * TWO_PI / 60.0
        self.phi_rated = _sat(self.if_rated, self.if_sat)
        self.kv = float(v_rated) / (self.w_rated * self.phi_rated)
        self.phi_res = float(residual) * self.phi_rated
        self.t_mech = t_mech
        self.w0 = self.w_rated if w0 is None else float(w0)
        self.if0 = float(if0)

    def phi(self, i_f):
        return _sat(i_f, self.if_sat) + self.phi_res

    def init(self, ctx):
        self.w, self.i_f, self.i_a, self.v_a, self.v_f = self.w0, self.if0, 0.0, 0.0, 0.0
        self._tm = 0.0

    def stamp_A(self, A, ctx):
        a, b, f1, f2 = self.idx
        ka, kf, kw = self.br
        fac = 0.0 if ctx.method == "dc" else (2.0 if ctx.method == "trap" else 1.0) / ctx.dt
        for node, k, s in ((a, ka, 1), (b, ka, -1), (f1, kf, 1), (f2, kf, -1)):
            if node >= 0:
                A[node, k] += s
                A[k, node] += s
        A[ka, ka] -= self.ra + fac * self.la
        A[kf, kf] -= self.rf + fac * self.lf
        if ctx.method == "dc":
            A[kw, kw] += 1.0
        else:
            A[kw, kw] += self.j / ctx.dt + self.bf

    def stamp_b(self, rhs, ctx):
        ka, kf, kw = self.br
        e1 = self.kv * self.phi(self.i_f) * self.w
        self._tm = _tm_value(self.t_mech, ctx, self.w)
        if ctx.method == "dc":
            rhs[ka] += e1
            rhs[kw] += self.w0
            return
        dt = ctx.dt
        if ctx.method == "trap":
            e0 = self._e_prev
            rhs[ka] += e1 + e0 - self.v_a + (self.ra - 2.0 * self.la / dt) * self.i_a
            rhs[kf] += -self.v_f + (self.rf - 2.0 * self.lf / dt) * self.i_f
        else:
            rhs[ka] += e1 - self.la / dt * self.i_a
            rhs[kf] += -self.lf / dt * self.i_f
        rhs[kw] += self.j / dt * self.w + self._tm + self.kv * self.phi(self.i_f) * self.i_a

    @property
    def _e_prev(self):
        return self.kv * self.phi(self.i_f) * self.w

    def update(self, x, ctx):
        a, b, f1, f2 = self.idx
        ka, kf, kw = self.br
        self.i_a, self.i_f, self.w = float(x[ka]), float(x[kf]), float(x[kw])
        self.v_a = _node_v(x, a) - _node_v(x, b)
        self.v_f = _node_v(x, f1) - _node_v(x, f2)

    def current(self, x):
        return float(x[self.br[0]])

    def voltage(self, x):
        return _node_v(x, self.idx[0]) - _node_v(x, self.idx[1])

    def probes(self, x):
        nm = self.name
        return {f"I({nm})": self.i_a, f"If({nm})": self.i_f, f"speed({nm})": self.w, f"rpm({nm})": self.w * 60.0 / TWO_PI,
                f"Te({nm})": self.kv * self.phi(self.i_f) * self.i_a, f"Ea({nm})": self.kv * self.phi(self.i_f) * self.w,
                f"flux({nm})": self.phi(self.i_f)}
