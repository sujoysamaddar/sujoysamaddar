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

from ..core.elements import Element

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

    def _te(self, theta, i_f, i):
        """Generator-convention air-gap torque -p*lambda*sum(cos(theta+ph_k) i_k): defined at standstill too."""
        k = self.p * (self.psi if self.pm else self.mf * _sat(i_f, self.if_sat))
        return -k * sum(math.cos(theta + ph) * i[n] for n, ph in enumerate(_PHASE))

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
        te_lag = self._te(self.th, self.i_f, self.i)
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
        self.te = self._te(self.th, self.i_f, self.i)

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


class InductionMotor(SynchronousGenerator):
    """Three-phase squirrel-cage induction motor (stator terminals a, b, c, n).

    Model: stator voltage behind a transient inductance, with the rotor flux as a dynamic state in the stationary
    alpha-beta frame,

        v_s = rs i_s + sigma*Ls di_s/dt + (Lm/Lr) dpsi_r/dt
        dpsi_r/dt = (Lm/Tr) i_s - psi_r/Tr + j w_e psi_r        (Tr = Lr/rr, w_e = p * rotor speed)
        Te = 1.5 p (Lm/Lr) (psi_ra i_sb - psi_rb i_sa)
        J dw/dt = Te - T_load - bf w

    so direct-on-line starting, V/f drives, field-oriented control from an inverter, load steps and
    stall / braking all work.  Motoring convention: positive phase current flows INTO the machine.

    rs, rr, lls, llr, lm   stator / rotor resistance, leakage inductances and magnetising inductance (ohm, H)
    pole_pairs, j, bf      pole pairs, inertia (kg m^2) and friction (N m s/rad)
    t_load                 load torque (N m): number, f(t, w) or control-signal name (opposes rotation)
    w0                     initial mechanical speed (rad/s, default 0 = standstill)

    Probes: I(U), Ia/Ib/Ic, speed (rad/s), rpm, Te (N m), Pe (W mechanical), slip, psir (rotor flux magnitude, Wb).
    :func:`induction_motor_params` gives typical parameters from a nameplate.
    """

    def __init__(self, name, a, b, c, n="0", rs=0.5, rr=0.4, lls=2e-3, llr=2e-3, lm=60e-3, pole_pairs=2, freq=50.0,
                 j=0.05, bf=0.0, t_load=0.0, w0=0.0):
        self.rs_, self.rr, self.lm = float(rs), float(rr), float(lm)
        ls_, lr_ = lls + lm, llr + lm
        self.ls_tot, self.lr_tot = ls_, lr_
        sigma_l = ls_ - lm * lm / lr_
        super().__init__(name, a, b, c, n, rated_vll=400.0, freq=freq, pole_pairs=pole_pairs, xs=sigma_l * TWO_PI * freq,
                         ra=rs, j=j, bf=bf, psi=0.0, t_mech=0.0, w0=w0)
        self.t_load = t_load
        self.tr = lr_ / self.rr

    # alpha-beta transform of a three-phase quantity (amplitude-invariant)
    @staticmethod
    def _ab(v):
        return (2.0 / 3.0) * (v[0] - 0.5 * v[1] - 0.5 * v[2]), (v[1] - v[2]) / math.sqrt(3.0)

    @staticmethod
    def _abc(a, b):
        return (a, -0.5 * a + math.sqrt(3.0) / 2.0 * b, -0.5 * a - math.sqrt(3.0) / 2.0 * b)

    def _emf_from(self, psi, i, w):
        """Back-EMF (three phases) from rotor flux, stator current and speed (explicit)."""
        ia, ib = self._ab(i)
        we = self.p * w
        dpa = self.lm / self.tr * ia - psi[0] / self.tr - we * psi[1]
        dpb = self.lm / self.tr * ib - psi[1] / self.tr + we * psi[0]
        k = self.lm / self.lr_tot
        return self._abc(k * dpa, k * dpb)

    def emf(self, theta, w, i_f):
        return self._emf_from(self.psi_r, self.i, w)

    def _torque(self, psi, i):
        ia, ib = self._ab(i)
        return 1.5 * self.p * self.lm / self.lr_tot * (psi[0] * ib - psi[1] * ia)

    def init(self, ctx):
        self.w, self.th, self.i_f, self.v_f = self.w0, 0.0, 0.0, 0.0
        self.i = (0.0, 0.0, 0.0)
        self.v = (0.0, 0.0, 0.0)
        self.psi_r = (0.0, 0.0)
        self.e = (0.0, 0.0, 0.0)
        self.te = 0.0
        self._tm = 0.0

    def stamp_b(self, rhs, ctx):
        dt = ctx.dt
        kw = self.br[-1]
        if ctx.method == "dc":
            rhs[kw] += self.w0
            return
        e1 = self._emf_from(self.psi_r, self.i, self.w)
        trap = ctx.method == "trap"
        for k in range(3):
            if trap:
                rhs[self.br[k]] += e1[k] + self.e[k] - self.v[k] + (self.ra - 2.0 * self.ls / dt) * self.i[k]
            else:
                rhs[self.br[k]] += e1[k] - self.ls / dt * self.i[k]
        self._tm = _tm_value(self.t_load, ctx, self.w)
        te_lag = self._torque(self.psi_r, self.i)
        tl = self._tm * (1.0 if self.w >= 0 else -1.0) if self._tm else 0.0
        rhs[kw] += self.j / dt * self.w + te_lag - tl

    def update(self, x, ctx):
        n = self.idx[3]
        self.v = tuple(_node_v(x, self.idx[k]) - _node_v(x, n) for k in range(3))
        self.i = tuple(float(x[self.br[k]]) for k in range(3))
        self.w = float(x[self.br[-1]])
        if ctx.method != "dc":
            ia, ib = self._ab(self.i)
            we = self.p * self.w
            dt = ctx.dt
            a = 1.0 + dt / self.tr
            rhs_a = self.psi_r[0] + dt * self.lm / self.tr * ia
            rhs_b = self.psi_r[1] + dt * self.lm / self.tr * ib
            den = a * a + (we * dt) ** 2                       # (a - j we dt) psi = rhs
            self.psi_r = ((a * rhs_a - we * dt * rhs_b) / den, (a * rhs_b + we * dt * rhs_a) / den)
        self.e = self._emf_from(self.psi_r, self.i, self.w)
        self.te = self._torque(self.psi_r, self.i)

    def probes(self, x):
        nm = self.name
        ws = self.we0 / self.p
        return {f"I({nm})": self.i[0], f"Ia({nm})": self.i[0], f"Ib({nm})": self.i[1], f"Ic({nm})": self.i[2],
                f"speed({nm})": self.w, f"rpm({nm})": self.w * 60.0 / TWO_PI, f"Te({nm})": self.te,
                f"Pe({nm})": self.te * self.w, f"slip({nm})": (ws - self.w) / ws,
                f"psir({nm})": math.hypot(*self.psi_r)}


def induction_motor_params(power_w, vll=400.0, freq=50.0, poles=4, efficiency=0.9, pf=0.85, slip_rated=0.03,
                           inertia=None):
    """Typical equivalent-circuit parameters (dict for :class:`InductionMotor`) from a nameplate.

    Per-unit rules of thumb: leakage 0.1 pu each side, magnetising reactance 2.5 pu, rotor resistance from the
    rated slip, stator resistance equal to ~1/12 of the rotor-side loss budget.  Refine with a locked-rotor / no-load test.
    """
    p = poles // 2
    p_in = power_w / efficiency
    i_rated = p_in / (math.sqrt(3) * vll * pf)
    zb = (vll / math.sqrt(3)) / i_rated
    w = TWO_PI * freq
    rr = 0.025 * zb
    rr = max(rr, slip_rated * 0.9 * zb * 0.5)
    return dict(rs=0.025 * zb, rr=rr, lls=0.1 * zb / w, llr=0.1 * zb / w, lm=2.5 * zb / w, pole_pairs=p, freq=freq,
                j=inertia if inertia is not None else 0.02 * power_w / 1000.0 + 0.01)
