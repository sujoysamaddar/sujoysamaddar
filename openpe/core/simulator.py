"""Fixed time-step transient simulator.

Per time step:
  1. Gate-controlled switches take their state from control signals
     computed in the previous step.
  2. The power circuit (MNA) is solved; diodes/thyristors are iterated until
     their states are consistent with the solution.
  3. If the switch topology changed and the method is trapezoidal, the step
     is recomputed with backward Euler to suppress the numerical ringing the
     trapezoidal rule produces at discontinuities.
  4. Element histories are updated, sensors are read and the control
     circuit is evaluated.

Every distinct switch-state combination produces a matrix that is inverted
once and cached, so a converter that cycles through a handful of topologies
costs a single matrix-vector product per step.
"""
import math
import time
import warnings
from collections import OrderedDict

from .plotstyle import modern
import numpy as np

from . import elements as el
from .banks import build_banks
from .results import Results, _finish, _subplots


class _SparseSolver:
    """Sparse LU of the cached matrix (large circuits): replaces the explicit inverse."""

    def __init__(self, A, lu):
        self.A, self.lu = A, lu

    def solve(self, b):
        return self.lu.solve(b)


class _Ctx:
    """Simulation context handed to every element and block."""

    def __init__(self, sim):
        self._sim = sim
        self.t = 0.0
        self.dt = sim.dt
        self.method = sim.method
        self.signals = {}
        self.ext = {}                       # values written by an external controller (see External blocks, hil.py)
        self.x = None
        self._probes = {}
        self.source_scale = 1.0

    def node_voltage(self, node):
        if node in el.GROUND_NAMES:
            return 0.0
        return float(self.x[self._sim.node_index[node]])

    def probe(self, key):
        return self._probes[key]


class Simulator:
    def __init__(self, circuit, dt, t_end, method="trap", record_every=1,
                 t_record_start=0.0, max_iter=50, damp_switching=True,
                 cache_size=4096, record=None, gmin=1e-12, initial="ic",
                 nr_max=100, reltol=1e-4, vntol=1e-6, abstol=1e-9, adaptive=False, event_tol=2.5e-3, min_seg=0.02, banks=True, bank_min=8, sparse_min=100, stop_when=None, lte=False, lte_rel=1e-3, lte_abs=1e-6, nodeset=None):
        if method not in ("trap", "be"):
            raise ValueError("method must be 'trap' or 'be'")
        self.circuit = circuit.copy()
        self.dt, self.t_end = float(dt), float(t_end)
        self.method = method
        self.record_every = max(1, int(record_every))
        self.t_record_start = float(t_record_start)
        self.max_iter = max_iter
        self.damp_switching = damp_switching
        self.cache_size = cache_size
        self.record_filter = record
        self.gmin = gmin
        if initial not in ("ic", "op"):
            raise ValueError("initial must be 'ic' (initial conditions) or 'op' (DC operating point)")
        self.initial = initial
        self.adaptive, self.event_tol, self.min_seg = bool(adaptive), float(event_tol), float(min_seg)
        self.use_banks, self.bank_min = bool(banks), int(bank_min)
        self.sparse_min = int(sparse_min)
        self.lte, self.lte_rel, self.lte_abs = bool(lte), float(lte_rel), float(lte_abs)
        self._ns_stamps = None
        self.nodeset = dict(nodeset or {})        # {node: volts}: starting guess of the DC operating point (selects one state of a bistable circuit)
        self.stop_when = _parse_stop(stop_when)    # [(signal, op, level)]: the run ends the first step any condition holds
        self._sparse_used = False
        import importlib.util
        self.sparse_ok = importlib.util.find_spec("scipy") is not None
        self.hook = None                       # callable(ctx, step) run every step before the control blocks (hardware / software in the loop)
        self.nr_max, self.reltol = nr_max, reltol
        self.vntol, self.abstol = vntol, abstol
        self._compile()

    # ------------------------------------------------------------------
    def _compile(self):
        def flatten(e, depth=0):
            if depth > 20:
                raise RecursionError(f"element expansion too deep at {e!r}")
            out = []
            for s in e.expand():
                out += [s] if s is e else flatten(s, depth + 1)
            return out

        prims = [p for e in self.circuit.elements for p in flatten(e)]
        names = [e.name for e in prims]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate element names after expansion: {dup}")
        self.elements = prims

        nodes = []
        for e in prims:
            for n in e.nodes:
                if n not in el.GROUND_NAMES and n not in nodes:
                    nodes.append(n)
        if not any(n in el.GROUND_NAMES for e in prims for n in e.nodes):
            raise ValueError("circuit has no ground node ('0' or 'gnd')")
        self.nodes = nodes
        self.node_index = {n: i for i, n in enumerate(nodes)}
        k = len(nodes)
        for e in prims:
            e.idx = [-1 if n in el.GROUND_NAMES else self.node_index[n] for n in e.nodes]
            e.br = list(range(k, k + e.n_branch))
            k += e.n_branch
        self.size = k
        # Newton absolute tolerance: volts for node unknowns, amps for branches
        self._atol = np.full(k, self.abstol)
        self._atol[:len(nodes)] = self.vntol
        by_name = {e.name: e for e in prims}
        for e in prims:
            e._sim_nodes = self.node_index

        def lookup(name):
            if name not in by_name:
                raise ValueError(f"unknown controlling element {name!r}")
            return by_name[name]

        for e in prims:
            e.resolve(lookup)
        self.loose, self.banks = build_banks(prims, self.size, self.bank_min) if self.use_banks else (list(prims), [])
        self._probe_order = None
        self.nonlinear = [e for e in prims if e.is_nonlinear]
        self.switching = [e for e in prims if e.is_switching]
        self.gated = [e for e in self.switching if hasattr(e, "gate")]
        self.self_commutated = [e for e in self.switching if type(e).violation is not el._Switching.violation]

        self.blocks = self._order_blocks(self.circuit.blocks)
        from .changes import resolve_changes
        self._events = resolve_changes(self.circuit.changes, prims, self.circuit.blocks)
        self.direct = [b for b in self.blocks if b.feedthrough]
        # PWM blocks whose output drives a gated switch directly: their carrier crossings are exact event times
        # in adaptive mode (a DeadTime / logic block in between hides the edge, so those gates stay on the step grid)
        gate_names = {e.gate for e in self.gated}
        self._pwm_direct = [(b, [e for e in self.gated if e.gate in b.outputs]) for b in self.blocks
                            if hasattr(b, "carrier_edges") and gate_names & set(b.outputs)]
        self.delayed = [b for b in self.blocks if not b.feedthrough]

        driven = {o for b in self.blocks for o in b.outputs}
        for e in prims:
            for attr in ("gate", "signal"):
                s = getattr(e, attr, None)
                if s is not None and s not in driven:
                    raise ValueError(f"{e.name}: control signal {s!r} is not produced by any block")
            if isinstance(getattr(e, "t_load", None), str) and e.t_load not in driven:
                raise ValueError(f"{e.name}: load-torque signal {e.t_load!r} is not produced by any block")

    @staticmethod
    def _order_blocks(blocks):
        producer = {}
        for b in blocks:
            for o in b.outputs:
                producer[o] = b
        for b in blocks:
            for i in b.inputs:
                if i not in producer:
                    raise ValueError(f"block {b!r}: input signal {i!r} is not produced by any block")
        order, state = [], {}

        def visit(b, path):
            s = state.get(id(b))
            if s == 2:
                return
            if s == 1:
                cyc = " -> ".join(p.name for p in path + [b])
                raise ValueError(f"algebraic loop in control circuit: {cyc}. Insert a UnitDelay.")
            state[id(b)] = 1
            if b.feedthrough:
                for i in b.inputs:
                    visit(producer[i], path + [b])
            state[id(b)] = 2
            order.append(b)

        for b in blocks:
            visit(b, [])
        return order

    # ------------------------------------------------------------------
    def _new_stats(self):
        self._cache = OrderedDict()
        self.stats = {"steps": 0, "factorizations": 0, "nonconverged": 0, "damped_steps": 0,
                      "ambiguous_steps": 0, "newton_iterations": 0, "substepped": 0, "value_changes": 0}

    def _matrix(self, key, ctx, want_inv):
        """Linear part of the MNA matrix for a switch-state key (cached),
        plus its inverse when the circuit has no nonlinear devices."""
        entry = self._cache.get(key)
        if entry is None:
            A = np.zeros((self.size, self.size))
            for e in self.elements:
                e.stamp_A(A, ctx)
            for i in range(len(self.nodes)):
                A[i, i] += self.gmin
            entry = [A, None]
            self._cache[key] = entry
            self.stats["factorizations"] += 1
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        if want_inv and entry[1] is None:
            try:
                entry[1] = self._factor(entry[0])
            except (np.linalg.LinAlgError, RuntimeError) as exc:
                raise RuntimeError(self._singular_msg(ctx)) from exc
        return entry

    def _factor(self, A):
        """Explicit inverse for small matrices (exactly the historical behaviour); a sparse LU for large ones when SciPy is available."""
        if self.size >= self.sparse_min and self.sparse_ok:
            import scipy.sparse as sp
            import scipy.sparse.linalg as spl
            As = sp.csc_matrix(A)
            self._sparse_used = True
            return _SparseSolver(As, spl.splu(As))
        return np.linalg.inv(A)

    @staticmethod
    def _singular_msg(ctx):
        msg = (f"singular circuit matrix at t={ctx.t:g}s (floating node, loop of voltage sources "
               f"or inductor-only cut-set?)")
        if ctx.method == "dc":
            msg += (". In DC analysis inductors are short circuits and capacitors open circuits: "
                    "check for a voltage source shorted by an inductor or transformer winding, or a "
                    "node connected only through capacitors")
        try:
            from .diagnose import diagnose
            found = diagnose(ctx._sim.elements)
        except Exception:                                  # the explanation must never hide the original error
            found = []
        if found:
            msg += ". Found: " + "; ".join(str(i) for i in found)
        return msg

    def _newton(self, A_lin, rhs_lin, ctx):
        """Newton-Raphson on the nonlinear devices. Returns (x, converged)."""
        x = self._x_guess
        hist = []          # recent iterates, for limit-cycle detection
        for _ in range(self.nr_max):
            A = A_lin.copy()
            rhs = rhs_lin.copy()
            for e in self.nonlinear:
                e.limited = False
                e.stamp_nl(A, rhs, x, ctx)
            if self._ns_stamps:
                for i_, v_ in self._ns_stamps:
                    A[i_, i_] += 1.0
                    rhs[i_] += v_
            try:
                xn = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError as exc:
                raise RuntimeError(self._singular_msg(ctx)) from exc
            self.stats["newton_iterations"] += 1
            limited = any(e.limited for e in self.nonlinear)
            tol = self.reltol * np.maximum(np.abs(xn), np.abs(x)) + self._atol
            done = not limited and np.all(np.abs(xn - x) <= tol)
            if not done and not limited:
                for k, xh in enumerate(reversed(hist)):
                    if np.all(np.abs(xn - xh) <= tol):
                        # round-off limit cycle of length k+2 (ill-conditioned
                        # matrix, e.g. a galvanically isolated winding with all
                        # diodes off): accept the mean of the cycle
                        cyc = hist[len(hist) - 1 - k:] + [x]
                        self.stats["cycle_accepted"] = self.stats.get("cycle_accepted", 0) + 1
                        return np.mean(cyc, axis=0), True
            hist = (hist + [x])[-5:]
            x = xn
            if done:
                return x, True
        return x, False

    def _point(self, key, ctx):
        """Solve the circuit for fixed switch states."""
        entry = self._matrix(key, ctx, want_inv=not self.nonlinear)
        rhs = np.zeros(self.size)
        for e in self.loose:
            e.stamp_b(rhs, ctx)
        if self.banks:
            for b in self.banks:
                b.stamp_b(rhs, ctx)
        if not self.nonlinear:
            A, inv = entry
            if self._sparse_used and isinstance(inv, _SparseSolver):
                x = inv.solve(rhs)
                x += inv.solve(rhs - inv.A @ x)
                return x, True
            x = inv @ rhs
            # one step of iterative refinement: the cached explicit inverse
            # loses accuracy on ill-conditioned circuits (floating islands
            # tied by large resistances), and companion-model currents
            # (C/dt * dv) amplify that error
            x += inv @ (rhs - A @ x)
            return x, True
        return self._newton(entry[0], rhs, ctx)

    def _key(self, ctx):
        return (ctx.method, ctx.dt) + tuple(e.on for e in self.switching)

    def _solve(self, ctx):
        """Solve one step with Newton (nonlinear devices) and diode /
        thyristor state iteration. Returns (x, key, converged)."""
        seen = set()
        best = None
        for it in range(self.max_iter):
            key = self._key(ctx)
            x, nr_ok = self._point(key, ctx)
            viol = [(e.violation(x, ctx), k) for k, e in enumerate(self.self_commutated)]
            viol = [vk for vk in viol if vk[0] > 0.0]
            if not viol:
                return x, key, nr_ok
            worst = max(viol)[0]
            if best is None or worst < best[0]:
                best = (worst, x, key, [e.on for e in self.switching], nr_ok)
            if key in seen and it >= 2 * len(self.self_commutated) + 4:
                # No state is consistent for the whole step: a device current
                # crosses zero inside it (e.g. discontinuous conduction).
                # Accept the least-violating state (error <= one time step).
                _, x, key, states, nr_ok = best
                for e, st in zip(self.switching, states):
                    e.on = st
                self.stats["ambiguous_steps"] += 1
                return x, key, nr_ok
            if key in seen or it >= 8:
                # cycling: flip only the most strongly violated device
                self.self_commutated[max(viol)[1]].check(x, ctx)
            else:
                for _, k in viol:
                    self.self_commutated[k].check(x, ctx)
            seen.add(key)
        return x, key, False

    def _substeps(self, ctx):
        """Newton failed for a full step: retry it as 2, 4, ... 32 backward-
        Euler substeps (element states are restored between attempts).
        Returns (x, key, converged, element_states_updated)."""
        t_end, dt = ctx.t, ctx.dt
        t0 = t_end - dt
        snap = [dict(e.__dict__) for e in self.loose]
        bsnap = [b.snapshot() for b in self.banks]
        guess = self._x_guess.copy()
        x, key = guess, None
        for m in (2, 4, 8, 16, 32):
            ctx.dt, ctx.method = dt / m, "be"
            ok = True
            for j in range(1, m + 1):
                ctx.t = t0 + j * ctx.dt
                x, key, ok = self._solve(ctx)
                if not ok:
                    break
                self._x_guess = x
                self._update_all(x, ctx)
            if ok:
                ctx.dt, ctx.t = dt, t_end
                self.stats["substepped"] += 1
                return x, key, True, True
            for e, d in zip(self.loose, snap):
                e.__dict__.clear()
                e.__dict__.update(d)
            for b, sn in zip(self.banks, bsnap):
                b.restore(sn)
            self._x_guess = guess.copy()
        ctx.dt, ctx.t = dt, t_end
        return x, key, False, False

    # ------------------------------------------------------------------
    # adaptive stepping: event location inside a step
    def _trial(self, ctx, h, t_end, states):
        """Solve a step of length ``h`` with the switch states held fixed (no state iteration, no element update).
        Returns (x, newton_ok, worst self-commutated violation)."""
        for e, st in zip(self.switching, states):
            e.on = st
        ctx.dt, ctx.t = h, t_end
        x, ok = self._point(self._key(ctx), ctx)
        viol = max((e.violation(x, ctx) for e in self.self_commutated), default=0.0)
        return x, ok, viol

    def _advance(self, ctx, h, t_end, method, prev_key, locate=True):
        """Advance the power circuit by ``h`` to ``t_end`` (one solver step with damping, sub-stepping and, in adaptive
        mode, location of a diode / thyristor commutation that happens inside the step).  Returns the new previous key."""
        ctx.dt, ctx.t, ctx.method = h, t_end, method
        s0 = [e.on for e in self.switching]
        x, key, ok = self._solve(ctx)
        if self.adaptive and locate and self.self_commutated and h > 1e-3 * self.dt:
            sc = {id(e) for e in self.self_commutated}
            if any(e.on != s for e, s in zip(self.switching, s0) if id(e) in sc):
                t0 = t_end - h
                lo, hi = 0.0, 1.0
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    _, _, viol = self._trial(ctx, mid * h, t0 + mid * h, s0)
                    if viol > 0.0:
                        hi = mid
                    else:
                        lo = mid
                    if hi - lo < self.event_tol:
                        break
                if lo * h > 1e-3 * self.dt:
                    h1 = lo * h
                    x1, ok1, _ = self._trial(ctx, h1, t0 + h1, s0)
                    ctx.method = method
                    ctx.x = x1
                    self._x_guess = x1
                    self._update_all(x1, ctx)
                    self.stats["events_located"] += 1
                    k1 = self._key(ctx)
                    return self._advance(ctx, h - h1, t_end, method, k1, locate=False)
                for e, st in zip(self.switching, s0):          # event at the very start: nothing to split
                    e.on = st
                ctx.dt, ctx.t, ctx.method = h, t_end, method
                x, key, ok = self._solve(ctx)
        if method == "trap" and (not ok or (self.damp_switching and prev_key is not None and key[2:] != prev_key[2:])):
            ctx.method = "be"
            x, key, ok = self._solve(ctx)
            self.stats["damped_steps"] += 1
        updated = False
        if not ok and self.nonlinear:
            x, key, ok, updated = self._substeps(ctx)
        if not ok:
            self.stats["nonconverged"] += 1
        ctx.x = x
        self._x_guess = x
        if not updated:
            if self.banks:
                self._update_all(x, ctx)
            else:
                for e in self.elements:
                    e.update(x, ctx)
        return key

    def _pwm_segments(self, t0, t1, ctx):
        """Split (t0, t1] at the carrier crossings of directly-driving PWM blocks.  Returns [(t_end, {signal: value})]."""
        pts = {t1}
        eps = self.min_seg * self.dt
        for b, _ in self._pwm_direct:
            for te in b.carrier_edges(t0, t1, ctx.signals[b.inputs[0]]):
                if t0 + eps < te < t1 - eps:
                    pts.add(te)
        edges = sorted(pts)
        out, ta = [], t0
        for tb in edges:
            tm = 0.5 * (ta + tb)
            vals = {}
            for b, _ in self._pwm_direct:
                if hasattr(b, "gate_pair"):                  # modulators with their own complementary logic (dead band)
                    hi, lo = b.gate_pair(tm, ctx.signals[b.inputs[0]])
                    vals[b.outputs[0]] = hi
                    if len(b.outputs) > 1:
                        vals[b.outputs[1]] = lo
                    continue
                g = b.gate_at(tm, ctx.signals[b.inputs[0]])
                vals[b.outputs[0]] = g
                if len(b.outputs) > 1:
                    vals[b.outputs[1]] = 1.0 - g
            out.append((tb, vals))
            ta = tb
        self.stats["pwm_edges"] += len(out) - 1
        return out

    def _initial_solution(self, ctx):
        """Operating point at t=0 honouring capacitor-voltage and
        inductor-current initial conditions: a backward-Euler solve with a
        vanishingly small step turns capacitors into voltage sources (ic)
        and inductors into current sources (ic).  Element states are not
        advanced."""
        dt, ctx.dt, ctx.method = ctx.dt, ctx.dt * 1e-6, "be"
        try:
            x, _, _ = self._solve(ctx)
        except RuntimeError:
            x = np.zeros(self.size)
        finally:
            ctx.dt, ctx.method = dt, self.method
        return x

    def _dc_solve(self, ctx):
        """DC solution (capacitors open, inductors shorted) with source
        stepping as a fallback for hard-to-converge nonlinear circuits."""
        ctx.method = "dc"
        for n_ in self.nodeset:
            if n_ not in self.node_index:
                raise ValueError(f".nodeset: unknown node {n_!r}")
        guess = self._x_guess.copy()
        # DC solutions are cheap: use 1000x tighter Newton tolerances
        saved = self.reltol, self._atol
        self.reltol, self._atol = self.reltol * 1e-3, self._atol * 1e-3
        try:
            return self._dc_solve_inner(ctx, guess)
        finally:
            self.reltol, self._atol = saved

    def _dc_solve_inner(self, ctx, guess):
        if self.nodeset and self.nonlinear:           # SPICE .nodeset: a first pass with the listed nodes pulled to their values (1 S), then a free solution started from it
            self._ns_stamps = [(self.node_index[n_], float(v_)) for n_, v_ in self.nodeset.items()]
            try:
                x0, _, ok0 = self._solve(ctx)
            finally:
                self._ns_stamps = None
            if ok0:
                self._x_guess = x0
                for e in self.nonlinear:
                    e.limited = False
        x, key, ok = self._solve(ctx)
        if not ok and self.nonlinear:
            self._x_guess = np.zeros(self.size)
            for e in self.nonlinear:
                e.init(ctx)
            for lam in np.linspace(0.05, 1.0, 20):
                ctx.source_scale = float(lam)
                x, key, ok = self._solve(ctx)
                self._x_guess = x
            ctx.source_scale = 1.0
            x, key, ok = self._solve(ctx)
        if not ok:
            self._x_guess = guess
            raise RuntimeError("DC operating point did not converge")
        return x, key

    def _apply_due(self, t_from):
        """Apply scheduled value changes whose time is <= t_from (the start of
        the step about to be solved).  Matrices depend on component values, so
        the cache is dropped when anything changed."""
        n = 0
        while self._pending and self._pending[0][0] <= t_from + 1e-9 * self.dt:
            _, obj, attr, value, _ = self._pending.pop(0)
            from .changes import set_attr
            set_attr(obj, attr, value)
            n += 1
        if n:
            for b in self.banks:
                b.refresh()
            self._cache.clear()
            self.stats["value_changes"] += n

    def _prepare(self):
        """Fresh context with initialised elements and control blocks."""
        self._new_stats()
        self.stats.update(events_located=0, pwm_edges=0)
        ctx = _Ctx(self)
        ctx.x = np.zeros(self.size)
        self._x_guess = np.zeros(self.size)
        for e in self.elements:
            e.init(ctx)
        for b in self.banks:
            b.init(ctx)
        for e in self.switching:
            e.on = False
        for b in self.blocks:
            b.init(ctx)
        for b in self.blocks:
            for o in b.outputs:
                ctx.signals.setdefault(o, 0.0)
        return ctx

    def _operating_point(self, ctx):
        """Solve the DC operating point in ``ctx`` and commit element states."""
        ctx._probes = self._collect_probes(ctx.x)
        self._eval_control(ctx)
        for e in self.gated:
            e.set_gate(ctx)
        x, _ = self._dc_solve(ctx)
        ctx.x = x
        self._x_guess = x
        self._update_all(x, ctx)
        ctx._probes = self._collect_probes(x)
        return x

    # ------------------------------------------------------------------
    # SPICE-style analyses
    def operating_point(self):
        """DC operating point (.op). Returns an :class:`OPResult`."""
        ctx = self._prepare()
        x = self._operating_point(ctx)
        return OPResult(self, x, ctx._probes)

    def dc_sweep(self, source, values):
        """DC sweep (.dc) of an independent source's value. Returns
        :class:`Results` with the swept value as the x axis."""
        from .waveforms import DC
        src = next((e for e in self.elements if e.name == source), None)
        if src is None or not hasattr(src, "wave"):
            raise ValueError(f"{source!r} is not an independent source")
        ctx = self._prepare()
        rows, names = [], None
        for v in values:
            src.wave = DC(v)
            if getattr(src, "dc", None) is not None:
                src.dc = float(v)          # a separate DC value would otherwise win
            x = self._operating_point(ctx)
            if names is None:
                names = list(ctx._probes)
            rows.append(list(x[:len(self.nodes)]) + [ctx._probes[k] for k in names])
        arr = np.array(rows)
        data = OrderedDict()
        for j, n in enumerate(self.nodes):
            data[f"V({n})"] = arr[:, j]
        for j, k in enumerate(names):
            data[k] = arr[:, len(self.nodes) + j]
        meta = {"title": self.circuit.title, "xlabel": f"{source} value",
                "element_nodes": {e.name: e.nodes for e in self.elements}, "stats": dict(self.stats)}
        return Results(np.asarray(values, float), data, meta)

    def dc_sweep2(self, source1, values1, source2, values2):
        """Nested DC sweep: ``source1`` is the outer variable, ``source2`` the inner one. Returns :class:`Sweep2D`."""
        from .results import Sweep2D
        rows = []
        for v1 in values1:
            r = self.dc_sweep2_inner(source1, v1, source2, values2)
            rows.append(r)
        names = list(rows[0].names)
        data = {n: np.array([r[n] for r in rows]) for n in names}
        return Sweep2D(source1, np.asarray(values1, float), source2, np.asarray(values2, float), data)

    def dc_sweep2_inner(self, source1, value1, source2, values2):
        from .waveforms import DC
        src = next((e for e in self.elements if e.name == source1), None)
        if src is None or not hasattr(src, "wave"):
            raise ValueError(f"{source1!r} is not an independent source")
        src.wave = DC(value1)
        if getattr(src, "dc", None) is not None:
            src.dc = float(value1)
        return self.dc_sweep(source2, values2)

    def ac_analysis(self, freqs, source=None):
        """Small-signal AC analysis (.ac) about the DC operating point.

        Excitation comes from sources with a non-zero ``ac`` magnitude; if
        ``source`` is given that source gets ac=1 (all others 0).
        Returns an :class:`ACResult`.
        """
        if source is not None:
            for e in self.elements:
                if hasattr(e, "ac"):
                    e.ac = 1.0 if e.name == source else 0.0
        if not any(getattr(e, "ac", 0.0) for e in self.elements):
            raise ValueError("no AC excitation: set ac=1 on a source or pass source=")
        ctx = self._prepare()
        self._operating_point(ctx)
        ctx.method = "dc"
        freqs = np.asarray(freqs, float)
        X = np.zeros((len(freqs), self.size), complex)
        for n, f in enumerate(freqs):
            w = 2 * np.pi * f
            Y = np.zeros((self.size, self.size), complex)
            rhs = np.zeros(self.size, complex)
            for e in self.elements:
                e.stamp_ac(Y, rhs, w, ctx)
            for i in range(len(self.nodes)):
                Y[i, i] += self.gmin
            X[n] = np.linalg.solve(Y, rhs)
        return ACResult(self, freqs, X)

    def noise_analysis(self, out, freqs, ref="0", temp=27.0, source=None):
        """Small-signal noise analysis (.noise) about the DC operating point.

        Noise sources: thermal noise of resistors (4kT/R) and shot noise of PN diodes (2 q |Id|), also of LEDs and
        photodiodes that expose ``current``; BJT shot noise (collector and base) with optional ``kf``/``af`` base flicker noise; MOSFET channel thermal
        noise 4kT*gamma*gm (``gamma`` default 2/3) with optional ``kf``/``af`` flicker noise; op-amp input voltage noise ``en`` and input current noise ``i_n`` (each with an
        optional 1/f corner).  Each source is a
        current between its two nodes; the transfer to V(out) - V(ref) comes from the inverse of the AC matrix.
        Returns :class:`NoiseResult` (output noise density in V/sqrt(Hz), per-source contributions, and the input-referred
        density when ``source`` names the AC input).
        """
        from . import devices as dv
        K_B, Q = 1.380649e-23, 1.602176634e-19
        t_k = temp + 273.15
        ctx = self._prepare()
        self._operating_point(ctx)
        ctx.method = "dc"
        x = ctx.x
        idx = lambda n: -1 if n in el.GROUND_NAMES else self.node_index[n]
        o, r_ = idx(out), idx(ref)
        if o < 0 and r_ < 0:
            raise ValueError("noise output is ground")
        srcs = []
        for e in self.elements:
            if isinstance(e, el.Resistor):
                srcs.append((e.name, e.idx[0], e.idx[1], 4 * K_B * t_k / e.r))
            elif isinstance(e, dv.PNDiode):
                srcs.append((e.name, e.idx[0], e.idx[1], 2 * Q * abs(float(e.current(x)))))
            elif isinstance(e, dv.BJT):
                c_, b_, e_ = e.idx
                srcs.append((f"{e.name}.ic", c_, e_, 2 * Q * abs(e._op["ic"])))
                srcs.append((f"{e.name}.ib", b_, e_, 2 * Q * abs(e._op["ib"])))
                if e.kf:
                    srcs.append((f"{e.name}.flicker", b_, e_, _Flicker(e.kf * abs(e._op["ib"]) ** e.af)))
            elif isinstance(e, dv.MOSFET):
                d_, _, s_ = e.idx
                srcs.append((f"{e.name}.channel", d_, s_, 4 * K_B * t_k * e.gamma * abs(e._op["gm"])))
                if e.kf:
                    srcs.append((f"{e.name}.flicker", d_, s_, _Flicker(e.kf * abs(e._op["id"]) ** e.af)))
        vsrcs = []                                  # voltage-type sources: (name, element, density function) acting on a gain stage's control voltage
        for e in self.elements:
            ns = getattr(e, "noise_source", None)
            if not ns:
                continue
            if ns["en"]:
                vsrcs.append((f"{ns['owner']}.en", e, _OpAmpNoise(ns["en"], ns["fce"])))
            if ns["i_n"]:
                for pin, node in (("in+", ns["inp"]), ("in-", ns["inn"])):
                    k = idx(node)
                    if k >= 0:
                        srcs.append((f"{ns['owner']}.{pin}", k, -1, _OpAmpNoise(ns["i_n"], ns["fci"], squared=True)))
        freqs = np.asarray(freqs, float)
        contrib = {n: np.zeros(len(freqs)) for n, *_ in srcs}
        contrib.update({n: np.zeros(len(freqs)) for n, *_ in vsrcs})
        total = np.zeros(len(freqs))
        gain = np.zeros(len(freqs))
        if source is not None:
            for e in self.elements:
                if hasattr(e, "ac"):
                    e.ac = 1.0 if e.name == source else 0.0
        for k, f in enumerate(freqs):
            w = 2 * np.pi * f
            Y = np.zeros((self.size, self.size), complex)
            rhs = np.zeros(self.size, complex)
            for e in self.elements:
                e.stamp_ac(Y, rhs, w, ctx)
            for i in range(len(self.nodes)):
                Y[i, i] += self.gmin
            Yi = np.linalg.inv(Y)
            row = (Yi[o] if o >= 0 else 0) - (Yi[r_] if r_ >= 0 else 0)
            for n, a, b, psd in srcs:
                h = (row[a] if a >= 0 else 0) - (row[b] if b >= 0 else 0)
                c = abs(h) ** 2 * (psd(f) if callable(psd) else psd)
                contrib[n][k] = c
                total[k] += c
            for n, e, psd in vsrcs:
                h = row[e.idx[1]] * e.gm if isinstance(e, dv.VCCS) else row[e.br[0]] * e.gain
                c = abs(h) ** 2 * psd(f)
                contrib[n][k] = c
                total[k] += c
            if source is not None:
                gain[k] = abs(row @ rhs)
        return NoiseResult(freqs, np.sqrt(total), {n: np.sqrt(v) for n, v in contrib.items()},
                           gain if source is not None else None)

    def _eval_control(self, ctx):
        sig = ctx.signals
        for b in self.delayed:
            sig[b.outputs[0]] = b.output(ctx)
        for b in self.direct:
            y = b.step([sig[i] for i in b.inputs], ctx)
            if len(b.outputs) == 1:
                sig[b.outputs[0]] = float(y)
            else:
                for o, v in zip(b.outputs, y):
                    sig[o] = float(v)
        for b in self.delayed:
            b.update([sig[i] for i in b.inputs], ctx)

    def _update_all(self, x, ctx):
        for e in self.loose:
            e.update(x, ctx)
        for b in self.banks:
            b.update(x, ctx)

    def _collect_probes(self, x):
        pr = {}
        for e in self.loose:
            pr.update(e.probes(x))
        if self.banks:
            for b in self.banks:
                pr.update(zip(b.pnames, b.probe(x).tolist()))
        if self._probe_order is None and self.banks:           # keep the original element order for the recorded columns
            order = []
            bank_of = {id(e): b for b in self.banks for e in b.elems}
            for e in self.elements:
                b = bank_of.get(id(e))
                order += [f"I({e.name})"] if b is not None else list(e.probes(x))
            self._probe_order = order
        return pr

    # ------------------------------------------------------------------
    def _snapshot(self, ctx):
        return ([dict(e.__dict__) for e in self.loose], [b.snapshot() for b in self.banks], self._x_guess.copy(), None if ctx.x is None else ctx.x.copy())

    def _restore(self, snap, ctx):
        for e, d in zip(self.loose, snap[0]):
            e.__dict__.clear()
            e.__dict__.update(d)
        for b, sn in zip(self.banks, snap[1]):
            b.restore(sn)
        self._x_guess = snap[2].copy()
        ctx.x = None if snap[3] is None else snap[3].copy()

    def _run_lte(self, progress=False):
        """Transient with local-truncation-error step control (step doubling): ``dt`` is both the output interval and the largest step (steps land on every output time); a step is
        accepted when one full step and two half steps agree within ``lte_rel`` * |x| + ``lte_abs`` (Richardson estimate), otherwise it is halved, and it grows back when the error is small.
        The accepted (more accurate) half-step solution is kept; results are interpolated onto the uniform ``dt`` grid."""
        t_wall = time.perf_counter()
        if self.circuit.blocks or self.hook is not None:
            raise ValueError("lte step control needs a circuit without control blocks (their sampling is tied to a fixed step); use adaptive=True for switching converters")
        ctx = self._prepare()
        self._pending = list(self._events)
        self._apply_due(0.0)
        x = self._operating_point(ctx) if self.initial == "op" else self._initial_solution(ctx)
        if self.initial == "op":
            ctx.method = self.method
        ctx.x, self._x_guess = x, x
        ctx._probes = self._collect_probes(x)
        self._rec_names = None
        names = self._record_names(ctx)
        self._rec_names = names
        self._vidx = [self.node_index[n_] for n_ in names[0]]

        def row():
            return [ctx.x[i] for i in self._vidx] + [ctx._probes[k] for k in names[1]] + [ctx.signals[k] for k in names[2]]

        ts, rows = [0.0], [row()]
        t, h_max = 0.0, self.dt
        h, h_min = h_max, self.dt / 2 ** 16
        prev_key, stopped, step_count, rejected = None, None, 0, 0
        order_den = 1.0 if self.method == "be" else 3.0                  # Richardson: 2^p - 1 with p = 2 (trapezoidal) or 1 (backward Euler)
        while t < self.t_end - 1e-12 * self.dt:
            self._apply_due(t)
            h_target = h
            h = min(h, self.t_end - t)
            grid_next = (math.floor(t / self.dt + 1e-9) + 1) * self.dt            # land on every output time so the grid values are computed, not interpolated
            if grid_next - t > 1e-9 * self.dt:
                h = min(h, grid_next - t)
            if self._pending:
                h = min(h, max(self._pending[0][0] - t, h_min))
            method = "be" if t == 0.0 and self.initial == "ic" else self.method
            s0 = self._snapshot(ctx)
            k1 = self._advance(ctx, h / 2, t + h / 2, method, prev_key, locate=False)
            k2 = self._advance(ctx, h / 2, t + h, method, k1, locate=False)
            x_half, s_half = ctx.x.copy(), self._snapshot(ctx)
            self._restore(s0, ctx)
            self._advance(ctx, h, t + h, method, prev_key, locate=False)
            ratio = float(np.max(np.abs(x_half - ctx.x) / order_den / (self.lte_rel * np.abs(x_half) + self.lte_abs)))
            if ratio > 1.0 and h > h_min * 1.0001:
                self._restore(s0, ctx)
                h = max(h / 2, h_min)
                rejected += 1
                continue
            self._restore(s_half, ctx)
            t += h
            ctx.t, ctx.dt, ctx.method = t, h, self.method
            ctx._probes = self._collect_probes(ctx.x)
            prev_key = k2
            ts.append(t)
            rows.append(row())
            step_count += 1
            stop = self._check_stop(ctx) if self.stop_when else None
            if stop:
                stopped = {"time": t, "signal": stop[0], "op": stop[1], "level": stop[2], "value": stop[3], "step": step_count}
                break
            h = min(h_target * 2, h_max) if ratio < 0.1 and h >= h_target - 1e-18 else h_target
            if progress:
                print(f"  {100 * t / self.t_end:5.1f}%  t={t:.4g}s  step={h:.3g}")
        for b in self.banks:
            b.sync()
        ts_arr, arr = np.array(ts), np.array(rows)
        t_last = ts_arr[-1]
        grid = np.arange(0.0, t_last + 1e-9 * self.dt, self.dt)
        if grid[-1] < t_last - 1e-9 * self.dt:
            grid = np.append(grid, t_last)
        grid = grid[grid >= self.t_record_start - 1e-15][::self.record_every]
        data = OrderedDict()
        cols = [f"V({n_})" for n_ in names[0]] + list(names[1]) + list(names[2])
        for j, c_ in enumerate(cols):
            data[c_] = np.interp(grid, ts_arr, arr[:, j])
        self.stats["steps"] = step_count
        self.stats["lte_rejected"] = rejected
        self.stats["cpu_time"] = time.perf_counter() - t_wall
        meta = {
            "title": self.circuit.title, "dt": self.dt, "element_nodes": {e.name: e.nodes for e in self.elements}, "stats": dict(self.stats), "stopped": stopped,
            "changes": [c.to_dict() for c in self.circuit.changes], "element_types": {e.name: type(e).__name__ for e in self.elements},
            "storage": [{"name": e.name, "kind": "C" if isinstance(e, el.Capacitor) else "L", "value": e.c if isinstance(e, el.Capacitor) else e.l}
                        for e in self.elements if isinstance(e, (el.Capacitor, el.Inductor))],
        }
        return Results(grid, data, meta)

    def run(self, progress=False):
        if self.lte:
            return self._run_lte(progress)
        t0 = time.perf_counter()
        ctx = self._prepare()
        self._pending = list(self._events)
        self._apply_due(0.0)                  # changes scheduled at t <= 0 act on the initial state
        if self.initial == "op":
            x = self._operating_point(ctx)
            ctx.method = self.method
        else:
            x = self._initial_solution(ctx)
        ctx.x = x
        self._x_guess = x
        ctx._probes = self._collect_probes(x)
        if self.hook is not None:
            self.hook(ctx, 0)
        self._eval_control(ctx)

        n_steps = int(round(self.t_end / self.dt))
        rec_t, rec = [], []
        stopped = None
        self._rec_names = None

        def record(t):
            if self._rec_names is None:
                self._rec_names = self._record_names(ctx)
                self._vidx = [self.node_index[n_] for n_ in self._rec_names[0]]
            nm = self._rec_names
            row = [ctx.x[i] for i in self._vidx]
            row += [ctx._probes[k] for k in nm[1]]
            row += [ctx.signals[k] for k in nm[2]]
            rec_t.append(t)
            rec.append(row)

        if self.t_record_start <= 0:
            record(0.0)
        prev_key = None
        next_report = 0.1
        for n in range(1, n_steps + 1):
            t0, t1 = (n - 1) * self.dt, n * self.dt
            self._apply_due(t0)
            # first step uses backward Euler: initial capacitor currents /
            # inductor voltages are unknown, which trapezoidal would mis-use
            method = "be" if n == 1 and self.initial == "ic" else self.method
            if self.adaptive and self._pwm_direct:
                ta = t0
                for tb, vals in self._pwm_segments(t0, t1, ctx):
                    ctx.signals.update(vals)
                    for e in self.gated:
                        e.set_gate(ctx)
                    prev_key = self._advance(ctx, tb - ta, tb, method, prev_key)
                    ta = tb
            else:
                ctx.t = t1
                for e in self.gated:
                    e.set_gate(ctx)
                prev_key = self._advance(ctx, self.dt, t1, method, prev_key)
            ctx.dt, ctx.t = self.dt, t1
            ctx._probes = self._collect_probes(ctx.x)
            if self.hook is not None:
                self.hook(ctx, n)
            self._eval_control(ctx)

            stop = self._check_stop(ctx) if self.stop_when else None
            if ctx.t >= self.t_record_start - 1e-15 and (n % self.record_every == 0 or stop):
                record(ctx.t)
            if stop:
                stopped = {"time": ctx.t, "signal": stop[0], "op": stop[1], "level": stop[2], "value": stop[3], "step": n}
                break
            if progress and n / n_steps >= next_report:
                print(f"  {100 * n / n_steps:5.1f}%  t={ctx.t:.4g}s")
                next_report += 0.1
        for b in self.banks:
            b.sync()
        self.stats["steps"] = stopped["step"] if stopped else n_steps
        self.stats["cpu_time"] = time.perf_counter() - t0
        if self.stats["nonconverged"]:
            warnings.warn(f"switch-state iteration did not converge in {self.stats['nonconverged']} steps")

        data = OrderedDict()
        arr = np.array(rec) if rec else np.zeros((0, 0))
        names = self._rec_names
        if names is not None:
            cols = [f"V({n_})" for n_ in names[0]] + list(names[1]) + list(names[2])
            for j, c in enumerate(cols):
                data[c] = arr[:, j]
        meta = {
            "title": self.circuit.title,
            "dt": self.dt,
            "element_nodes": {e.name: e.nodes for e in self.elements},
            "stats": dict(self.stats),
            "stopped": stopped,                   # None, or {time, signal, op, level, value, step} of the '.stop' condition that ended the run
            "changes": [c.to_dict() for c in self.circuit.changes],
            "element_types": {e.name: type(e).__name__ for e in self.elements},
            "storage": [{"name": e.name, "kind": "C" if isinstance(e, el.Capacitor) else "L",
                         "value": e.c if isinstance(e, el.Capacitor) else e.l}
                        for e in self.elements if isinstance(e, (el.Capacitor, el.Inductor))],
        }
        return Results(np.array(rec_t), data, meta)

    def _check_stop(self, ctx):
        for sig, op, level in self.stop_when:
            if sig.startswith("V(") and sig.endswith(")"):
                inner = sig[2:-1]
                try:
                    if "," in inner:
                        a, b = (t.strip() for t in inner.split(","))
                        v = ctx.node_voltage(a) - ctx.node_voltage(b)
                    else:
                        v = ctx.node_voltage(inner)
                except KeyError:
                    raise ValueError(f"stop condition: unknown signal {sig!r}") from None
            elif sig in ctx._probes:
                v = ctx._probes[sig]
            elif sig in ctx.signals:
                v = ctx.signals[sig]
            else:
                raise ValueError(f"stop condition: unknown signal {sig!r}")
            if (op == ">" and v > level) or (op == "<" and v < level):
                return sig, op, level, float(v)
        return None

    def _record_names(self, ctx):
        f = self.record_filter
        nodes = list(self.nodes)
        probes = list(ctx._probes.keys())
        if self._probe_order is not None:
            have = set(probes)
            probes = [k for k in self._probe_order if k in have] + [k for k in probes if k not in set(self._probe_order)]
        sigs = list(ctx.signals.keys())
        if f is not None:
            keep = set(f)
            nodes = [n for n in nodes if f"V({n})" in keep or n in keep]
            probes = [p for p in probes if p in keep]
            sigs = [s for s in sigs if s in keep]
        return nodes, probes, sigs


def _parse_stop(spec):
    """``stop_when`` as [(signal, '>' | '<', level)] from a tuple, a list of tuples or strings such as 'V(out) > 15'."""
    if not spec:
        return []
    if isinstance(spec, (str, tuple)):
        spec = [spec]
    out = []
    for item in spec:
        if isinstance(item, str):
            parts = item.replace(">", " > ").replace("<", " < ").split()
            if len(parts) != 3:
                raise ValueError(f"stop condition {item!r}: expected 'SIGNAL > LEVEL' or 'SIGNAL < LEVEL'")
            item = tuple(parts)
        sig, op, level = item
        if op not in (">", "<"):
            raise ValueError(f"stop condition operator must be '>' or '<', got {op!r}")
        from .units import parse_value
        out.append((str(sig), op, float(parse_value(level)) if isinstance(level, str) else float(level)))
    return out


class OPResult:
    """DC operating point: node voltages, branch currents and device data."""

    def __init__(self, sim, x, probes):
        self.voltages = OrderedDict((n, float(x[i])) for n, i in sim.node_index.items())
        self.probes = OrderedDict((k, float(v)) for k, v in probes.items())
        self.title = sim.circuit.title

    def __getitem__(self, key):
        if key in self.probes:
            return self.probes[key]
        if key.startswith("V(") and key.endswith(")"):
            inner = key[2:-1]
            if "," in inner:
                a, b = (t.strip() for t in inner.split(","))
                return self._v(a) - self._v(b)
            return self._v(inner)
        return self._v(key)

    def _v(self, n):
        return 0.0 if n in el.GROUND_NAMES else self.voltages[n]

    def table(self):
        lines = [f"Operating point: {self.title}", "", f"{'node':<16}{'voltage':>14}"]
        lines += [f"{'V(' + n + ')':<16}{v:14.6g}" for n, v in self.voltages.items()]
        lines += ["", f"{'quantity':<16}{'value':>14}"]
        lines += [f"{k:<16}{v:14.6g}" for k, v in self.probes.items()]
        return "\n".join(lines)

    def __repr__(self):
        return self.table()


class _Flicker:
    """1/f noise current density: ``k / f`` (A^2/Hz)."""

    def __init__(self, k):
        self.k = k

    def __call__(self, f):
        return self.k / max(f, 1e-30)


class _OpAmpNoise:
    """Noise density squared: ``x^2 (1 + fc / f)`` (a white floor with a 1/f corner)."""

    def __init__(self, x, fc, squared=False):
        self.x, self.fc = x, fc

    def __call__(self, f):
        return self.x * self.x * (1.0 + self.fc / max(f, 1e-30))


class NoiseResult:
    """Output noise density (V/sqrt(Hz)) versus frequency, with the contribution of every noise source."""

    def __init__(self, freq, onoise, contrib, gain=None):
        self.freq, self.onoise, self.contrib, self.gain = freq, onoise, contrib, gain

    @property
    def inoise(self):
        """Input-referred noise density (V/sqrt(Hz)): output noise divided by the gain from the AC source."""
        if self.gain is None:
            raise ValueError("pass source= to noise_analysis to get input-referred noise")
        return self.onoise / np.maximum(self.gain, 1e-300)

    def rms(self, f1=None, f2=None):
        """Integrated output noise (V rms) between f1 and f2 (default: the whole range)."""
        f = self.freq
        m = np.ones(len(f), bool)
        if f1 is not None:
            m &= f >= f1
        if f2 is not None:
            m &= f <= f2
        return float(np.sqrt(np.trapezoid(self.onoise[m] ** 2, f[m]) if hasattr(np, "trapezoid")
                             else np.trapz(self.onoise[m] ** 2, f[m])))

    def dominant(self, f):
        """Name of the largest contributor at frequency ``f``."""
        k = int(np.argmin(abs(self.freq - f)))
        return max(self.contrib, key=lambda n: self.contrib[n][k])


class ACResult:
    """Complex small-signal response vs frequency."""

    def __init__(self, sim, freqs, X):
        self.freq = freqs
        self.title = sim.circuit.title
        self._node = sim.node_index
        self._x = X
        self._branch = {e.name: e.br[0] for e in sim.elements if e.br}

    def __getitem__(self, key):
        """'V(out)', 'V(a,b)', 'out' or 'I(V1)' -> complex array."""
        if key.startswith("I(") and key.endswith(")"):
            return self._x[:, self._branch[key[2:-1]]]
        inner = key[2:-1] if key.startswith("V(") and key.endswith(")") else key
        if "," in inner:
            a, b = (t.strip() for t in inner.split(","))
            return self._nv(a) - self._nv(b)
        return self._nv(inner)

    def _nv(self, n):
        if n in el.GROUND_NAMES:
            return np.zeros(len(self.freq), complex)
        return self._x[:, self._node[n]]

    def transfer(self, out, ref=None):
        h = self[out]
        return h / self[ref] if ref else h

    def mag_db(self, out, ref=None):
        return 20 * np.log10(np.abs(self.transfer(out, ref)) + 1e-300)

    def phase_deg(self, out, ref=None):
        return np.degrees(np.unwrap(np.angle(self.transfer(out, ref))))

    def group_delay(self, out, ref=None):
        """Group delay -d(phase)/d(omega) in seconds (central differences on the unwrapped phase; needs at least three frequencies)."""
        ph = np.radians(self.phase_deg(out, ref))
        return -np.gradient(ph, 2 * np.pi * self.freq)

    def bode(self, out, ref=None):
        """Dict compatible with analysis.plot_bode()."""
        h = self.transfer(out, ref)
        return {"freq": self.freq, "gain": np.abs(h), "mag_db": self.mag_db(out, ref),
                "phase_deg": self.phase_deg(out, ref)}

    def bandwidth(self, out, ref=None, drop_db=3.0103):
        """First frequency where the gain falls drop_db below its value at
        the lowest analysed frequency (linear interpolation in log f)."""
        m = self.mag_db(out, ref)
        target = m[0] - drop_db
        idx = np.where(m < target)[0]
        if not len(idx):
            return float("nan")
        k = idx[0]
        if k == 0:
            return float(self.freq[0])
        f0, f1, m0, m1 = np.log10(self.freq[k - 1]), np.log10(self.freq[k]), m[k - 1], m[k]
        return float(10 ** (f0 + (target - m0) * (f1 - f0) / (m1 - m0)))

    def corners(self, out, ref=None, drop_db=3.0103):
        """(f_low, f_high): frequencies where the gain is drop_db below its
        peak, on either side of the peak (nan if not reached in range)."""
        m = self.mag_db(out, ref)
        k = int(np.argmax(m))
        target = m[k] - drop_db
        lf = np.log10(self.freq)

        def cross(i0, i1):
            return float(10 ** (lf[i0] + (target - m[i0]) * (lf[i1] - lf[i0]) / (m[i1] - m[i0])))

        lo = hi = float("nan")
        below = np.where(m[:k] < target)[0]
        if len(below):
            i = below[-1]
            lo = cross(i, i + 1)
        above = np.where(m[k:] < target)[0]
        if len(above):
            i = k + above[0]
            hi = cross(i - 1, i)
        return lo, hi

    def peak(self, out, ref=None):
        """(frequency, gain dB) of the maximum response."""
        m = self.mag_db(out, ref)
        k = int(np.argmax(m))
        return float(self.freq[k]), float(m[k])

    @modern
    def plot(self, *outs, ref=None, title=None, save=None, show=False):
        fig, (a1, a2) = _subplots(show, 2, 1, sharex=True, figsize=(8, 5.5))
        for o in outs:
            lbl = o if ref is None else f"{o}/{ref}"
            a1.semilogx(self.freq, self.mag_db(o, ref), label=lbl)
            a2.semilogx(self.freq, self.phase_deg(o, ref), label=lbl)
        a1.set_ylabel("magnitude (dB)")
        a2.set_ylabel("phase (deg)")
        a2.set_xlabel("frequency (Hz)")
        a1.legend(fontsize=8)
        for a in (a1, a2):
            a.grid(True, which="both", alpha=0.3)
        fig.suptitle(title or f"AC analysis: {self.title}")
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=120)
        _finish(fig, show)
        return fig
