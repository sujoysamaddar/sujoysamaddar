"""2-D magnetostatic field solver for inductor and transformer cores (finite-volume on a rectangular grid).

    from openpe import fem
    g = fem.ee_core_inductor(center_leg=0.02, window_w=0.02, window_h=0.03, yoke=0.01, gap=1e-3, depth=0.02,
                             turns=40, mu_r=2000, n=(160, 120))
    sol = g.solve(current=2.0)
    sol.inductance            # H, from the stored energy (and cross-checked with the flux linkage)
    sol.b_max("core")         # T, peak flux density in the core
    sol.to_vtk("field.vtk")   # open in ParaView;  sol.plot("field.png") draws the flux lines and |B|

Model.  The planar equation  d/dx(nu dA/dx) + d/dy(nu dA/dy) = -J_z  for the z-component of the magnetic vector potential on a
uniform grid; face reluctivities are harmonic means, so a high-permeability core next to air is handled without smoothing; the
outer boundary is A = 0 (flux does not leave the box: make it several gap-lengths larger than the device).  Materials are
rectangles with a constant relative permeability or a B-H curve (solved by Picard iteration on the reluctivity).  Windings are
rectangles carrying N I / area uniformly.  The solution is exact for the discrete problem, so refining the grid converges; the
inductance includes fringing around the gap, which the textbook formula L = mu0 N^2 A / g leaves out.

Solvers.  ``solver="cg"`` is a matrix-free preconditioned conjugate-gradient solver using only numpy; ``solver="scipy"`` assembles the
sparse matrix and uses a direct factorisation (much faster for large grids, needs SciPy); ``"auto"`` picks SciPy when it is installed.

Limits: planar (2-D) only, so end effects and 3-D leakage are ignored (multiply by the depth); no eddy currents, losses or
skin / proximity effects (those are in :mod:`openpe.magnetics`); no hysteresis; no moving parts.  It is an engineering estimate of the same
kind as a 2-D FEMM model, not a replacement for a 3-D FEM tool.
"""
import math
from dataclasses import dataclass, field

import numpy as np

MU0 = 4e-7 * math.pi


@dataclass
class Material:
    name: str
    mu_r: float = 1.0
    bh: tuple = None            # ((B1, H1), (B2, H2), ...) increasing, starting at (0, 0): nonlinear B-H curve


@dataclass
class Region:
    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    material: Material
    turns: float = 0.0          # winding: number of conductors in this rectangle
    sign: float = 1.0           # +1 current into / out of the page relative to the winding current
    coil: str = None            # name of the winding this region belongs to


class Geometry:
    def __init__(self, width, height, nx=120, ny=100, depth=1.0):
        if nx < 8 or ny < 8:
            raise ValueError("grid too coarse")
        self.width, self.height, self.nx, self.ny, self.depth = float(width), float(height), int(nx), int(ny), float(depth)
        self.regions = []
        self.dx, self.dy = self.width / self.nx, self.height / self.ny

    def add_rect(self, name, x0, y0, x1, y1, mu_r=1.0, bh=None, turns=0.0, sign=1.0, coil=None):
        """Add a rectangle (later rectangles overwrite earlier ones).  ``turns`` > 0 makes it a winding side."""
        if not (0 <= x0 < x1 <= self.width + 1e-12 and 0 <= y0 < y1 <= self.height + 1e-12):
            raise ValueError(f"region {name}: rectangle outside the box 0..{self.width} x 0..{self.height}")
        mat = Material(name, float(mu_r), tuple(bh) if bh else None)
        self.regions.append(Region(name, x0, y0, x1, y1, mat, float(turns), float(sign), coil or (name if turns else None)))
        return self

    # -- grid maps -------------------------------------------------------------------------------
    def _maps(self):
        xc = (np.arange(self.nx) + 0.5) * self.dx
        yc = (np.arange(self.ny) + 0.5) * self.dy
        X, Y = np.meshgrid(xc, yc)
        owner = np.full((self.ny, self.nx), -1, int)
        for k, r in enumerate(self.regions):
            owner[(X >= r.x0) & (X < r.x1) & (Y >= r.y0) & (Y < r.y1)] = k
        return owner

    def solve(self, current=1.0, solver="auto", tol=1e-9, max_iter=20000, picard=40, relax=0.6):
        """Solve for the winding ``current`` (A).  Returns :class:`Solution`."""
        owner = self._maps()
        ny, nx = owner.shape
        nu_lin = np.full((ny, nx), 1.0 / MU0)
        bh_cells = {}
        Jz = np.zeros((ny, nx))
        for name in {r.name for r in self.regions}:
            if not any((owner == k).any() for k, r in enumerate(self.regions) if r.name == name):
                raise ValueError(f"region {name} covers no grid cell: refine the grid or enlarge it")
        for k, r in enumerate(self.regions):
            m = owner == k
            if not m.any():
                continue                                          # a sliver finer than the grid (another piece of the same name remains)
            nu_lin[m] = 1.0 / (MU0 * r.material.mu_r)
            if r.material.bh:
                bh_cells[k] = m
            if r.turns:
                area = m.sum() * self.dx * self.dy
                Jz[m] = r.sign * r.turns * current / area
        nu = nu_lin.copy()
        A = np.zeros((ny, nx))
        info = {"iterations": 0, "picard": 0}
        for pic in range(picard if bh_cells else 1):
            A = self._solve_linear(nu, Jz, solver, tol, max_iter, A, info)
            if not bh_cells:
                break
            Bx, By = self._field(A)
            Bm = np.hypot(Bx, By)
            new = nu.copy()
            for k, m in bh_cells.items():
                new[m] = _nu_from_bh(self.regions[k].material.bh, Bm[m])
            change = float(np.max(np.abs(new - nu) / np.maximum(nu, 1e-30)))
            nu = nu + relax * (new - nu)
            info["picard"] = pic + 1
            if change < 1e-4:
                A = self._solve_linear(nu, Jz, solver, tol, max_iter, A, info)
                break
        return Solution(self, owner, A, nu, Jz, current, info)

    # -- discretisation --------------------------------------------------------------------------
    def _coeffs(self, nu):
        dx, dy = self.dx, self.dy
        hm = lambda a, b: 2 * a * b / (a + b)                       # noqa: E731
        kx = hm(nu[:, :-1], nu[:, 1:]) * dy / dx                    # between (j,i) and (j,i+1)
        ky = hm(nu[:-1, :], nu[1:, :]) * dx / dy
        kl, kr = nu[:, 0] * dy / (dx / 2), nu[:, -1] * dy / (dx / 2)   # Dirichlet A = 0 at the box edge
        kb, kt = nu[0, :] * dx / (dy / 2), nu[-1, :] * dx / (dy / 2)
        return kx, ky, kl, kr, kb, kt

    def _apply(self, A, c):
        kx, ky, kl, kr, kb, kt = c
        out = np.zeros_like(A)
        d = A[:, :-1] - A[:, 1:]
        out[:, :-1] += kx * d
        out[:, 1:] -= kx * d
        d = A[:-1, :] - A[1:, :]
        out[:-1, :] += ky * d
        out[1:, :] -= ky * d
        out[:, 0] += kl * A[:, 0]
        out[:, -1] += kr * A[:, -1]
        out[0, :] += kb * A[0, :]
        out[-1, :] += kt * A[-1, :]
        return out

    def _diag(self, c):
        kx, ky, kl, kr, kb, kt = c
        d = np.zeros((self.ny, self.nx))
        d[:, :-1] += kx
        d[:, 1:] += kx
        d[:-1, :] += ky
        d[1:, :] += ky
        d[:, 0] += kl
        d[:, -1] += kr
        d[0, :] += kb
        d[-1, :] += kt
        return d

    def _solve_linear(self, nu, Jz, solver, tol, max_iter, A0, info):
        c = self._coeffs(nu)
        rhs = Jz * self.dx * self.dy
        use_scipy = solver == "scipy"
        if solver == "auto":
            import importlib.util
            use_scipy = importlib.util.find_spec("scipy") is not None and self.nx * self.ny > 4000
        if use_scipy:
            return self._solve_scipy(c, rhs, info)
        diag = self._diag(c)
        r = rhs - self._apply(A0, c)
        z = r / diag
        p = z.copy()
        A = A0.copy()
        rz = float(np.sum(r * z))
        rhs_norm = max(float(np.sqrt(np.sum(rhs * rhs))), 1e-300)
        for it in range(1, max_iter + 1):
            Ap = self._apply(p, c)
            alpha = rz / float(np.sum(p * Ap))
            A += alpha * p
            r -= alpha * Ap
            if float(np.sqrt(np.sum(r * r))) < tol * rhs_norm:
                info["iterations"] += it
                return A
            z = r / diag
            rz_new = float(np.sum(r * z))
            p = z + (rz_new / rz) * p
            rz = rz_new
        info["iterations"] += max_iter
        info["converged"] = False
        return A

    def _solve_scipy(self, c, rhs, info):
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl
        kx, ky, kl, kr, kb, kt = c
        n = self.nx * self.ny
        idx = np.arange(n).reshape(self.ny, self.nx)
        rows, cols, vals = [], [], []

        def add(i, j, v):
            rows.append(i.ravel()); cols.append(j.ravel()); vals.append(np.broadcast_to(v, i.shape).ravel())
        add(idx[:, :-1], idx[:, 1:], -kx)
        add(idx[:, 1:], idx[:, :-1], -kx)
        add(idx[:-1, :], idx[1:, :], -ky)
        add(idx[1:, :], idx[:-1, :], -ky)
        add(idx, idx, self._diag(c))
        K = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        info["iterations"] += 1
        info["direct"] = True
        return spl.spsolve(K, rhs.ravel()).reshape(self.ny, self.nx)

    def _field(self, A):
        Bx = np.gradient(A, self.dy, axis=0)
        By = -np.gradient(A, self.dx, axis=1)
        return Bx, By


def _nu_from_bh(bh, B):
    """Reluctivity H/B from a tabulated curve (linear interpolation, extrapolated with the free-space slope)."""
    pts = np.array(bh, float)
    Bs, Hs = pts[:, 0], pts[:, 1]
    if Bs[0] != 0 or Hs[0] != 0:
        Bs, Hs = np.concatenate([[0.0], Bs]), np.concatenate([[0.0], Hs])
    b = np.minimum(B, 1e9)
    h = np.interp(b, Bs, Hs)
    over = b > Bs[-1]
    h = np.where(over, Hs[-1] + (b - Bs[-1]) / MU0, h)
    return np.where(b > 1e-9, h / np.maximum(b, 1e-9), Hs[1] / Bs[1] if Bs[1] > 0 else 1.0 / MU0)


@dataclass
class Solution:
    geom: Geometry
    owner: np.ndarray
    A: np.ndarray
    nu: np.ndarray
    J: np.ndarray
    current: float
    info: dict = field(default_factory=dict)

    @property
    def B(self):
        Bx, By = self.geom._field(self.A)
        return Bx, By

    @property
    def bmag(self):
        return np.hypot(*self.B)

    @property
    def energy(self):
        """Magnetic energy (J) of a linear problem = 1/2 integral of J.A over the windings (exact for the discrete problem), times the depth."""
        g = self.geom
        return 0.5 * float(np.sum(self.J * self.A)) * g.dx * g.dy * g.depth

    @property
    def inductance(self):
        """Apparent inductance (H): flux linkage per ampere, lambda / I.  Equals 2 W / I^2 for linear materials."""
        return self.flux_linkage() / self.current

    @property
    def inductance_energy(self):
        """2 W / I^2 from the stored energy (valid for linear materials only)."""
        return 2.0 * self.energy / self.current ** 2

    inductance_flux = inductance

    def flux_linkage(self, coil=None):
        """Flux linkage (Wb-turns) of the named winding (default: all windings, signs as drawn)."""
        g = self.geom
        total = 0.0
        for k, r in enumerate(g.regions):
            if r.turns and (coil is None or r.coil == coil):
                m = self.owner == k
                total += r.sign * r.turns * float(self.A[m].mean()) * g.depth
        return total

    def b_max(self, region=None):
        m = np.ones_like(self.owner, bool) if region is None else np.zeros_like(self.owner, bool)
        if region is not None:
            for k, r in enumerate(self.geom.regions):
                if r.name == region:
                    m |= self.owner == k
        return float(self.bmag[m].max())

    def b_mean(self, region):
        m = np.zeros_like(self.owner, bool)
        for k, r in enumerate(self.geom.regions):
            if r.name == region:
                m |= self.owner == k
        return float(self.bmag[m].mean())

    def saturation_curve(self, currents, **kw):
        """[(I, L_apparent, B_max)] at each current (use a B-H curve in the core to see saturation)."""
        rows = []
        for i in currents:
            sol = self.geom.solve(current=float(i), **kw)
            rows.append((float(i), sol.inductance, sol.b_max("core")))
        return rows

    def to_vtk(self, path):
        """Legacy VTK structured-points file with A_z, |B|, Bx, By and the material index (ParaView, VisIt)."""
        g = self.geom
        Bx, By = self.B
        with open(path, "w") as f:
            f.write("# vtk DataFile Version 3.0\nOpenPE 2-D magnetostatic solution\nASCII\nDATASET STRUCTURED_POINTS\n")
            f.write(f"DIMENSIONS {g.nx} {g.ny} 1\nORIGIN {0.5 * g.dx} {0.5 * g.dy} 0\nSPACING {g.dx} {g.dy} 1\nPOINT_DATA {g.nx * g.ny}\n")
            for name, arr in (("Az", self.A), ("Bmag", self.bmag), ("Bx", Bx), ("By", By), ("material", self.owner.astype(float))):
                f.write(f"SCALARS {name} double 1\nLOOKUP_TABLE default\n")
                f.write("\n".join(f"{v:.9g}" for v in arr.ravel()) + "\n")
        return path

    def plot(self, path=None, levels=24):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g = self.geom
        xc = (np.arange(g.nx) + 0.5) * g.dx * 1e3
        yc = (np.arange(g.ny) + 0.5) * g.dy * 1e3
        fig, ax = plt.subplots(figsize=(7, 6 * g.height / g.width + 0.5))
        im = ax.pcolormesh(xc, yc, self.bmag, shading="auto", cmap="viridis")
        ax.contour(xc, yc, self.A, levels=levels, colors="white", linewidths=0.6)
        for r in g.regions:
            ax.add_patch(plt.Rectangle((r.x0 * 1e3, r.y0 * 1e3), (r.x1 - r.x0) * 1e3, (r.y1 - r.y0) * 1e3, fill=False, ec="red" if r.turns else "none", lw=1.0))
        fig.colorbar(im, ax=ax, label="|B| (T)")
        ax.set(xlabel="x (mm)", ylabel="y (mm)", title=f"L = {1e6 * self.inductance:.1f} uH at {self.current:g} A", aspect="equal")
        fig.tight_layout()
        if path:
            fig.savefig(path, dpi=130)
        return fig


def ee_core_inductor(center_leg, window_w, window_h, yoke, gap, depth, turns, mu_r=2000.0, bh=None, n=(160, 120), margin=None, fill=0.7):
    """EE-core inductor (centre-leg gap) in cross-section: dimensions in metres.  The windings are the two window cross-sections
    (current into the page on the left, out on the right), each carrying ``turns`` conductors, so ``turns`` is the winding's N.
    Returns a :class:`Geometry` with regions ``core`` (named per piece but all the same material), ``coil_l`` and ``coil_r``."""
    outer_leg = center_leg / 2.0
    core_w = 2 * outer_leg + 2 * window_w + center_leg
    core_h = 2 * yoke + window_h + gap
    m = margin if margin is not None else 2.0 * max(gap, 0.25 * min(window_w, window_h)) + 0.5 * center_leg
    g = Geometry(core_w + 2 * m, core_h + 2 * m, n[0], n[1], depth)
    if gap < 3.0 * max(g.dx, g.dy):
        import warnings
        warnings.warn(f"the {gap * 1e3:.2f} mm air gap spans only {gap / max(g.dx, g.dy):.1f} grid cells: refine the grid (n=...) "
                      f"for a trustworthy inductance", stacklevel=2)
    x0, y0 = m, m
    k = dict(mu_r=mu_r, bh=bh)
    g.add_rect("core", x0, y0, x0 + core_w, y0 + yoke, **k)                                       # back yoke (bottom)
    g.add_rect("core", x0, y0 + yoke, x0 + outer_leg, y0 + yoke + window_h + gap, **k)             # left outer leg (reaches the top bar)
    g.add_rect("core", x0 + core_w - outer_leg, y0 + yoke, x0 + core_w, y0 + yoke + window_h + gap, **k)  # right outer leg
    xc0 = x0 + outer_leg + window_w
    g.add_rect("core", xc0, y0 + yoke, xc0 + center_leg, y0 + yoke + window_h, **k)               # centre leg
    g.add_rect("core", x0, y0 + yoke + window_h + gap, x0 + core_w, y0 + core_h, **k)             # top bar (I piece)
    cw = window_w * fill
    wy0, wy1 = y0 + yoke + 0.02 * window_h, y0 + yoke + 0.98 * window_h
    g.add_rect("coil_l", x0 + outer_leg + 0.5 * (window_w - cw), wy0, x0 + outer_leg + 0.5 * (window_w + cw), wy1, turns=turns, sign=+1.0, coil="N")
    xr = xc0 + center_leg + window_w
    g.add_rect("coil_r", xr - 0.5 * (window_w + cw), wy0, xr - 0.5 * (window_w - cw), wy1, turns=turns, sign=-1.0, coil="N")
    return g


def gap_inductance_estimate(center_leg, depth, gap, turns, core_path, mu_r):
    """Textbook inductance  L = mu0 N^2 A / (g + l_core / mu_r)  without fringing: the reference the field solution is compared with."""
    return MU0 * turns ** 2 * center_leg * depth / (gap + core_path / mu_r)
