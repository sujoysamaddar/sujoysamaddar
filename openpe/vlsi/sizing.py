"""Logical-effort path sizing.

    stages = [Stage("NAND2"), Stage("INV"), Stage("NOR2", branch=3), Stage("INV")]
    plan = size_path(stages, c_in=lib.c_unit, c_load=64 * lib.c_unit, tech=...)     # sizes, per-stage delay, total delay in tau
    plan.path_effort, plan.best_stages, plan.delay_tau, plan.sizes

The path effort is ``F = G B H`` (logical effort x branching x electrical effort); the minimum delay on a fixed number of stages is ``N F^(1/N) + P`` and is reached when every stage
bears the same effort ``f = F^(1/N)``; the best number of stages is ``log_4 F`` for inverter-like stages.  Input capacitances are propagated backwards from the load
(``C_in = g C_out / f``).
"""
import math
from dataclasses import dataclass, field

from . import cells as cl


@dataclass
class Stage:
    cell: str
    branch: float = 1.0          # (total load + off-path load) / on-path load at the stage output


@dataclass
class PathPlan:
    stages: list
    path_effort: float
    stage_effort: float
    best_stages: float
    delay_tau: float
    parasitic_tau: float
    sizes: list = field(default_factory=list)          # input capacitance of every stage (same unit as c_in)
    delays: list = field(default_factory=list)

    def to_text(self):
        rows = [f"path effort F = {self.path_effort:.2f}, stage effort f = {self.stage_effort:.2f}, delay {self.delay_tau:.2f} tau "
                f"(parasitic {self.parasitic_tau:.1f}); best number of stages {self.best_stages:.1f} (have {len(self.stages)})"]
        rows += [f"  {s.cell:<7} Cin = {c:9.3f}  delay = {d:.2f} tau" for s, c, d in zip(self.stages, self.sizes, self.delays)]
        return "\n".join(rows)


def size_path(stages, c_in, c_load):
    """Size ``stages`` (list of :class:`Stage`) between a source of input capacitance ``c_in`` and a load ``c_load`` for minimum delay."""
    if not stages:
        raise ValueError("empty path")
    g = [cl.CELLS[s.cell].g for s in stages]
    p = [cl.CELLS[s.cell].p for s in stages]
    b = [s.branch for s in stages]
    G, B, H = math.prod(g), math.prod(b), c_load / c_in
    F = G * B * H
    n = len(stages)
    f = F ** (1.0 / n)
    sizes = [0.0] * n
    c_out = c_load
    for k in range(n - 1, -1, -1):
        sizes[k] = g[k] * b[k] * c_out / f
        c_out = sizes[k]
    delays = [g[k] * b[k] * (sizes[k + 1] if k + 1 < n else c_load) / sizes[k] + p[k] for k in range(n)]
    return PathPlan(stages, F, f, math.log(F, 4.0) if F > 1 else 0.0, sum(delays), sum(p), sizes, delays)


def buffer_chain(c_in, c_load, ratio=None):
    """Inverter chain driving a large load: number of stages (rounded to the nearest integer, even or odd as the polarity requires is the caller's choice),
    stage effort and delay (tau) for H = c_load / c_in."""
    H = c_load / c_in
    n = max(1, round(math.log(H, 4.0))) if H > 1 else 1
    f = H ** (1.0 / n)
    return n, f, n * (f + 1.0)
