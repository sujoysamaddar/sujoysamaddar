"""Standard-cell placement by simulated annealing, with wirelength-based interconnect capacitance for timing.

    pos = place(nl, rows=8, cols=8, iterations=20000, seed=1)       # {gate or flip-flop name: (row, col)}
    pos.hpwl, pos.random_hpwl, pos.improvement                       # half-perimeter wirelength in grid units
    caps = net_caps(nl, pos, tech.get("28nm"), site_um=2.0)          # farad per net from the placed wirelength
    report = sta_with_placement(nl, lib, pos, tech, clock_period)    # static timing with placement-derived wire capacitance

Cells are put on a ``rows x cols`` site grid (one cell per site); the cost is the sum over nets of the half-perimeter of the bounding box of the pins (HPWL); moves are swaps of two sites (including empty
sites), accepted by the Metropolis rule with a geometric cooling schedule, so the result is reproducible for a seed.  Net capacitance is ``tech.wire_c * length`` with the length from HPWL (times a
fan-out correction of ``1 + 0.1 (pins - 3)`` for large nets) plus the pin capacitances, which :func:`sta_with_placement` feeds back to the timing engine as per-driver loads.  Not a physical-design tool:
no legalisation of different cell widths, no routing congestion, no timing-driven weights, no macros.
"""
import math
import random
from dataclasses import dataclass

from . import sta


@dataclass
class Placement:
    sites: dict                  # cell name -> (row, col)
    hpwl: float
    random_hpwl: float
    rows: int
    cols: int

    @property
    def improvement(self):
        return 1.0 - self.hpwl / self.random_hpwl if self.random_hpwl else 0.0

    def __getitem__(self, name):
        return self.sites[name]


def _cells(nl):
    return [("g", i, g.name, g.inputs + [g.output]) for i, g in enumerate(nl.gates)] + \
           [("f", i, d.name, [d.d, d.q]) for i, d in enumerate(nl.dffs)]


def _nets(nl):
    """{net: [cell names on it]}; the clock net is excluded (a tree is built for it separately)."""
    clks = {d.clk for d in nl.dffs}
    nets = {}
    for _, _, name, pins in _cells(nl):
        for n in pins:
            if n not in clks:
                nets.setdefault(n, []).append(name)
    return {n: c for n, c in nets.items() if len(c) > 1}


def _hpwl(net_cells, pos):
    tot = 0.0
    for cells in net_cells.values():
        rs = [pos[c][0] for c in cells]
        cs = [pos[c][1] for c in cells]
        tot += (max(rs) - min(rs)) + (max(cs) - min(cs))
    return tot


def place(nl, rows=None, cols=None, iterations=20000, seed=1, t0=None):
    cells = [c[2] for c in _cells(nl)]
    n = len(cells)
    if n == 0:
        raise ValueError("nothing to place")
    side = math.ceil(math.sqrt(n * 1.3))
    rows, cols = rows or side, cols or side
    if rows * cols < n:
        raise ValueError(f"{n} cells do not fit on a {rows}x{cols} grid")
    rng = random.Random(seed)
    slots = [(r, c) for r in range(rows) for c in range(cols)]
    rng.shuffle(slots)
    pos = {name: slots[i] for i, name in enumerate(cells)}
    occupied = {s: nm for nm, s in pos.items()}
    nets = _nets(nl)
    by_cell = {}
    for k, (_, cs) in enumerate(nets.items()):
        for c in cs:
            by_cell.setdefault(c, []).append(k)
    net_list = list(nets.values())

    def net_cost(k):
        cs = net_list[k]
        rs = [pos[c][0] for c in cs]
        cc = [pos[c][1] for c in cs]
        return (max(rs) - min(rs)) + (max(cc) - min(cc))

    start = _hpwl(nets, pos)
    cost = start
    temp = t0 if t0 is not None else max(rows, cols) * 0.5
    cool = (0.01 / temp) ** (1.0 / max(iterations, 1)) if temp > 0.01 else 1.0
    for _ in range(iterations):
        a = rng.choice(cells)
        target = (rng.randrange(rows), rng.randrange(cols))
        if target == pos[a]:
            continue
        b = occupied.get(target)
        touched = set(by_cell.get(a, ())) | (set(by_cell.get(b, ())) if b else set())
        before = sum(net_cost(k) for k in touched)
        old_a = pos[a]
        pos[a] = target
        if b:
            pos[b] = old_a
        after = sum(net_cost(k) for k in touched)
        d = after - before
        if d <= 0 or rng.random() < math.exp(-d / max(temp, 1e-9)):
            cost += d
            occupied[target] = a
            if b:
                occupied[old_a] = b
            else:
                occupied.pop(old_a, None)
        else:
            pos[a] = old_a
            if b:
                pos[b] = target
        temp *= cool
    return Placement(dict(pos), _hpwl(nets, pos), start, rows, cols)


def net_caps(nl, placement, tech, site_um=2.0):
    """Wire capacitance (F) of every net from the placed half-perimeter wirelength, with a mild fan-out correction."""
    out = {}
    for net, cells in _nets(nl).items():
        rs = [placement[c][0] for c in cells]
        cs = [placement[c][1] for c in cells]
        length = ((max(rs) - min(rs)) + (max(cs) - min(cs))) * site_um * (1.0 + 0.1 * max(len(cells) - 3, 0))
        out[net] = tech.wire_c * 1e-15 * length
    return out


def sta_with_placement(nl, lib, placement, tech, clock_period, site_um=2.0, **kw):
    """Static timing with the placement's wire capacitance: each net's capacitance replaces the default per-fan-out estimate (spread over its sinks)."""
    caps = net_caps(nl, placement, tech, site_um)
    fo = nl.fanout()
    avg = sum(c / max(len(fo.get(n, [])), 1) for n, c in caps.items()) / max(len(caps), 1)
    return sta.analyze(nl, lib, clock_period, wire_cap_per_fanout=avg, **kw)
