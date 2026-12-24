"""Clock-tree estimation: H-tree buffering of N sinks over a die, skew from variation, insertion delay and power.

    t = tech.get("28nm")
    ct = htree(t, sinks=50_000, die_mm=2.0, sink_cap_ff=1.5)
    ct.levels, ct.buffers, ct.insertion_delay_ps, ct.skew_ps(sigma_rel=0.05), ct.power_mw(f_clk=1e9), ct.wire_length_mm

A balanced binary H-tree with a buffer at every branch: level ``k`` splits the region in two, the wire from the parent buffer to each child is a half-side segment of the current region, and every
leaf drives its share of sinks.  Per level the delay is the buffer's logical-effort delay driving the wire capacitance plus child buffer input, plus the Elmore delay of the wire segment
(0.38 R C) from :mod:`openpe.vlsi.interconnect`'s rules.  Skew comes from independent random variation of each buffer's delay along a root-to-leaf path (``sigma_rel`` of the stage delay, Pelgrom-like
averaging over levels), the 3-sigma figure is reported.  Not a CTS tool: no clock gating, no useful skew, no mesh, no OCV derating of shared path segments (the common path is exactly matched here).
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ClockTree:
    levels: int
    buffers: int
    wire_length_mm: float
    insertion_delay_ps: float
    stage_delays_ps: list
    total_cap_ff: float
    vdd: float
    tau_ps: float

    def skew_ps(self, sigma_rel=0.05, n=2000, seed=1):
        """3-sigma skew (ps) from per-buffer random delay variation (Monte Carlo over leaf paths)."""
        rng = np.random.default_rng(seed)
        d = np.array(self.stage_delays_ps)
        paths = (d[None, :] * (1.0 + sigma_rel * rng.standard_normal((n, len(d))))).sum(axis=1)
        return float(3.0 * paths.std())

    def power_mw(self, f_clk, activity=1.0):
        """Dynamic power of the whole tree (every clock net toggles every cycle): C Vdd^2 f."""
        return activity * self.total_cap_ff * 1e-15 * self.vdd ** 2 * f_clk * 1e3


def htree(tech, sinks, die_mm=2.0, sink_cap_ff=1.5, max_sinks_per_leaf=16, buffer_size=8.0):
    if sinks < 1 or die_mm <= 0:
        raise ValueError("need at least one sink and a positive die size")
    levels = max(1, math.ceil(math.log2(sinks / max_sinks_per_leaf))) if sinks > max_sinks_per_leaf else 1
    tau = tech.tau                                           # s
    c_in = tech.c_gate_unit * buffer_size
    stage_delays, total_len, total_cap, buffers = [], 0.0, 0.0, 1
    w, h = die_mm * 1000.0, die_mm * 1000.0                   # um
    for k in range(levels):
        # alternate the split direction: the segment from parent to child is a quarter of the region's long side
        seg = (w if k % 2 == 0 else h) / 4.0
        if k % 2 == 0:
            w /= 2.0
        else:
            h /= 2.0
        r_w = tech.wire_r * seg
        c_w = tech.wire_c * 1e-15 * seg
        nchild = 2
        c_load = nchild * (c_w + c_in)
        buf_delay = tau * (2.0 + c_load / c_in)               # BUF: p = 2, g = 1
        wire_delay = 0.38 * r_w * c_w + 0.69 * r_w * c_in
        stage_delays.append((buf_delay + wire_delay) * 1e12)
        n_seg = 2 ** (k + 1)
        total_len += n_seg * seg
        total_cap += n_seg * (c_w + c_in)
        buffers += n_seg
    leaf_sinks = sinks / 2 ** levels
    leaf_load = leaf_sinks * sink_cap_ff * 1e-15
    total_cap += 2 ** levels * leaf_load
    stage_delays.append(tau * (2.0 + leaf_load / c_in) * 1e12)
    return ClockTree(levels, buffers, total_len / 1000.0, float(sum(stage_delays)), stage_delays, total_cap * 1e15, tech.vdd, tau * 1e12)
