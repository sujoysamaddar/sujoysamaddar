"""Real-time task scheduling analysis and simulation for a control firmware: periodic tasks, priorities, worst-case response times, deadline misses and the jitter they cause.

    tasks = [Task("current_loop", period=50e-6, wcet=18e-6, priority=3),
             Task("speed_loop",   period=1e-3,  wcet=60e-6, priority=2),
             Task("comms",        period=5e-3,  wcet=400e-6, priority=1, blocking=20e-6)]
    a = analyze(tasks)                      # utilisation, Liu-Layland bound, response-time analysis per task, schedulable?
    s = simulate(tasks, duration=0.05)      # preemptive fixed-priority run: measured response times, jitter, misses
    rate_monotonic(tasks)                   # priorities by period (shorter = higher)
    wcet_from_cycles(1800, mcu)             # seconds from a cycle count on an MCU profile

Fixed-priority preemptive scheduling (the usual interrupt-driven control firmware, or an RTOS), larger ``priority`` number = higher priority.  ``analyze`` uses the exact response-time recurrence
``R = C + B + sum_j ceil(R / T_j) C_j`` over higher-priority tasks (deadline defaults to the period, ``release_jitter`` and ``blocking`` are honoured); ``simulate`` runs the same task set
event by event with execution times drawn between ``bcet`` and ``wcet``, so you see the *distribution* of response times, which is what a control loop sees as computation delay and jitter
(:class:`openpe.embedded.timing.ComputationDelay` takes the numbers).  Not modelled: priority inversion through shared resources beyond the ``blocking`` term, multiple cores, cache effects, DMA contention.
"""
import heapq
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Task:
    name: str
    period: float
    wcet: float
    priority: int = 1
    deadline: float | None = None
    bcet: float | None = None               # best-case execution time (default 0.6 x wcet)
    offset: float = 0.0
    blocking: float = 0.0            # longest time a lower-priority task can hold something this task needs
    release_jitter: float = 0.0

    def __post_init__(self):
        if self.period <= 0 or self.wcet <= 0:
            raise ValueError("period and wcet must be positive")
        if self.deadline is None:
            self.deadline = self.period
        if self.bcet is None:
            self.bcet = 0.6 * self.wcet
        if self.bcet > self.wcet:
            raise ValueError("bcet must not exceed wcet")


def rate_monotonic(tasks):
    """Assign priorities by period: the shortest period gets the highest priority.  Returns new task objects."""
    order = sorted(tasks, key=lambda t: -t.period)
    out = []
    for k, t in enumerate(order, 1):
        out.append(Task(t.name, t.period, t.wcet, k, t.deadline, t.bcet, t.offset, t.blocking, t.release_jitter))
    return out


def wcet_from_cycles(cycles, mcu, margin=1.0):
    return cycles * margin / mcu.clock_hz


@dataclass
class Analysis:
    utilization: float
    ll_bound: float
    response: dict                    # name -> worst-case response time (inf if it does not converge before the deadline)
    schedulable: bool
    slack: dict

    def to_text(self):
        lines = [f"utilisation {100 * self.utilization:.1f} % (Liu-Layland bound {100 * self.ll_bound:.1f} %), " + ("schedulable" if self.schedulable else "NOT schedulable")]
        for k, r in self.response.items():
            lines.append(f"  {k:<14} worst-case response {r * 1e6:9.1f} us   slack {self.slack[k] * 1e6:9.1f} us" + ("" if self.slack[k] >= 0 else "   MISSES DEADLINE"))
        return "\n".join(lines)


def analyze(tasks):
    n = len(tasks)
    util = sum(t.wcet / t.period for t in tasks)
    bound = n * (2 ** (1.0 / n) - 1.0)
    resp, slack = {}, {}
    for t in tasks:
        hp = [u for u in tasks if u is not t and u.priority > t.priority]
        r = t.wcet + t.blocking
        for _ in range(1000):
            nxt = t.wcet + t.blocking + sum(math.ceil((r + u.release_jitter) / u.period) * u.wcet for u in hp)
            if abs(nxt - r) < 1e-15:
                break
            r = nxt
            if r + t.release_jitter > 100 * t.deadline:
                r = math.inf
                break
        resp[t.name] = r
        slack[t.name] = t.deadline - (r + t.release_jitter) if math.isfinite(r) else -math.inf
    return Analysis(util, bound, resp, all(s >= -1e-15 for s in slack.values()), slack)


@dataclass
class SimResult:
    response: dict                    # name -> array of response times
    misses: dict
    utilization: float
    busy_fraction: float
    preemptions: int

    def stats(self, name):
        r = self.response[name]
        return {"mean": float(r.mean()), "max": float(r.max()), "min": float(r.min()), "jitter": float(r.max() - r.min()), "jobs": len(r), "misses": self.misses[name]}

    def to_text(self):
        lines = [f"busy {100 * self.busy_fraction:.1f} %, {self.preemptions} preemptions"]
        for k in self.response:
            s = self.stats(k)
            lines.append(f"  {k:<14} response mean {s['mean'] * 1e6:8.1f} us  max {s['max'] * 1e6:8.1f} us  jitter {s['jitter'] * 1e6:8.1f} us  misses {s['misses']}/{s['jobs']}")
        return "\n".join(lines)


def simulate(tasks, duration, seed=1):
    """Event-driven preemptive fixed-priority run; execution times uniform in [bcet, wcet], releases jittered by up to ``release_jitter``."""
    rng = np.random.default_rng(seed)
    releases = []                                   # (time, seq, task)
    seq = 0
    for t in tasks:
        k = 0
        while t.offset + k * t.period < duration:
            j = rng.uniform(0, t.release_jitter) if t.release_jitter else 0.0
            heapq.heappush(releases, (t.offset + k * t.period + j, seq, t, t.offset + k * t.period))
            seq += 1
            k += 1
    ready = []                                      # (-priority, release time, seq, remaining, task, nominal release)
    resp = {t.name: [] for t in tasks}
    misses = {t.name: 0 for t in tasks}
    now, busy, preempt = 0.0, 0.0, 0
    interrupted = None
    while releases or ready:
        if not ready:
            now = max(now, releases[0][0])
        while releases and releases[0][0] <= now + 1e-18:
            rt, sq, tk, nom = heapq.heappop(releases)
            heapq.heappush(ready, (-tk.priority, rt, sq, rng.uniform(tk.bcet, tk.wcet), tk, nom))
        if not ready:
            continue
        prio, rt, sq, rem, tk, nom = heapq.heappop(ready)
        if interrupted is not None and sq != interrupted:
            preempt += 1                                  # a higher-priority job took the CPU from the one that was running
            interrupted = None
        next_rel = releases[0][0] if releases else math.inf
        run = min(rem, next_rel - now) if next_rel > now else 0.0
        if next_rel <= now:
            heapq.heappush(ready, (prio, rt, sq, rem, tk, nom))
            continue
        now += run
        busy += run
        rem -= run
        if rem > 1e-18:
            heapq.heappush(ready, (prio, rt, sq, rem, tk, nom))
            interrupted = sq
        else:
            interrupted = None
            r = now - nom
            resp[tk.name].append(r)
            if r > tk.deadline + 1e-15:
                misses[tk.name] += 1
    util = sum(t.wcet / t.period for t in tasks)
    return SimResult({k: np.array(v) for k, v in resp.items()}, misses, util, busy / max(now, 1e-18), preempt)


def computation_delay(sim, task_name):
    """``(latency, jitter_rms)`` seconds for :class:`openpe.embedded.timing.ComputationDelay` from the response times a simulation measured for one task."""
    r = sim.response[task_name]
    return float(r.mean()), float(r.std())
