"""Design for test: stuck-at fault simulation, test-pattern generation and scan insertion.

    nl = generators.ripple_adder(4)
    faults = fault_list(nl)                              # stuck-at-0 / stuck-at-1 on every net
    res = fault_simulate(nl, patterns)                   # bit-parallel; res.coverage, res.undetected
    atpg = generate_tests(nl, target=0.99, seed=1)       # random patterns, then exhaustive search per remaining fault (<= 20 inputs)
    atpg.patterns, atpg.coverage, atpg.redundant         # redundant: proven untestable
    compacted = compact(nl, atpg.patterns)               # greedy reverse-order compaction, same coverage
    scan = insert_scan(sequential_netlist)               # every flip-flop gets a scan mux; adds scan_in, scan_out, scan_en

Full-scan view: a flip-flop's Q is a pseudo-primary input and its D a pseudo-primary output, so any sequential design is tested as combinational logic between scan cells.  The fault model is single stuck-at on
nets (stem faults; fan-out branch faults are not distinguished).  Fault simulation packs up to the whole pattern set into Python integers (one bit per pattern), so thousands of patterns on a few thousand gates are
fast.  Test generation is random-then-exhaustive, adequate for blocks with up to about 20 inputs plus scan cells; it is not a PODEM / D-algorithm implementation for large designs.
"""
import random
from dataclasses import dataclass, field

from .logic import Dff, Netlist


def _topo(nl):
    """Gates in evaluation order (flip-flop outputs and primary inputs are sources)."""
    sources = set(nl.inputs) | {d.q for d in nl.dffs}
    done, order, pending = set(sources), [], list(nl.gates)
    while pending:
        nxt = []
        for g in pending:
            if all(i in done for i in g.inputs):
                order.append(g)
                done.add(g.output)
            else:
                nxt.append(g)
        if len(nxt) == len(pending):
            raise ValueError("combinational loop or undriven net: cannot order the gates")
        pending = nxt
    return order


def _eval_word(kind, vals, mask):
    if kind == "not":
        return ~vals[0] & mask
    if kind == "buf":
        return vals[0]
    r = vals[0]
    for v in vals[1:]:
        if kind in ("and", "nand"):
            r &= v
        elif kind in ("or", "nor"):
            r |= v
        else:
            r ^= v
    return (~r & mask) if kind in ("nand", "nor", "xnor") else r


def test_inputs(nl):
    """Controllable nets in the full-scan view: primary inputs (except clocks) and flip-flop outputs."""
    clks = {d.clk for d in nl.dffs}
    return [n for n in nl.inputs if n not in clks] + [d.q for d in nl.dffs]


def test_outputs(nl):
    """Observable nets: primary outputs and flip-flop D inputs."""
    return list(nl.outputs) + [d.d for d in nl.dffs]


def fault_list(nl):
    driven = set(test_inputs(nl)) | {g.output for g in nl.gates}            # constants and unused nets carry no testable fault
    nets = sorted(driven)
    return [(n, v) for n in nets for v in (0, 1)]


def _simulate(nl, order, patterns, ins, fault=None):
    n = len(patterns)
    mask = (1 << n) - 1
    val = {}
    for k, name in enumerate(ins):
        w = 0
        for p, pat in enumerate(patterns):
            if pat[k]:
                w |= 1 << p
        val[name] = w
    if fault and fault[0] in val:
        val[fault[0]] = mask if fault[1] else 0
    for g in order:
        val[g.output] = _eval_word(g.kind, [val[i] for i in g.inputs], mask)
        if fault and g.output == fault[0]:
            val[g.output] = mask if fault[1] else 0
    return val, mask


@dataclass
class FaultResult:
    total: int
    detected: dict                 # fault -> index of the first detecting pattern
    undetected: list
    patterns: int

    @property
    def coverage(self):
        return len(self.detected) / self.total if self.total else 1.0


def fault_simulate(nl, patterns, faults=None):
    """Simulate ``patterns`` (lists of 0/1 in the order of :func:`test_inputs`) against every fault; a fault is detected when any observable net differs from the good machine."""
    order = _topo(nl)
    ins, outs = test_inputs(nl), test_outputs(nl)
    faults = faults if faults is not None else fault_list(nl)
    good, mask = _simulate(nl, order, patterns, ins)
    detected, undetected = {}, []
    for f in faults:
        bad, _ = _simulate(nl, order, patterns, ins, f)
        diff = 0
        for o in outs:
            diff |= good.get(o, 0) ^ bad.get(o, 0)
        if diff:
            detected[f] = (diff & -diff).bit_length() - 1
        else:
            undetected.append(f)
    return FaultResult(len(faults), detected, undetected, len(patterns))


@dataclass
class AtpgResult:
    patterns: list
    coverage: float
    redundant: list = field(default_factory=list)
    aborted: list = field(default_factory=list)
    total: int = 0


def generate_tests(nl, target=1.0, seed=1, random_patterns=64, max_exhaustive_inputs=20):
    """Random patterns first; each remaining fault then gets a deterministic search (exhaustive over the controllable inputs) that either finds a test or proves it redundant."""
    ins = test_inputs(nl)
    rng = random.Random(seed)
    faults = fault_list(nl)
    patterns = [[rng.getrandbits(1) for _ in ins] for _ in range(random_patterns)]
    res = fault_simulate(nl, patterns, faults)
    remaining = list(res.undetected)
    redundant, aborted = [], []
    for f in list(remaining):
        if len(ins) > max_exhaustive_inputs:
            aborted.append(f)
            remaining.remove(f)
            continue
        found = None
        total = 1 << len(ins)
        chunk = 4096
        for base in range(0, total, chunk):
            pats = [[(i >> k) & 1 for k in range(len(ins))] for i in range(base, min(base + chunk, total))]
            r = fault_simulate(nl, pats, [f])
            if f in r.detected:
                found = pats[r.detected[f]]
                break
        remaining.remove(f)
        if found is None:
            redundant.append(f)
        else:
            patterns.append(found)
            r2 = fault_simulate(nl, [found], list(remaining))          # a new test usually catches other remaining faults too
            for x in r2.detected:
                remaining.remove(x)
    final = fault_simulate(nl, patterns, faults)
    testable = len(faults) - len(redundant)
    coverage = len(final.detected) / testable if testable else 1.0
    return AtpgResult(patterns, coverage, redundant, aborted, len(faults))


def compact(nl, patterns):
    """Reverse-order greedy compaction: drop patterns that detect nothing the others do not."""
    faults = fault_list(nl)
    base = len(fault_simulate(nl, patterns, faults).detected)
    keep = list(patterns)
    for p in reversed(patterns):
        trial = [q for q in keep if q is not p]
        if trial and len(fault_simulate(nl, trial, faults).detected) == base:
            keep = trial
    return keep


def insert_scan(nl, scan_enable="scan_en", scan_in="scan_in", scan_out="scan_out"):
    """Replace every flip-flop D by a mux (``scan_en ? previous Q : functional D``) and chain the flip-flops: returns a new netlist with extra ports."""
    out = Netlist(nl.name + "_scan")
    out.inputs, out.outputs = list(nl.inputs), list(nl.outputs)
    out.nets = set(nl.nets)
    out.gates = [g for g in nl.gates]
    for n in (scan_enable, scan_in):
        out.inputs.append(n)
        out.add_net(n)
    out.add_gate("not", [scan_enable], "_scan_en_n")
    prev = scan_in
    for k, ff in enumerate(nl.dffs):
        a, b, m = f"_scan_a{k}", f"_scan_b{k}", f"_scan_d{k}"
        out.add_gate("and", [ff.d, "_scan_en_n"], a)
        out.add_gate("and", [prev, scan_enable], b)
        out.add_gate("or", [a, b], m)
        out.dffs.append(Dff(m, ff.q, ff.clk, ff.name, ff.size))
        out.add_net(m)
        prev = ff.q
    if nl.dffs:
        out.add_gate("buf", [prev], scan_out)
        out.outputs.append(scan_out)
    return out
