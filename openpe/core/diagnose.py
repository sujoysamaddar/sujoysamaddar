"""Netlist sanity checks that explain a singular matrix before (or after) the solver reports one.

    for issue in circuit.check():             # [Issue(kind, message, items)]
        print(issue)
    openpe check net.cir                      # the same from the command line (exit status 1 when something is wrong)

Findings (DC view: capacitors and current sources are open circuits, inductors and voltage sources are branches of fixed voltage):

* ``floating``     a group of nodes with no DC path to ground (only capacitors, current sources or controlled-source inputs touch it): add a large resistor to ground or an ``.ic``
* ``vloop``        a loop of voltage sources / inductors / VCVS outputs (the elements are named): remove one or add a series resistance
* ``isource-cut``  a node reached only through current sources (an ideal current into nothing)
* ``no-ground``    no element touches ground at all

The checks are conservative: semiconductors and switches count as conducting, so they never produce a false alarm; they can miss a problem that only appears for a particular on / off state.
"""
from collections import defaultdict
from dataclasses import dataclass

from . import elements as el

_OPEN_DC = ("Capacitor", "CurrentSource", "VCCS", "CCCS")        # no DC conduction between their terminals
_SENSE_ONLY = {"VCVS": 2, "VCCS": 2}                                # leading nodes that are the (driven) output; the rest only sense


@dataclass
class Issue:
    kind: str
    message: str
    items: tuple = ()

    def __str__(self):
        return f"[{self.kind}] {self.message}"


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


def _is_ground(n):
    return n in el.GROUND_NAMES


def _v_branches(e):
    """(node_a, node_b) of an element that fixes a voltage in DC, else None."""
    name = type(e).__name__
    if name in ("VoltageSource", "Inductor"):
        return e.nodes[0], e.nodes[1]
    if name in ("VCVS", "CCVS"):
        return e.nodes[0], e.nodes[1]
    return None


def _conducting_pairs(e):
    """Node pairs joined by a DC path through this element (conservative for unknown or semiconductor elements)."""
    name = type(e).__name__
    nodes = list(e.nodes)
    if name in _OPEN_DC:
        return []
    if name in _SENSE_ONLY:                                          # VCVS: output pair conducts, the sensing inputs do not
        k = _SENSE_ONLY[name]
        return [(nodes[0], nodes[1])] if k == 2 and name == "VCVS" else []
    if name == "CCVS":
        return [(nodes[0], nodes[1])]
    return [(nodes[0], n) for n in nodes[1:]]


def diagnose(elements):
    issues = []
    nodes = {n for e in elements for n in e.nodes}
    if not any(_is_ground(n) for n in nodes):
        issues.append(Issue("no-ground", "no element is connected to ground (node 0): the circuit has no reference"))
        return issues
    uf = _UF()
    for n in nodes:
        uf.find("0" if _is_ground(n) else n)
    for e in elements:
        for a, b in _conducting_pairs(e):
            uf.union("0" if _is_ground(a) else a, "0" if _is_ground(b) else b)
    groups = defaultdict(list)
    for n in sorted(nodes):
        if not _is_ground(n):
            groups[uf.find(n)].append(n)
    ground_root = uf.find("0")
    for root, members in groups.items():
        if root != ground_root:
            touch = [e for e in elements if any(n in members for n in e.nodes)]
            kinds = {type(e).__name__ for e in touch}
            forced = bool(kinds & {"CurrentSource", "CCCS", "VCCS"}) and kinds <= {"CurrentSource", "CCCS", "VCCS", "Capacitor"}
            names = ", ".join(sorted(e.name for e in touch))
            if forced:
                issues.append(Issue("isource-cut", f"node(s) {', '.join(members)} are driven only by current sources (elements: {names}): the DC voltage is undefined, add a resistor to ground", tuple(members)))
            else:
                issues.append(Issue("floating", f"node(s) {', '.join(members)} have no DC path to ground (elements: {names}): add a large resistor to ground or an initial condition", tuple(members)))
    # loops of voltage-defined branches
    uf2 = _UF()
    adj = defaultdict(list)
    for e in elements:
        br = _v_branches(e)
        if br is None:
            continue
        a, b = ("0" if _is_ground(x) else x for x in br)
        if a == b:
            issues.append(Issue("vloop", f"{e.name} has both terminals on node {a}: it is a short-circuited branch of fixed voltage", (e.name,)))
            continue
        if not uf2.union(a, b):
            path = _path(adj, a, b)
            issues.append(Issue("vloop", f"loop of voltage-defined branches: {' , '.join(path + [e.name])} (voltage sources, inductors and controlled voltage sources fix the voltage between their nodes)",
                                tuple(path + [e.name])))
        adj[a].append((b, e.name))
        adj[b].append((a, e.name))
    return issues


def _path(adj, a, b):
    """Element names along some path from node a to node b in the voltage-branch graph (breadth first)."""
    prev = {a: None}
    queue = [a]
    while queue:
        n = queue.pop(0)
        if n == b:
            break
        for m, name in adj[n]:
            if m not in prev:
                prev[m] = (n, name)
                queue.append(m)
    out = []
    n = b
    while prev.get(n):
        n, name = prev[n]
        out.append(name)
    return list(reversed(out))
