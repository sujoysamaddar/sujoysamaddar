"""Parametric gate-level designs for experiments, benchmarks and scale tests (built directly as :class:`openpe.vlsi.logic.Netlist` objects).

    nl = generators.ripple_adder(64)          # inputs a[i], b[i], cin; outputs s[i], cout
    nl = generators.array_multiplier(16)      # inputs a[i], b[i]; outputs p[0..2n-1]; about 2 n^2 full adders
    nl = generators.counter(16)               # synchronous binary counter with input clk
    nl = generators.lfsr(32, taps=(32, 22, 2, 1))     # Fibonacci LFSR, input clk (state must be seeded via LogicSim.set)

A gate count of 10^5 - 10^6 is practical in Python for short simulations and static timing; designs of 10^7 gates and beyond (true ULSI) are out of reach of a pure-Python tool.
"""
from .logic import Netlist


def _bus(nl, name, n, kind="in"):
    names = [f"{name}[{i}]" for i in range(n)]
    for x in names:
        nl.add_net(x)
    if kind == "in":
        nl.inputs += names
    return names


def _full_adder(nl, a, b, c, tag):
    x = nl.add_gate("xor", [a, b], f"{tag}_x")
    s = nl.add_gate("xor", [x, c], f"{tag}_s")
    y = nl.add_gate("and", [a, b], f"{tag}_y")
    z = nl.add_gate("and", [x, c], f"{tag}_z")
    co = nl.add_gate("or", [y, z], f"{tag}_c")
    return s, co


def ripple_adder(n):
    nl = Netlist(f"rca{n}")
    a, b = _bus(nl, "a", n), _bus(nl, "b", n)
    nl.inputs.append("cin")
    nl.add_net("cin")
    c = "cin"
    for i in range(n):
        s, c = _full_adder(nl, a[i], b[i], c, f"fa{i}")
        nl.add_gate("buf", [s], f"s[{i}]")
        nl.outputs.append(f"s[{i}]")
    nl.add_gate("buf", [c], "cout")
    nl.outputs.append("cout")
    return nl


def array_multiplier(n):
    """Unsigned n x n carry-save array multiplier with a final ripple stage."""
    nl = Netlist(f"mul{n}")
    a, b = _bus(nl, "a", n), _bus(nl, "b", n)
    pp = [[nl.add_gate("and", [a[i], b[j]], f"pp{i}_{j}") for j in range(n)] for i in range(n)]      # pp[i][j] = a_i b_j, weight i + j
    prod = []
    row = [pp[i][0] for i in range(n)]                       # weights 0 .. n-1
    prod.append(row[0])
    carry_row = None
    acc = row[1:] + [None]                                   # weights 1 .. n
    for j in range(1, n):
        new_acc, carries = [], []
        for i in range(n):
            x = pp[i][j]                                     # weight i + j
            y = acc[i]
            z = carry_row[i] if carry_row else None
            ins = [t for t in (x, y, z) if t is not None]
            if len(ins) == 3:
                s, c = _full_adder(nl, ins[0], ins[1], ins[2], f"m{j}_{i}")
            elif len(ins) == 2:
                s = nl.add_gate("xor", ins, f"m{j}_{i}_s")
                c = nl.add_gate("and", ins, f"m{j}_{i}_c")
            else:
                s, c = ins[0], None
            new_acc.append(s)
            carries.append(c)
        prod.append(new_acc[0])
        acc = new_acc[1:] + [None]
        carry_row = [c if c is not None else None for c in carries]
        carry_row = carry_row[:n]
        # carries of weight (i + j + 1) line up with acc index i of the next row
    # final ripple: add the remaining acc (weights n .. 2n-1) and the last carries
    c = None
    for i in range(n):
        ins = [t for t in (acc[i] if i < len(acc) else None, carry_row[i], c) if t is not None]
        if len(ins) == 3:
            s, c = _full_adder(nl, ins[0], ins[1], ins[2], f"f{i}")
        elif len(ins) == 2:
            s = nl.add_gate("xor", ins, f"f{i}_s")
            c = nl.add_gate("and", ins, f"f{i}_c")
        else:
            s, c = ins[0], None
        prod.append(s)
    for k, net in enumerate(prod[:2 * n]):
        nl.add_gate("buf", [net], f"p[{k}]")
        nl.outputs.append(f"p[{k}]")
    return nl


def counter(n):
    nl = Netlist(f"cnt{n}")
    nl.inputs.append("clk")
    nl.add_net("clk")
    q = [f"q[{i}]" for i in range(n)]
    for x in q:
        nl.add_net(x)
    carry = None
    for i in range(n):
        if carry is None:
            d = nl.add_gate("not", [q[0]], f"d{i}")
            carry = q[0]
        else:
            d = nl.add_gate("xor", [q[i], carry], f"d{i}")
            carry = nl.add_gate("and", [carry, q[i]], f"cy{i}") if i < n - 1 else carry
        nl.add_dff(d, q[i], "clk", name=f"ff{i}")
    nl.outputs = q
    return nl


def lfsr(n, taps):
    nl = Netlist(f"lfsr{n}")
    nl.inputs.append("clk")
    nl.add_net("clk")
    q = [f"q[{i}]" for i in range(n)]
    for x in q:
        nl.add_net(x)
    fb = q[taps[0] - 1]
    for k, tp in enumerate(taps[1:]):
        fb = nl.add_gate("xor", [fb, q[tp - 1]], f"fb{k}")
    nl.add_dff(fb, q[0], "clk", name="ff0")
    for i in range(1, n):
        nl.add_dff(q[i - 1], q[i], "clk", name=f"ff{i}")
    nl.outputs = q
    return nl
