"""C code generation from a control schematic (PSIM SimCoder / PLECS Coder style).

    from openpe import codegen
    c_src, h_src = codegen.generate_c(circuit, dt=50e-6, name="foc")
    codegen.write("out_dir", circuit, dt=50e-6, name="foc")      # foc.c, foc.h, foc_test.c

The control blocks of ``circuit`` (everything that is not a sensor) become one ANSI-C function

    void foc_step(foc_t *s, const foc_in_t *in, foc_out_t *out);

called once per control period ``dt``.  Sensor blocks (``VSENSOR``, ``ISENSOR``, ``PROBE``) become fields of the
input struct (feed them with the ADC readings); signals that nothing inside consumes become the output struct
(duty cycles: ``PWM`` blocks are replaced by their duty input, which goes to the timer compare registers).  State
(integrators, filters) lives in the ``foc_t`` struct, so several instances can run side by side.  Floating point is
``float`` by default (``real="double"`` for a PC).  The arithmetic is identical to the Python blocks: the same Tustin
coefficients, trapezoidal PI with anti-windup, so a bit-compatible comparison against the simulation is possible.

Supported blocks: Constant, Ramp, Gain, Sum, Product, Divide, Abs, Limiter, PI, Integrator, UnitDelay, LowPass / TF / PR
(Tustin biquads), Comparator, SVPWM, ABCtoDQ, DQtoABC, Ramp, PWM (duty pass-through).  Anything else raises
``NotImplementedError`` naming the block, rather than generating wrong code.
"""
import math
import os

from ..controls import blocks as ctl
from ..core.simulator import Simulator

_SENSORS = (ctl.VoltageSensor, ctl.CurrentSensor, ctl.ProbeSensor)


def _f(x):
    x = float(x)
    if math.isinf(x):
        return "INFINITY" if x > 0 else "(-INFINITY)"
    return repr(x)


def _id(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def generate_c(circuit, dt, name="ctrl", real="float", outputs=None, return_io=False):
    """Return ``(c_source, header_source)`` for the circuit's control blocks (``return_io=True`` appends the input and output
    signal-name lists, in struct order)."""
    blocks = list(circuit.blocks)
    if not blocks:
        raise ValueError("circuit has no control blocks")
    order = Simulator._order_blocks(blocks)
    sfx = "f" if real == "float" else ""
    used = {i for b in order for i in b.inputs}
    sensors = [b for b in order if isinstance(b, _SENSORS) and b.outputs[0] in used]       # a sensor nothing reads is not an input of the firmware
    inputs = [b.outputs[0] for b in sensors]
    sig = {}                       # signal name -> C expression

    def v(s):
        return sig[s]

    states, body, consumed, deferred = [], [], set(), []
    for b in order:
        consumed.update(b.inputs)
        if isinstance(b, _SENSORS):
            sig[b.outputs[0]] = f"in->{_id(b.outputs[0])}"
    n = 0
    for b in order:
        if isinstance(b, _SENSORS):
            continue
        n += 1
        t = type(b)
        u = [sig.get(i) for i in b.inputs]
        o = _id(b.outputs[0])

        def assign(k, expr, name_=None):
            var = f"v_{_id(name_ or b.outputs[k])}"
            body.append(f"    {real} {var} = {expr};")
            sig[name_ or b.outputs[k]] = var

        if t is ctl.Constant:
            assign(0, f"({real}){_f(b.value)}")
        elif t is ctl.Ramp:
            if "time_" not in " ".join(states):
                states.append(f"{real} time_;")
            y = f"({real}){_f(b.initial)} + ({real}){_f(b.slope)} * fmax{sfx}(0, s->time_ - ({real}){_f(b.t_start)})"
            if b.final is not None:
                y = f"{'fmin' if b.slope >= 0 else 'fmax'}{sfx}(({real}){_f(b.final)}, {y})"
            assign(0, y)
        elif t is ctl.Gain:
            assign(0, f"({real}){_f(b.k)} * {u[0]}")
        elif t is ctl.Sum:
            assign(0, " + ".join(f"({real}){_f(sg)} * {x}" for sg, x in zip(b.signs, u)))
        elif t is ctl.Product:
            assign(0, " * ".join(u))
        elif t is ctl.Divide:
            assign(0, f"{u[0]} / ({u[1]} == 0 ? ({real}){_f(b.eps)} : {u[1]})")
        elif t is ctl.Abs:
            assign(0, f"fabs{sfx}({u[0]})")
        elif t is ctl.Limiter:
            assign(0, f"fmin{sfx}(({real}){_f(b.hi)}, fmax{sfx}(({real}){_f(b.lo)}, {u[0]}))")
        elif t is ctl.PI:
            states += [f"{real} {o}_xi;", f"{real} {o}_ep;", "int {}_init;".format(o)]
            body += [
                f"    {real} v_{o};",
                "    {",
                f"        {real} e = {u[0]};",
                f"        {real} ep = s->{o}_init ? s->{o}_ep : e;",
                f"        {real} xn = s->{o}_xi + ({real}){_f(b.ki * dt * 0.5)} * (e + ep);",
                f"        {real} y = ({real}){_f(b.kp)} * e + xn;",
                f"        if (y > ({real}){_f(b.hi)}) {{ y = ({real}){_f(b.hi)}; if (e < 0) s->{o}_xi = xn; }}",
                f"        else if (y < ({real}){_f(b.lo)}) {{ y = ({real}){_f(b.lo)}; if (e > 0) s->{o}_xi = xn; }}",
                "        else s->{}_xi = xn;".format(o),
                f"        s->{o}_ep = e; s->{o}_init = 1; v_{o} = y;",
                "    }",
            ]
            sig[b.outputs[0]] = f"v_{o}"
        elif t is ctl.Integrator:
            states += [f"{real} {o}_y;", f"{real} {o}_up;", f"int {o}_init;"]
            lo = f"fmax{sfx}(({real}){_f(b.lo)}, " if b.lo is not None else ""
            hi = f"fmin{sfx}(({real}){_f(b.hi)}, " if b.hi is not None else ""
            expr = f"s->{o}_y + ({real}){_f(b.k * dt * 0.5)} * ({u[0]} + (s->{o}_init ? s->{o}_up : {u[0]}))"
            if hi:
                expr = hi + expr + ")"
            if lo:
                expr = lo + expr + ")"
            body += [f"    s->{o}_y = {expr};", f"    s->{o}_up = {u[0]}; s->{o}_init = 1;",
                     f"    {real} v_{o} = s->{o}_y;"]
            sig[b.outputs[0]] = f"v_{o}"
        elif t is ctl.UnitDelay:
            states.append(f"{real} {o}_y;")
            body.append(f"    {real} v_{o} = s->{o}_y;")
            sig[b.outputs[0]] = f"v_{o}"
            deferred.append(b)
        elif isinstance(b, ctl.TransferFunction):
            bb, aa = ctl._tustin(b.num, b.den, dt)
            m = len(aa) - 1
            bb = list(bb) + [0.0] * (m + 1 - len(bb))
            if m:
                states.append(f"{real} {o}_z[{m}];")
            lines = [f"    {real} x_{o} = {u[0]};", f"    {real} v_{o} = ({real}){_f(bb[0])} * x_{o}" +
                     (f" + s->{o}_z[0];" if m else ";")]
            for i in range(m):
                nxt = f"s->{o}_z[{i + 1}]" if i + 1 < m else "0"
                lines.append(f"    s->{o}_z[{i}] = {nxt} + ({real}){_f(bb[i + 1])} * x_{o} - ({real}){_f(aa[i + 1])} * v_{o};")
            body += lines
            sig[b.outputs[0]] = f"v_{o}"
        elif t is ctl.Comparator:
            if b.h:
                states.append(f"{real} {o}_y;")
                body += [f"    {{ {real} d = {u[0]} - {u[1]};",
                         f"      if (d > ({real}){_f(b.h / 2)}) s->{o}_y = 1; else if (d < ({real}){_f(-b.h / 2)}) s->{o}_y = 0; }}",
                         f"    {real} v_{o} = s->{o}_y;"]
            else:
                body.append(f"    {real} v_{o} = ({u[0]} - {u[1]}) > 0 ? 1 : 0;")
            sig[b.outputs[0]] = f"v_{o}"
        elif t is ctl.SVPWM:
            vm = f"c_{n}"
            body += [f"    {real} {vm} = ({real})0.5 * (fmax{sfx}({u[0]}, fmax{sfx}({u[1]}, {u[2]})) + fmin{sfx}({u[0]}, fmin{sfx}({u[1]}, {u[2]})));"]
            for k in range(3):
                assign(k, f"fmin{sfx}(1, fmax{sfx}(0, ({real})0.5 + ({u[k]} - {vm}) / ({real}){_f(b.vdc)}))")
        elif t is ctl.ABCtoDQ:
            tt = f"t_{n}"
            body += [f"    {real} {tt} = {u[3]} + ({real}){_f(b.offset)};"]
            s3 = f"({real}){_f(2 * math.pi / 3)}"
            assign(0, f"({real})(2.0/3.0) * ({u[0]} * cos{sfx}({tt}) + {u[1]} * cos{sfx}({tt} - {s3}) + {u[2]} * cos{sfx}({tt} + {s3}))")
            assign(1, f"-({real})(2.0/3.0) * ({u[0]} * sin{sfx}({tt}) + {u[1]} * sin{sfx}({tt} - {s3}) + {u[2]} * sin{sfx}({tt} + {s3}))")
        elif t is ctl.DQtoABC:
            tt = f"t_{n}"
            body += [f"    {real} {tt} = {u[2]} + ({real}){_f(b.offset)};"]
            s3 = f"({real}){_f(2 * math.pi / 3)}"
            for k, sh in enumerate(("", f" - {s3}", f" + {s3}")):
                assign(k, f"{u[0]} * cos{sfx}({tt}{sh}) - {u[1]} * sin{sfx}({tt}{sh})")
        elif t.__name__ in ("ADC", "ComputationDelay"):    # peripheral / timing models: the firmware reads the converter through its HAL, the delay is physical
            sig[b.outputs[0]] = u[0]
        elif t is ctl.PWM or t.__name__ == "DigitalPWM":
            sig[b.outputs[0]] = u[0]                       # duty goes to the timer compare register
            if len(b.outputs) > 1:
                sig[b.outputs[1]] = u[0]
            sig.setdefault(f"__pwm_{o}", u[0])
        else:
            raise NotImplementedError(f"code generation does not support block {t.__name__} ({b.outputs[0]})")

    for b in deferred:                      # unit delays latch their input after everything is computed
        body.append(f"    s->{_id(b.outputs[0])}_y = {sig[b.inputs[0]]};")
    if any("time_" in st for st in states):
        body.append(f"    s->time_ += ({real}){_f(dt)};")
    pwm_duty = {}
    for b in order:
        if type(b) is ctl.PWM or type(b).__name__ == "DigitalPWM":
            pwm_duty[b.outputs[0]] = b.inputs[0]
    if outputs is None:
        produced = [x for b in order if not isinstance(b, _SENSORS) for x in b.outputs]
        outs = [pwm_duty[x] for x in produced if x in pwm_duty]
        outs = list(dict.fromkeys(outs))
        if not outs:
            outs = [x for x in produced if x not in consumed and x not in pwm_duty]
        if not outs:
            raise ValueError("no output signals found; pass outputs=[...]")
    else:
        outs = list(outputs)
    nm = _id(name)
    guard = nm.upper() + "_H"
    hdr = [f"/* Generated by OpenPE codegen: control period {dt:g} s */", f"#ifndef {guard}", f"#define {guard}", "",
           "typedef struct {"] + [f"    {real} {_id(x)};  /* sensor */" for x in inputs] + [f"}} {nm}_in_t;", "",
           "typedef struct {"] + [f"    {real} {_id(x)};" for x in outs] + [f"}} {nm}_out_t;", "",
           "typedef struct {"] + (["    " + st for st in states] or ["    int unused;"]) + [f"}} {nm}_t;", "",
           f"#define {nm.upper()}_DT {_f(dt)}", f"void {nm}_init({nm}_t *s);",
           f"void {nm}_step({nm}_t *s, const {nm}_in_t *in, {nm}_out_t *out);", "", f"#endif /* {guard} */", ""]
    src = [f"/* Generated by OpenPE codegen. Call {nm}_step() every {dt:g} s. */", "#include <math.h>",
           "#include <string.h>", f'#include "{nm}.h"', "", f"void {nm}_init({nm}_t *s) {{ memset(s, 0, sizeof *s); }}", "",
           f"void {nm}_step({nm}_t *s, const {nm}_in_t *in, {nm}_out_t *out)", "{"] + body + \
          [f"    out->{_id(x)} = {sig[x]};" for x in outs] + ["}", ""]
    if return_io:
        return "\n".join(src), "\n".join(hdr), list(inputs), list(outs)
    return "\n".join(src), "\n".join(hdr)


def write(directory, circuit, dt, name="ctrl", real="float", outputs=None):
    """Write ``<name>.c`` and ``<name>.h`` into ``directory``; returns the two paths."""
    c_src, h_src = generate_c(circuit, dt, name, real, outputs)
    os.makedirs(directory, exist_ok=True)
    pc, ph = os.path.join(directory, f"{_id(name)}.c"), os.path.join(directory, f"{_id(name)}.h")
    with open(pc, "w") as f:
        f.write(c_src)
    with open(ph, "w") as f:
        f.write(h_src)
    return pc, ph
