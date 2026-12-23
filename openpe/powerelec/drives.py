"""Motor-drive builders: field-oriented control (FOC) and V/f, on a two-level inverter.

    from openpe import drives
    c = drives.pmsm_foc(vdc=400, rs=0.5, ls=8e-3, psi=0.2, pole_pairs=4, speed_ref=100.0, load=lambda t, w: 5.0)
    res = c.simulate(dt=0.5e-6, t_end=0.2)
    res["rpm(M1)"], res["Te(M1)"], res["Id"], res["Iq"]      # Te follows the generator convention: motoring torque is negative

    c = drives.induction_vf(vdc=600, params=induction_motor_params(7.5e3), freq_ref=50.0, v_boost=0.05)

Both return an ordinary :class:`Circuit`: edit the PI gains, add faults or measure losses as usual.  The
PMSM control is the textbook cascade used by PSIM's motor-control suite and PLECS drive demos: speed PI -> iq*,
id* = 0, two current PIs with cross-coupling feed-forward, inverse Park, SVPWM.  Speed, rotor angle and phase
currents are read from the machine's probes (an ideal encoder and ideal current sensors).
"""
import math

from ..controls import blocks as ctl
from ..core.circuit import Circuit
from .machines import InductionMotor, SynchronousGenerator


def _inverter(c, vdc, fsw, ron=10e-3):
    c.V("Vdc", "p", "0", vdc)
    for ph in "abc":
        c.S(f"Sh{ph}", "p", ph, f"gh{ph}", ron=ron, body_diode=True)
        c.S(f"Sl{ph}", ph, "0", f"gl{ph}", ron=ron, body_diode=True)
        c.add(ctl.PWM(f"gh{ph}", f"d{ph}", fsw, out_comp=f"gl{ph}"))


def pmsm_foc(vdc=400.0, rs=0.5, ls=8e-3, psi=0.2, pole_pairs=4, j=0.01, bf=1e-3, fsw=10e3, speed_ref=100.0,
             ramp_time=0.05, load=0.0, i_max=30.0, bw_current=1500.0, bw_speed=60.0, decouple=True, name="M1"):
    """Surface-mount PMSM on an inverter with cascaded speed / current FOC.

    speed_ref   mechanical speed command (rad/s), ramped over ``ramp_time`` s
    load        load torque in N m opposing the rotation (number or f(t, w)); sign convention of the machine:
                the shaft torque input is ``-load``
    bw_current, bw_speed   current- and speed-loop bandwidths (rad/s) used to tune the PIs
    """
    c = Circuit("PMSM field-oriented control")
    _inverter(c, vdc, fsw)
    we_base = 2 * math.pi * 50.0
    c.add(SynchronousGenerator(name, "a", "b", "c", "n", rated_vll=400.0, freq=50.0, pole_pairs=pole_pairs,
                               xs=we_base * ls, ra=rs, j=j, bf=bf, psi=psi,
                               t_mech=(lambda t, w, L=load: -(L(t, w) if callable(L) else L)),
                               w0=0.0))
    c.R("Rn", "n", "0", 1e7)
    kp_i, ki_i = ls * bw_current, rs * bw_current
    kt = 1.5 * pole_pairs * psi
    kp_w, ki_w = j * bw_speed / kt, j * bw_speed ** 2 / 5.0 / kt
    off = -math.pi / 2
    c.add(
        ctl.ProbeSensor("ia", f"Ia({name})"), ctl.ProbeSensor("ib", f"Ib({name})"), ctl.ProbeSensor("ic", f"Ic({name})"),
        ctl.ProbeSensor("theta", f"theta({name})"), ctl.ProbeSensor("wm", f"speed({name})"),
        ctl.ABCtoDQ("Id", "Iq", "ia", "ib", "ic", "theta", offset=off),
        ctl.Ramp("wref", slope=speed_ref / ramp_time, final=speed_ref),
        ctl.Sum("werr", ["wref", "wm"], "+-"),
        ctl.PI("iq_ref", "werr", kp=kp_w, ki=ki_w, lo=-i_max, hi=i_max),
        ctl.Constant("id_ref", 0.0),
        ctl.Sum("ider", ["id_ref", "Id"], "+-"),
        ctl.Sum("iqer", ["iq_ref", "Iq"], "+-"),
        ctl.PI("vd_pi", "ider", kp=kp_i, ki=ki_i, lo=-vdc / math.sqrt(3), hi=vdc / math.sqrt(3)),
        ctl.PI("vq_pi", "iqer", kp=kp_i, ki=ki_i, lo=-vdc / math.sqrt(3), hi=vdc / math.sqrt(3)),
    )
    if decouple:
        c.add(
            ctl.Gain("we", "wm", pole_pairs),
            ctl.Product("we_iq", ["we", "Iq"]),
            ctl.Product("we_id", ["we", "Id"]),
            ctl.Gain("ffd", "we_iq", -ls),
            ctl.Gain("we_psi", "we", psi),
            ctl.Gain("ffq0", "we_id", ls),
            ctl.Sum("ffq", ["ffq0", "we_psi"], "++"),
            ctl.Sum("vd", ["vd_pi", "ffd"], "++"),
            ctl.Sum("vq", ["vq_pi", "ffq"], "++"),
        )
    else:
        c.add(ctl.Gain("vd", "vd_pi", 1.0), ctl.Gain("vq", "vq_pi", 1.0))
    c.add(ctl.DQtoABC("va", "vb", "vc", "vd", "vq", "theta", offset=off),
          ctl.SVPWM("da", "db", "dc", "va", "vb", "vc", vdc=vdc))
    return c


def induction_vf(vdc=600.0, params=None, freq_ref=50.0, v_boost=0.05, ramp_time=1.0, fsw=10e3, load=0.0, name="M1",
                 vll_rated=400.0):
    """Open-loop volts-per-hertz induction-motor drive (SVPWM inverter, linear V/f with low-speed boost).

    freq_ref   final electrical frequency (Hz), ramped over ``ramp_time`` s;  v_boost the V/f voltage at 0 Hz (fraction of rated)
    """
    c = Circuit("Induction motor V/f drive")
    _inverter(c, vdc, fsw)
    prm = dict(params or {})
    prm.setdefault("freq", 50.0)
    c.add(InductionMotor(name, "a", "b", "c", "n", t_load=load, **prm))
    c.R("Rn", "n", "0", 1e7)
    vph_rated = vll_rated * math.sqrt(2.0 / 3.0)
    f0 = prm["freq"]
    c.add(ctl.Ramp("fr", slope=freq_ref / ramp_time, final=freq_ref),
          ctl.Gain("fnorm", "fr", 1.0 / f0), ctl.Gain("vk", "fnorm", (1 - v_boost) * vph_rated),
          ctl.Constant("vb0", v_boost * vph_rated), ctl.Sum("vamp0", ["vk", "vb0"], "++"),
          ctl.Limiter("vamp", "vamp0", 0.0, vph_rated * 1.1),
          ctl.Integrator("ang", "fr_w"), ctl.Gain("fr_w", "fr", 2 * math.pi),
          ctl.Constant("zero", 0.0),
          ctl.DQtoABC("va", "vb", "vc", "vamp", "zero", "ang"),
          ctl.SVPWM("da", "db", "dc", "va", "vb", "vc", vdc=vdc))
    return c
