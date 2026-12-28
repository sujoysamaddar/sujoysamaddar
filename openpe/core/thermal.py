"""Circuit temperature: SPICE-style temperature dependence of resistors, diodes, bipolar and MOS transistors.

    circuit.set_temperature(85.0)            # degC; parameters are those given at the nominal temperature (27 degC unless tnom= is passed)
    .temp 85                                  # netlist directive;  .param T=27 / .temp {T} / .step param T list 0 27 85 sweeps it

Models (all relative to ``tnom``, T in kelvin):

* resistor      ``R(T) = R (1 + tc1 dT + tc2 dT^2)``    (netlist: ``R1 a b 1k tc1=3.9e-3 tc2=0``)
* diode, BJT    thermal voltage ``kT/q`` and saturation current ``Is(T) = Is (T/Tn)^(xti/n) exp((T/Tn - 1) Eg / (n Vt))`` with ``xti = 3`` and ``Eg = 1.11 eV``; BJT ``bf, br`` scaled by ``(T/Tn)^xtb``
* MOSFET        mobility ``kp(T) = kp (T/Tn)^-1.5`` and a threshold that falls by ``tcvth`` (default 2 mV/K) in magnitude
* everything else keeps its value (capacitors, inductors, sources, controlled sources, behavioural blocks), including Zener breakdown and magnetic saturation

Calling it again re-derives every value from the nominal ones, so sweeping temperature in a loop never accumulates error.
"""
import math

from . import devices as dv
from . import elements as el

K_B_EV = 8.617333e-5
EG_EV = 1.11
XTI = 3.0


def _nominal(e):
    """Nominal-temperature parameters remembered the first time an element is touched."""
    if not hasattr(e, "_nom"):
        if isinstance(e, el.Resistor):
            e._nom = {"r": e.r}
        elif isinstance(e, dv.PNDiode):
            e._nom = {"is_": e.is_, "vt": e.vt}
        elif isinstance(e, dv.BJT):
            e._nom = {"is_": e.is_, "vt": e.vt, "bf": e.beta_f, "br": e.beta_r}
        elif isinstance(e, dv.MOSFET):
            e._nom = {"beta": e.beta, "vth": e.vth}
    return getattr(e, "_nom", None)


def _is_scale(is0, n, t, tn, vt_t):
    r = t / tn
    return is0 * r ** (XTI / n) * math.exp((r - 1.0) * EG_EV / (n * vt_t))


def apply_temperature(circuit, temp_c, tnom=27.0, tcvth=2e-3, xtb=0.0):
    t, tn = temp_c + 273.15, tnom + 273.15
    d_t = temp_c - tnom
    vt_t = dv.thermal_voltage(temp_c)
    for e in circuit.elements:
        if hasattr(e, "set_temperature"):                       # thermistors follow their own law
            e.set_temperature(temp_c)
            continue
        nom = _nominal(e)
        if nom is None:
            continue
        if isinstance(e, el.Resistor):
            f = 1.0 + getattr(e, "tc1", 0.0) * d_t + getattr(e, "tc2", 0.0) * d_t ** 2
            if f <= 0:
                raise ValueError(f"{e.name}: resistance would become non-positive at {temp_c:g} C")
            e.r = nom["r"] * f
        elif isinstance(e, dv.PNDiode):
            n = e.n
            e.is_ = _is_scale(nom["is_"], n, t, tn, vt_t)
            e.vt = n * vt_t
            e.vcrit = e.vt * math.log(e.vt / (math.sqrt(2) * e.is_))
            e.vcrit_z = e.vt * math.log(e.vt / (math.sqrt(2) * e.ibv))
        elif isinstance(e, dv.BJT):
            e.is_ = _is_scale(nom["is_"], 1.0, t, tn, vt_t)
            e.vt = vt_t
            e.vcrit = e.vt * math.log(e.vt / (math.sqrt(2) * e.is_))
            e.beta_f = nom["bf"] * (t / tn) ** xtb
            e.beta_r = nom["br"] * (t / tn) ** xtb
        elif isinstance(e, dv.MOSFET):
            e.beta = nom["beta"] * (t / tn) ** -1.5
            e.vth = nom["vth"] - tcvth * d_t * (1.0 if nom["vth"] >= 0 else -1.0)        # |Vth| falls as the device warms up
    circuit.temp_c = float(temp_c)
    return circuit
