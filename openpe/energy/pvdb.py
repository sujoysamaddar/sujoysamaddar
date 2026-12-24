"""Module and inverter library, and readers for PVsyst ``.PAN`` / ``.OND`` files.

    m = module("Generic 400 W mono half-cut 108c")      # a ModuleData from the built-in library
    inv = inverter("Generic 50 kW string")
    m = read_pan("Vendor_Module.PAN")                   # PVsyst module file (the common fields)
    m.pv_module()                                       # -> openpe.pv.PVModule, the single-diode model fitted to the datasheet values

The built-in entries are **generic** devices with typical values for each technology and size, not a manufacturer's catalogue: use them for
a first design and replace them with the datasheet of the product you will buy (or a ``.PAN`` / ``.OND`` file).
Temperature coefficients: ``gamma`` is the power coefficient in 1/K (negative), ``kv`` the open-circuit voltage coefficient in 1/K of Voc
(negative) and ``ki`` the short-circuit current coefficient in 1/K of Isc (positive).
"""
import re
from dataclasses import dataclass, field

from .pv import PVModule


@dataclass
class ModuleData:
    name: str
    voc: float
    isc: float
    vmp: float
    imp: float
    cells: int                       # cells in series in one current path (a half-cut 144-cell module has 72 in series, two such halves in parallel)
    gamma: float = -0.0035
    kv: float = -0.0028
    ki: float = 0.0005
    noct: float = 44.0
    area: float | None = None               # m2
    length: float | None = None             # m (long side)
    width: float | None = None              # m
    bifaciality: float = 0.0         # rear / front efficiency ratio (0 = monofacial)
    substrings: int = 3
    vmax_system: float = 1500.0      # maximum system voltage (V)
    fuse_max: float = 25.0           # maximum series fuse (A)
    tolerance: float = 0.0           # positive power tolerance, fraction
    lid: float = 0.01                # light-induced degradation in the first year, fraction
    degradation: float = 0.005       # yearly power loss after that, fraction

    @property
    def pmax(self):
        return self.vmp * self.imp

    @property
    def efficiency(self):
        return self.pmax / (1000.0 * self.area) if self.area else None

    def pv_module(self):
        """The single-diode model (openpe.pv.PVModule) fitted to this module's datasheet values."""
        return PVModule.from_datasheet(self.voc, self.isc, self.vmp, self.imp, cells=self.cells, ki=self.ki, kv=self.kv,
                                       substrings=self.substrings)


@dataclass
class InverterData:
    name: str
    pac_kw: float                    # AC rating
    vmin_mppt: float                 # MPPT window (V)
    vmax_mppt: float
    vmax_dc: float                   # absolute maximum DC voltage
    imax_dc: float                   # maximum DC current per MPPT input (A)
    n_mppt: int = 2
    inputs_per_mppt: int = 2         # string inputs on each tracker
    eff_max: float = 0.985
    eff_euro: float = 0.978
    vstart: float | None = None             # start-up voltage
    pnight_w: float = 3.0
    phases: int = 3
    vac: float = 400.0
    losses: tuple | None = field(default=None)   # (no-load, linear, quadratic) as fractions of the rating; derived from the efficiencies

    def __post_init__(self):
        if self.losses is None:
            self.losses = fit_loss_curve(self.eff_euro, self.eff_max)

    @property
    def pdc_max_kw(self):
        return self.pac_kw / self.eff_max * 1.5

    def efficiency_at(self, load):
        """Efficiency at a fraction of the AC rating."""
        load = max(float(load), 1e-6)
        p0, c1, c2 = self.losses
        pin = load + p0 + c1 * load + c2 * load * load     # DC input as a fraction of the rating (loss curve evaluated at the output)
        return load / pin

    def ac_power(self, pdc_kw):
        """AC output (kW, array or scalar) for a DC input, with the quadratic loss curve and clipping at the AC rating."""
        import numpy as np
        pn = self.pac_kw
        p0, c1, c2 = self.losses
        p = np.asarray(pdc_kw, float)
        ac = p - (p0 * pn + c1 * p + c2 * p * p / pn)
        ac = np.where(p > p0 * pn, ac, 0.0)
        return np.clip(ac, 0.0, pn)


_FIT_CACHE: dict = {}


def fit_loss_curve(eff_euro, eff_max):
    """Loss coefficients (p0, c1, c2) of  P_loss = p0 + c1 P + c2 P^2  (per unit of the rating, P the DC input) that reproduce the
    European weighted efficiency and the maximum efficiency (the peak sits near 40 % load)."""
    import numpy as np
    key = (round(eff_euro, 5), round(eff_max, 5))
    if key in _FIT_CACHE:
        return _FIT_CACHE[key]
    weights = {0.05: 0.03, 0.10: 0.06, 0.20: 0.13, 0.30: 0.10, 0.50: 0.48, 1.0: 0.20}      # the European weighting
    p0, c1, c2 = np.meshgrid(np.linspace(0.0005, 0.012, 24), np.linspace(0.0, 0.02, 21), np.linspace(0.0, 0.03, 31), indexing="ij")

    def eta(x):                                           # x = output fraction; the loss is a function of the DC input
        pin = np.full_like(p0, x)
        for _ in range(5):
            pin = x + p0 + c1 * pin + c2 * pin * pin
        return x / pin
    emax = np.max([eta(x) for x in np.linspace(0.2, 1.0, 17)], axis=0)
    ee = sum(w * eta(x) for x, w in weights.items())
    err = (ee - eff_euro) ** 2 + (emax - eff_max) ** 2
    k = np.unravel_index(np.argmin(err), err.shape)
    _FIT_CACHE[key] = (float(p0[k]), float(c1[k]), float(c2[k]))
    return _FIT_CACHE[key]


# ------------------------------------------------------------------------------------ built-in library (generic devices)
_MODULES = [
    # half-cut modules: cells counts the series cells of one half (the two halves are in parallel); name, voc, isc, vmp, imp, cells, gamma, kv, ki, noct, length, width, bifaciality, substrings, vmax, fuse
    ("Generic 250 W poly 60c", 37.8, 8.9, 30.5, 8.2, 60, -0.0043, -0.0032, 0.0005, 46, 1.64, 0.99, 0.0, 3, 1000, 15),
    ("Generic 330 W mono 72c", 46.0, 9.3, 37.6, 8.78, 72, -0.0040, -0.0030, 0.0005, 45, 1.96, 0.99, 0.0, 3, 1000, 20),
    ("Generic 400 W mono half-cut 108c", 37.6, 13.45, 31.6, 12.66, 54, -0.0035, -0.0027, 0.0005, 44, 1.72, 1.13, 0.0, 3, 1500, 25),
    ("Generic 450 W mono half-cut 144c", 49.5, 11.5, 41.5, 10.85, 72, -0.0035, -0.0027, 0.0005, 44, 2.09, 1.04, 0.0, 3, 1500, 25),
    ("Generic 550 W mono half-cut 144c", 49.6, 14.0, 41.8, 13.2, 72, -0.0034, -0.0027, 0.0005, 44, 2.28, 1.13, 0.0, 3, 1500, 30),
    ("Generic 550 W bifacial 144c", 49.8, 13.9, 41.9, 13.15, 72, -0.0034, -0.0027, 0.0005, 43, 2.28, 1.13, 0.70, 3, 1500, 30),
    ("Generic 580 W TOPCon bifacial 144c", 52.4, 14.0, 43.8, 13.25, 72, -0.0030, -0.0025, 0.0004, 43, 2.28, 1.13, 0.80, 3, 1500, 30),
    ("Generic 189 W thin-film CdTe", 90.0, 2.95, 70.0, 2.7, 150, -0.0028, -0.0025, 0.0004, 45, 1.2, 0.6, 0.0, 1, 1000, 6),
]
_INVERTERS = [
    # name, pac_kw, vmin, vmax_mppt, vmax_dc, imax_dc, n_mppt, inputs_per_mppt, eff_max, eff_euro, vac, phases
    ("Generic 5 kW residential", 5.0, 120, 480, 600, 12.5, 2, 1, 0.975, 0.962, 230, 1),
    ("Generic 10 kW string", 10.0, 200, 800, 1000, 22.0, 2, 2, 0.980, 0.972, 400, 3),
    ("Generic 25 kW string", 25.0, 200, 800, 1000, 30.0, 3, 2, 0.985, 0.978, 400, 3),
    ("Generic 50 kW string", 50.0, 500, 1500, 1500, 26.0, 6, 2, 0.988, 0.984, 800, 3),
    ("Generic 100 kW string", 100.0, 500, 1500, 1500, 26.0, 10, 2, 0.989, 0.985, 800, 3),
    ("Generic 1 MW central", 1000.0, 850, 1300, 1500, 1200.0, 1, 24, 0.985, 0.980, 600, 3),
    ("Generic 3.15 MW central", 3150.0, 900, 1300, 1500, 3500.0, 1, 32, 0.988, 0.984, 690, 3),
]

MODULES = {}
for _n, voc, isc, vmp, imp, cells, g, kv, ki, noct, ln, wd, bif, sub, vmax, fuse in _MODULES:
    MODULES[_n] = ModuleData(_n, voc, isc, vmp, imp, cells, g, kv, ki, noct, round(ln * wd, 3), ln, wd, bif, sub, vmax, fuse,
                             tolerance=0.0, lid=0.01 if bif == 0 else 0.008, degradation=0.0055 if "thin" not in _n else 0.007)
INVERTERS = {}
for _n, pac, vmin, vmaxm, vmaxdc, imax, nm, ipm, em, ee, vac, ph in _INVERTERS:
    INVERTERS[_n] = InverterData(_n, pac, vmin, vmaxm, vmaxdc, imax, nm, ipm, em, ee, vstart=vmin * 1.05, vac=vac, phases=ph)


def module(name):
    """A module from the library (a unique part of the name is enough, e.g. ``"550 W bifacial"``)."""
    return _find(MODULES, name, "module")


def inverter(name):
    return _find(INVERTERS, name, "inverter")


def _find(table, name, what):
    if name in table:
        return table[name]
    hits = [k for k in table if name.lower() in k.lower()]
    if len(hits) == 1:
        return table[hits[0]]
    raise KeyError(f"unknown {what} {name!r}" + (f"; matches: {', '.join(hits)}" if hits else f"; library: {', '.join(table)}"))


# ------------------------------------------------------------------------------------ PVsyst files
def _keyvals(path):
    out = {}
    with open(path, encoding="latin-1") as fh:
        for ln in fh:
            m = re.match(r"\s*([A-Za-z_][\w]*)\s*=\s*([^\r\n]*)", ln)
            if m:
                out.setdefault(m.group(1), m.group(2).strip())
    return out


def _f(d, *keys, default=None):
    for k in keys:
        if k in d:
            try:
                return float(d[k].split(",")[0])
            except ValueError:
                continue
    return default


def read_pan(path):
    """Read the common fields of a PVsyst module file (``NCelS``, ``Voc``, ``Isc``, ``Vmp``, ``Imp``, ``muISC`` in mA/K, ``muVocSpec`` in
    mV/K, ``muPmpReq`` or ``Gamma`` in %/K, ``Width``/``Height`` in mm, ``BifacialityFactor``, ``PNom``)."""
    d = _keyvals(path)
    need = [_f(d, k) for k in ("Voc", "Isc", "Vmp", "Imp")] + [_f(d, "NCelS", "NCelS_")]
    if any(v is None for v in need):
        raise ValueError(f"{path}: not a PAN file with Voc, Isc, Vmp, Imp and NCelS")
    voc, isc, vmp, imp, cells = need
    gamma = _f(d, "muPmpReq", "Gamma")
    mu_isc = _f(d, "muISC")                                              # mA/K
    mu_voc = _f(d, "muVocSpec")                                          # mV/K per module
    w, h = _f(d, "Width"), _f(d, "Height")
    return ModuleData(d.get("Model") or path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0],
                      voc, isc, vmp, imp, int(cells),
                      gamma=(gamma / 100.0 if gamma is not None else -0.0037),
                      kv=(mu_voc / 1000.0 / voc if mu_voc is not None else -0.0028),
                      ki=(mu_isc / 1000.0 / isc if mu_isc is not None else 0.0005),
                      area=(w * h / 1e6 if w and h else None), length=(max(w, h) / 1000.0 if w and h else None),
                      width=(min(w, h) / 1000.0 if w and h else None), bifaciality=_f(d, "BifacialityFactor", default=0.0),
                      vmax_system=_f(d, "VMaxIEC", "VMaxUL", default=1500.0), fuse_max=_f(d, "IMaxSerieFuse", default=25.0))


def read_ond(path):
    """Read the common fields of a PVsyst inverter file (``Pnom`` or ``PNomConv`` in kW, ``VMppMin``, ``VMPPMax``, ``VAbsMax``,
    ``IMaxDC``, ``NbMPPT``, ``EfficEuro``, ``EfficMax`` in %)."""
    d = _keyvals(path)
    pnom = _f(d, "PNomConv", "Pnom", "PNomDC")
    vmin, vmax = _f(d, "VMppMin", "VmppMin"), _f(d, "VMPPMax", "VmppMax", "VMppMax")
    if pnom is None or vmin is None or vmax is None:
        raise ValueError(f"{path}: not an OND file with Pnom, VMppMin and VMPPMax")
    if pnom > 5000:                                                      # some files give watts
        pnom /= 1000.0
    ee, em = _f(d, "EfficEuro", default=97.0), _f(d, "EfficMax", default=98.0)
    nm = int(_f(d, "NbMPPT", default=1))
    return InverterData(d.get("Model") or path.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0], pnom, vmin, vmax,
                        _f(d, "VAbsMax", default=1000.0), _f(d, "IMaxDC", default=pnom * 1000 / vmin) / max(nm, 1), nm,
                        2, em / 100.0, ee / 100.0, vstart=_f(d, "VMppMin"))
