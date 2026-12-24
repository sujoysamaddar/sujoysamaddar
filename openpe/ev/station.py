"""Distributed EV charging-station simulation.

A station is a grid connection and a transformer feeding several *clusters* (charging points spread over the
site) through feeder cables.  Each cluster has its own AC and DC chargers and may have local solar and a
stationary battery.  ``simulate`` steps through a day (default one minute at a time):

  * vehicles arrive, queue for a compatible charger, charge with their real battery limits (C-rate,
    constant-voltage taper, temperature) and leave when full or when their stay ends
  * a policy (fcfs / equal / urgency / tou) shares the power budget: the grid import limit, each feeder's
    rating, plus what solar and the stationary batteries can add
  * the stationary batteries shave the peak and (in tou mode) trade between cheap and dear hours
  * solar is used first; transformer, feeder and charger losses are included, and the energy balance closes

The result carries every time series and the sessions, with a text report and plots (``report.py``).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from ..power.economics import CableType
from .components import TRANSFORMERS, TransformerSpec, cable_by_area
from .policies import Demand, allocate
from .vehicles import generate_fleet

SQRT3 = math.sqrt(3.0)


# ------------------------------------------------------------------------------------ configuration
@dataclass
class GridSpec:
    kv_mv: float = 11.0
    mva_sc: float = 250.0
    xr: float = 8.0
    limit_kw: float | None = None          # contracted import limit (None: transformer rating decides)
    kv_lv: float = 0.4


@dataclass
class EssSpec:
    kwh: float
    kw: float
    soc0: float = 0.5
    soc_min: float = 0.10
    soc_max: float = 0.95
    eff: float = 0.95               # each way (power conversion and cell)


@dataclass
class PvSpec:
    kwp: float
    perf: float = 0.80              # performance ratio including inverter
    cloud: float = 0.15             # day-to-day variability (0 = clear sky)
    lat: float | None = None               # give a latitude to use the physical solar model of openpe.solar (sun position,
    lon: float = 0.0                # plane-of-array irradiance, cell temperature, inverter) instead of the simple bell
    tz: float = 0.0
    tilt: float | None = None              # default: the latitude
    azimuth: float = 180.0          # degrees from north (180 = south)
    day: int = 172                  # day of the year the simulation starts
    tracking: str = "fixed"         # or "single_axis"


@dataclass
class Tariff:
    peak: float = 0.32              # currency per kWh
    shoulder: float = 0.22
    off: float = 0.12
    peak_hours: tuple = (17, 21)
    off_hours: tuple = (0, 6)
    demand_per_kw_month: float = 10.0
    sell_per_kwh: float = 0.45      # what vehicle owners pay

    def level(self, hour):
        h = hour % 24
        if self.peak_hours[0] <= h < self.peak_hours[1]:
            return "peak"
        if self.off_hours[0] <= h < self.off_hours[1]:
            return "off"
        return "shoulder"

    def price(self, hour):
        return {"peak": self.peak, "shoulder": self.shoulder, "off": self.off}[self.level(hour)]


@dataclass
class Cluster:
    name: str
    chargers: list                  # ChargerType instances, one per outlet
    feeder_m: float = 100.0
    cable: CableType | None = None
    runs: int = 1
    ess: EssSpec | None = None
    pv: PvSpec | None = None

    def __post_init__(self):
        if self.cable is None:
            self.cable = cable_by_area(150)

    def feeder_limit_kw(self, v_ll=400.0, derating=0.9, pf=0.97, v_pu=0.95):
        """Real power the feeder can carry: ampacity (derated) at the voltage it sags to under load (constant-power
        loads draw more current when the voltage is low)."""
        return self.cable.ampacity * self.runs * derating * SQRT3 * v_ll * v_pu * pf / 1000.0


@dataclass
class Station:
    name: str = "EV charging station"
    grid: GridSpec = field(default_factory=GridSpec)
    transformer: TransformerSpec = field(default_factory=lambda: TRANSFORMERS[1000])
    transformers: int = 1
    clusters: list = field(default_factory=list)
    tariff: Tariff = field(default_factory=Tariff)
    policy: str = "urgency"
    ess_mode: str = "peak_shave"     # or "tou"
    loading_limit: float = 1.0       # permitted transformer loading (per unit of kVA)
    vehicles_per_day: int = 120
    dc_share: float = 0.5
    mix: dict | None = None
    arrive_hours: float | None = None      # vehicles arrive during the first arrive_hours (default: the whole run)
    fleet_shape: str = "commuter"   # arrival pattern preset: commuter | evening | uniform | retail
    park_hours: float = 4.0         # typical stay of a vehicle on an AC post
    fast_target_soc: float = 0.80   # state of charge a fast-charging vehicle wants when it leaves
    park_target_soc: float = 0.95   # ... and a parked one
    seed: int = 1

    def transformer_kva(self):
        return self.transformer.kva * self.transformers

    def import_limit_kw(self, pf=0.97):
        tx = self.transformer_kva() * self.loading_limit * pf
        return min(self.grid.limit_kw, tx) if self.grid.limit_kw else tx

    def all_chargers(self):
        return [(ci, c) for ci, cl in enumerate(self.clusters) for c in cl.chargers]


# ------------------------------------------------------------------------------------ solar
def pv_profile(n, dt_min, kwp, perf=0.8, cloud=0.15, seed=1):
    """Clear-sky bell between 06:00 and 18:00 times a slowly varying cloud factor (AR(1), seeded)."""
    rng = np.random.default_rng(seed + 977)
    h = (np.arange(n) * dt_min / 60.0) % 24
    clear = np.clip(np.sin(np.pi * (h - 6.0) / 12.0), 0.0, None) ** 1.2
    c = np.empty(n)
    x = 0.0
    a = math.exp(-dt_min / 25.0)
    for k in range(n):
        x = a * x + math.sqrt(1 - a * a) * rng.standard_normal()
        c[k] = x
    factor = np.clip(1.0 - cloud * (0.5 + 0.5 * np.tanh(c)) * 2.0, 0.1, 1.0) if cloud > 0 else np.ones(n)
    return kwp * perf * clear * factor


def pv_series(spec, n, dt_min, seed=1):
    """kW produced by a PvSpec: the simple bell profile, or with a latitude the physical model of ``openpe.solar``."""
    if spec.lat is None:
        return pv_profile(n, dt_min, spec.kwp, spec.perf, spec.cloud, seed)
    from ..energy.solar import PVSystem
    tilt = abs(spec.lat) if spec.tilt is None else spec.tilt
    sysm = PVSystem(kwp=spec.kwp, lat=spec.lat, lon=spec.lon, tz=spec.tz, tilt=tilt, azimuth=spec.azimuth, tracking=spec.tracking)
    return sysm.power_series(n, dt_min, spec.day, sky=min(1.0, max(0.1, 1.0 - spec.cloud)), seed=seed)


# ------------------------------------------------------------------------------------ results
@dataclass
class Session:
    vid: int
    vtype: str
    cluster: str
    charger: str
    fast: bool
    arrive_min: float
    start_min: float
    end_min: float
    soc_in: float
    soc_out: float
    soc_target: float
    energy_kwh: float               # into the battery
    satisfied: bool


@dataclass
class StationResult:
    station: Station
    t_min: np.ndarray
    dt_min: float
    cluster_names: list
    slot_names: list
    p_out: np.ndarray               # (steps,) total charger output (kW)
    p_chargers: np.ndarray          # charger input incl. standby (kW)
    p_pv_avail: np.ndarray
    p_pv_used: np.ndarray
    p_ess: np.ndarray               # ESS terminal power on the AC side, + charging (kW)
    p_import_lv: np.ndarray         # net import at the LV side of the transformer (kW)
    p_feeder_loss: np.ndarray
    p_tx_loss: np.ndarray
    p_import: np.ndarray            # import at the MV connection (kW) = LV import + transformer loss
    q_lv: np.ndarray                # reactive power at the LV bus (kvar)
    tx_loading: np.ndarray          # transformer loading (per unit of rated kVA)
    cluster_net: np.ndarray         # (steps, clusters) net AC power of each cluster (kW)
    cluster_q: np.ndarray           # (steps, clusters) reactive power of each cluster (kvar)
    slot_kw: np.ndarray             # (steps, slots) output power per outlet
    n_connected: np.ndarray
    n_queue: np.ndarray
    ess_soc: np.ndarray             # (steps, clusters), nan where there is no ESS
    price: np.ndarray
    sessions: list
    balked: list
    limit_kw: float
    energy_needed_unmet_kwh: float = 0.0
    voltage: object = None          # filled by distribution.voltage_profile
    meta: dict = field(default_factory=dict)

    # ---- derived
    @property
    def hours(self):
        return len(self.t_min) * self.dt_min / 60.0

    def energy(self, series_kw):
        return float(np.sum(series_kw) * self.dt_min / 60.0)

    def balance_residual_kw(self):
        """Per-step LV energy balance: import = chargers - solar used + ESS charging (should be ~0)."""
        return self.p_import_lv - (self.p_chargers - self.p_pv_used + self.p_ess + self.p_feeder_loss)

    def summary(self):
        dt_h = self.dt_min / 60.0
        sess = self.sessions
        delivered = sum(s.energy_kwh for s in sess)
        imp = self.energy(self.p_import)
        tariff = self.station.tariff
        cost = float(np.sum(self.p_import * self.price) * dt_h)
        demand_charge = float(self.p_import.max()) * tariff.demand_per_kw_month / 30.0 * (self.hours / 24.0)
        revenue = delivered * tariff.sell_per_kwh
        waits = [s.start_min - s.arrive_min for s in sess]
        pv_avail = self.energy(self.p_pv_avail)
        return {
            "vehicles served": len(sess),
            "vehicles lost (queue timeout)": len(self.balked),
            "energy delivered to batteries (kWh)": delivered,
            "energy imported at MV (kWh)": imp,
            "peak import (kW)": float(self.p_import.max()),
            "import limit (kW)": self.limit_kw,
            "load factor": imp / (self.p_import.max() * self.hours) if self.p_import.max() > 0 else 0.0,
            "peak charger output (kW)": float(self.p_out.max()),
            "average wait (min)": float(np.mean(waits)) if waits else 0.0,
            "max wait (min)": float(np.max(waits)) if waits else 0.0,
            "sessions meeting target (%)": 100.0 * sum(s.satisfied for s in sess) / len(sess) if sess else 100.0,
            "unmet energy at departure (kWh)": self.energy_needed_unmet_kwh,
            "solar available (kWh)": pv_avail,
            "solar used (kWh)": self.energy(self.p_pv_used),
            "solar self-consumption (%)": 100.0 * self.energy(self.p_pv_used) / pv_avail if pv_avail > 0 else 0.0,
            "ESS throughput (kWh)": float(np.sum(np.abs(self.p_ess)) * dt_h),
            "charger losses (kWh)": self.energy(self.p_chargers) - self.energy(self.p_out),
            "feeder losses (kWh)": self.energy(self.p_feeder_loss),
            "transformer losses (kWh)": self.energy(self.p_tx_loss),
            "max transformer loading (%)": 100.0 * float(self.tx_loading.max()),
            "energy cost": cost,
            "demand charge": demand_charge,
            "revenue": revenue,
            "margin": revenue - cost - demand_charge,
        }

    def to_text(self):
        s = self.summary()
        st = self.station
        rows = [f"EV charging station '{st.name}': {self.hours:g} h, policy {self.meta.get('policy', st.policy)}, ESS mode {st.ess_mode}, "
                f"{len(self.slot_names)} outlets in {len(self.cluster_names)} cluster(s)",
                f"  grid {st.grid.kv_mv:g} kV / {st.grid.mva_sc:g} MVA, transformer {st.transformers} x {st.transformer.kva:g} kVA, "
                f"import limit {self.limit_kw:.0f} kW"]
        for k, v in s.items():
            rows.append(f"  {k:<40}{v:>14,.1f}" if isinstance(v, float) else f"  {k:<40}{v:>14}")
        if self.voltage is not None:
            rows.append(f"  {'lowest bus voltage (pu)':<40}{float(np.nanmin(self.voltage['vmin'])):>14.4f}")
        return "\n".join(rows)


# ------------------------------------------------------------------------------------ simulation
class _Slot:
    __slots__ = ("idx", "name", "ctype", "cluster", "vehicle", "start_min", "energy", "out_kw")

    def __init__(self, idx, name, ctype, cluster):
        self.idx, self.name, self.ctype, self.cluster = idx, name, ctype, cluster
        self.vehicle = None
        self.start_min = 0.0
        self.energy = 0.0
        self.out_kw = 0.0


def _out_for_grid(ctype, grid_kw):
    """Charger output for a grid-side active power (inverse of out/eff(out))."""
    out = grid_kw * ctype.eff_peak
    for _ in range(3):
        out = grid_kw * ctype.efficiency(max(out, 0.05 * ctype.rated_kw))
    return min(out, ctype.rated_kw)


def simulate(station, fleet=None, hours=24.0, dt_min=1.0, policy=None, seed=None):
    """Run the station for ``hours``.  ``fleet`` is a list of ``Vehicle`` (default: generated from the station's
    vehicles_per_day / dc_share / mix and ``seed``).  Returns a :class:`StationResult`."""
    st = station
    policy = policy or st.policy
    seed = st.seed if seed is None else seed
    if not st.clusters or not any(c.chargers for c in st.clusters):
        raise ValueError("the station needs at least one cluster with a charger")
    if fleet is None:
        fleet = generate_fleet(st.vehicles_per_day, st.arrive_hours or hours, st.mix, st.dc_share, seed, st.fleet_shape, st.park_hours,
                               st.fast_target_soc, st.park_target_soc)
    fleet = sorted(fleet, key=lambda v: v.arrive_min)
    for v in fleet:                              # a fresh run starts from the arrival state
        v.reset()
    n = int(round(hours * 60.0 / dt_min))
    dt_h = dt_min / 60.0
    nc = len(st.clusters)
    slots = []
    for ci, cl in enumerate(st.clusters):
        for k, ct in enumerate(cl.chargers):
            slots.append(_Slot(len(slots), f"{cl.name}.{ct.name}{k + 1}", ct, ci))
    ns = len(slots)
    limit = st.import_limit_kw()
    tx_kva = st.transformer_kva()
    v_ll = st.grid.kv_lv * 1000.0
    standby_c = np.array([sum(s.ctype.standby_w for s in slots if s.cluster == ci) / 1000.0 for ci in range(nc)])
    feeder_cap = np.array([cl.feeder_limit_kw(v_ll) for cl in st.clusters])
    r_feeder = np.array([cl.cable.r_ohm_km * cl.feeder_m / 1000.0 / cl.runs for cl in st.clusters])      # ohm per phase
    pv = np.zeros((n, nc))
    for ci, cl in enumerate(st.clusters):
        if cl.pv:
            pv[:, ci] = pv_series(cl.pv, n, dt_min, seed + ci)
    ess_soc_now = [cl.ess.soc0 if cl.ess else np.nan for cl in st.clusters]
    a = lambda *shape: np.zeros(shape)
    p_out, p_ch, p_pva, p_pvu, p_ess = a(n), a(n), a(n), a(n), a(n)
    p_imp_lv, p_fl, p_txl, p_imp, q_lv, txl = a(n), a(n), a(n), a(n), a(n), a(n)
    c_net, c_q, slot_kw = a(n, nc), a(n, nc), a(n, ns)
    n_conn, n_queue = a(n), a(n)
    ess_hist = np.full((n, nc), np.nan)
    price = np.array([st.tariff.price(k * dt_min / 60.0) for k in range(n)])
    sessions, balked, queue = [], [], []
    ai = 0
    est_loss_factor = 0.97

    def release(slot, t):
        v = slot.vehicle
        sessions.append(Session(v.id, v.vtype.name, st.clusters[slot.cluster].name, slot.name, v.fast, v.arrive_min,
                                slot.start_min, t, v.soc_arrival, v.pack.soc, v.soc_target, slot.energy,
                                v.pack.soc >= v.soc_target - 0.005))
        slot.vehicle, slot.energy, slot.out_kw = None, 0.0, 0.0

    has_dc = any(s.ctype.kind == "dc" for s in slots)
    has_ac = any(s.ctype.kind == "ac" for s in slots)

    def compatible(v, slot):
        want_dc = v.fast if (has_dc and has_ac) else has_dc
        return (slot.ctype.kind == "dc") == want_dc

    for k in range(n):
        t = k * dt_min
        hour = t / 60.0
        # ---- departures / completions
        for s in slots:
            if s.vehicle is not None:
                v = s.vehicle
                if v.pack.soc >= v.soc_target - 1e-4 or t >= v.depart_min:
                    release(s, t)
        # ---- arrivals, timeouts, assignment
        while ai < len(fleet) and fleet[ai].arrive_min <= t + 1e-9:
            queue.append(fleet[ai])
            ai += 1
        keep = []
        for v in queue:
            if t - v.arrive_min > v.patience_min:
                balked.append(v)
                continue
            free = [s for s in slots if s.vehicle is None and compatible(v, s)]
            if free:
                load = [sum(1 for x in slots if x.cluster == s.cluster and x.vehicle is not None) for s in free]
                s = free[int(np.argmin(load))]               # least busy cluster, first outlet
                s.vehicle, s.start_min, s.energy = v, t, 0.0
            else:
                keep.append(v)
        queue = keep
        active = [s for s in slots if s.vehicle is not None]
        # ---- demands
        ess_dis_av, ess_chg_av = np.zeros(nc), np.zeros(nc)
        for ci, cl in enumerate(st.clusters):
            if cl.ess:
                e = cl.ess
                ess_dis_av[ci] = max(0.0, min(e.kw, (ess_soc_now[ci] - e.soc_min) * e.kwh * e.eff / dt_h))
                ess_chg_av[ci] = max(0.0, min(e.kw, (e.soc_max - ess_soc_now[ci]) * e.kwh / (e.eff * dt_h)))
        level = st.tariff.level(hour)
        tou_discharge = st.ess_mode == "tou" and level == "peak"
        demands = []
        u_out = {}
        for s in active:
            v, ct = s.vehicle, s.ctype
            pk = v.pack.max_charge_power()
            if ct.kind == "dc":
                out_max = min(ct.rated_kw, v.vtype.max_dc_kw, pk)
                need_out = v.energy_needed_kwh() * 1.02 / dt_h
            else:
                out_max = min(ct.rated_kw, v.vtype.max_ac_kw, pk / v.vtype.obc_eff)
                need_out = v.energy_needed_kwh() * 1.02 / dt_h / v.vtype.obc_eff
            u = max(0.0, min(out_max, need_out))
            u_out[s.idx] = u
            want_g = u / ct.efficiency(max(u, 0.05 * ct.rated_kw)) if u > 0 else 0.0
            pace = max(out_max, 1e-3) * (v.vtype.obc_eff if ct.kind == "ac" else 1.0)
            laxity = (v.depart_min - t) / 60.0 - v.energy_needed_kwh() / pace
            demands.append(Demand(s.idx, s.cluster, want_g, s.start_min, laxity, level))
        pv_t = pv[k]
        standby_total = float(standby_c.sum())
        pv_cap = pv_t.copy()
        # budget: grid limit (less losses) + solar + what the ESS can discharge
        target_import = limit if not tou_discharge else 0.5 * limit
        total_cap = max(0.0, target_import * est_loss_factor + float(pv_cap.sum()) + float(ess_dis_av.sum()) - standby_total)
        c_caps = feeder_cap + pv_cap + ess_dis_av - standby_c
        grants = allocate(demands, total_cap, list(np.maximum(c_caps, 0.0)), policy)
        # ---- charge the batteries
        q_by_cluster = np.zeros(nc)
        grid_active_c = np.zeros(nc)
        p_out_t = 0.0
        for s in active:
            v, ct = s.vehicle, s.ctype
            g = grants.get(s.idx, 0.0)
            out = min(_out_for_grid(ct, g) if g > 0 else 0.0, u_out[s.idx])
            batt_p = out * (v.vtype.obc_eff if ct.kind == "ac" else 1.0)
            real = v.pack.charge(batt_p, dt_h) if batt_p > 0 else 0.0
            if ct.kind == "ac":
                out_real = real / v.vtype.obc_eff
            else:
                out_real = real
            s.energy += real * dt_h
            s.out_kw = out_real
            slot_kw[k, s.idx] = out_real
            p_out_t += out_real
            ga = out_real / ct.efficiency(max(out_real, 0.05 * ct.rated_kw)) if out_real > 1e-9 else 0.0
            grid_active_c[s.cluster] += ga
            q_by_cluster[s.cluster] += ga * math.tan(math.acos(ct.pf))
        demand_c = grid_active_c + standby_c
        for ci, cl in enumerate(st.clusters):
            for sl in slots:
                if sl.cluster == ci and sl.vehicle is None:
                    q_by_cluster[ci] += sl.ctype.standby_w / 1000.0 * math.tan(math.acos(sl.ctype.pf))
        # ---- solar and storage dispatch (clusters share solar through the LV bus)
        net = demand_c - pv_t                           # per cluster: + needs import, - has surplus
        dis = np.zeros(nc)
        chg = np.zeros(nc)
        station_net = float(net.sum())
        shave_to = target_import * est_loss_factor
        for ci in range(nc):                            # 1. a feeder over its rating is relieved locally first
            if st.clusters[ci].ess:
                dis[ci] = min(ess_dis_av[ci], max(0.0, net[ci] - feeder_cap[ci]))
        need = max(0.0, station_net - dis.sum() - shave_to)     # 2. station-level peak shaving
        if need > 0:
            spare = np.maximum(ess_dis_av - dis, 0.0)
            if spare.sum() > 0:
                dis += spare * min(1.0, need / spare.sum())
        surplus = max(0.0, -(station_net - dis.sum()))          # 3. free solar surplus charges the storage first
        if surplus > 0 and ess_chg_av.sum() > 0:
            chg += ess_chg_av * min(1.0, surplus / ess_chg_av.sum())
        for ci in range(nc):                                     # ... then grid power when there is a reason
            if not st.clusters[ci].ess or dis[ci] > 0:
                continue
            reason = level == "off" if st.ess_mode == "tou" else (ess_soc_now[ci] < 0.3 or level == "off")
            room = ess_chg_av[ci] - chg[ci]
            if reason and room > 1e-9:
                head = shave_to - (station_net - dis.sum() + chg.sum())
                extra = min(room, max(0.0, head), max(0.0, feeder_cap[ci] - max(net[ci], 0.0)))
                chg[ci] += max(0.0, extra)
        net_after = net - dis + chg
        pv_used = pv_t.copy()
        total_after = float(net_after.sum())
        if total_after < -1e-9:                                  # net export is not allowed: curtail the solar
            sur = np.maximum(-net_after, 0.0)
            cut = -total_after
            share = sur / sur.sum() if sur.sum() > 0 else np.zeros(nc)
            pv_used -= cut * share
            net_after = net_after + cut * share
        for ci, cl in enumerate(st.clusters):
            if cl.ess:
                e = cl.ess
                ess_soc_now[ci] = min(e.soc_max, max(e.soc_min, ess_soc_now[ci] + (chg[ci] * e.eff - dis[ci] / e.eff) * dt_h / e.kwh))
        # ---- losses and transformer
        p_cl = net_after                                                # = demand - solar used - discharge + charge
        i_f = np.sqrt(p_cl ** 2 + q_by_cluster ** 2) * 1000.0 / (SQRT3 * v_ll)
        fl = 3.0 * i_f ** 2 * r_feeder / 1000.0
        p_lv = float(p_cl.sum() + fl.sum())
        q_t = float(q_by_cluster.sum())
        s_kva = math.hypot(p_lv, q_t)
        tx_l = st.transformer.losses_w(s_kva / st.transformers) * st.transformers / 1000.0
        # ---- record
        p_out[k], p_ch[k] = p_out_t, float(demand_c.sum())
        p_pva[k], p_pvu[k] = float(pv_t.sum()), float(pv_used.sum())
        p_ess[k] = float(chg.sum() - dis.sum())
        p_fl[k], p_imp_lv[k], p_txl[k], p_imp[k] = float(fl.sum()), p_lv, tx_l, p_lv + tx_l
        q_lv[k], txl[k] = q_t, s_kva / tx_kva
        c_net[k], c_q[k] = p_cl, q_by_cluster
        n_conn[k], n_queue[k] = len(active), len(queue)
        ess_hist[k] = ess_soc_now
    # vehicles still connected at the end
    for s in slots:
        if s.vehicle is not None:
            release(s, n * dt_min)
    caps = {v.id: v.pack.capacity_kwh for v in fleet}
    unmet = sum(max(0.0, s_.soc_target - s_.soc_out) * caps[s_.vid] for s_ in sessions)
    lost = sum(max(0.0, v.soc_target - v.soc_arrival) * v.pack.capacity_kwh for v in balked)
    return StationResult(st, np.arange(n) * dt_min, dt_min, [c.name for c in st.clusters], [s.name for s in slots],
                         p_out, p_ch, p_pva, p_pvu, p_ess, p_imp_lv, p_fl, p_txl, p_imp, q_lv, txl, c_net, c_q, slot_kw,
                         n_conn, n_queue, ess_hist, price, sessions, balked, limit, unmet,
                         meta={"policy": policy, "seed": seed, "vehicles": len(fleet), "lost_kwh": lost})

