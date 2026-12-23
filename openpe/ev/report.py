"""Plots for the charging-station simulation: a one-page dashboard and a vehicle charge curve."""
import numpy as np

from ..core.plotstyle import CURVES, modern


def _figure(show, figsize):
    if show:
        import matplotlib.pyplot as plt
        return plt.figure(figsize=figsize, layout="constrained")
    from matplotlib.figure import Figure
    return Figure(figsize=figsize, layout="constrained")


def _finish(fig, save, show, dpi=130):
    if save:
        fig.savefig(save, dpi=dpi)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
        plt.close(fig)
    return fig


@modern
def plot_dashboard(result, save=None, show=False, title=None, figsize=(12, 8)):
    """Station power by cluster against the import limit, vehicles and storage, voltage and transformer loading,
    and energy per hour against the tariff."""
    st = result.station
    h = result.t_min / 60.0
    fig = _figure(show, figsize)
    ax = fig.subplots(2, 2)
    # 1. power
    a = ax[0, 0]
    net = np.maximum(result.cluster_net, 0.0)
    a.stackplot(h, net.T, labels=[f"cluster {n}" for n in result.cluster_names], colors=CURVES[:net.shape[1]], alpha=0.75, linewidth=0)
    a.plot(h, result.p_import, color="#111827", lw=1.3, label="grid import (MV)")
    a.axhline(result.limit_kw, color="#dc2626", ls="--", lw=1.1, label=f"import limit {result.limit_kw:.0f} kW")
    if result.p_pv_avail.max() > 0:
        a.plot(h, result.p_pv_avail, color="#f59e0b", lw=1.2, label="solar available")
    a.set(title="Power", xlabel="hour of day", ylabel="kW", xlim=(h[0], h[-1] + result.dt_min / 60.0))
    a.set_ylim(0, max(a.get_ylim()[1], result.limit_kw * 1.05) * 1.32)
    a.legend(ncols=2, loc="upper left")
    # 2. vehicles and storage
    a = ax[0, 1]
    a.step(h, result.n_connected, where="post", color=CURVES[0], label="charging")
    a.step(h, result.n_queue, where="post", color=CURVES[1], label="waiting")
    a.set(title="Vehicles and storage", xlabel="hour of day", ylabel="vehicles", xlim=(h[0], h[-1] + result.dt_min / 60.0))
    b = a.twinx()
    b.grid(False)
    b.spines["right"].set_visible(True)
    for ci, name in enumerate(result.cluster_names):
        s = result.ess_soc[:, ci]
        if np.isfinite(s).any():
            b.plot(h, 100 * s, color=CURVES[2 + ci % 4], lw=1.4, ls="--", label=f"ESS {name} SOC")
    b.set_ylabel("ESS state of charge (%)")
    b.set_ylim(0, 100)
    a.set_ylim(0, max(a.get_ylim()[1], 1) * 1.35)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper left", ncols=2)
    # 3. voltage and transformer
    a = ax[1, 0]
    a.plot(h, 100 * result.tx_loading, color=CURVES[3], label="transformer loading")
    a.set(title="Distribution", xlabel="hour of day", ylabel="transformer loading (%)", xlim=(h[0], h[-1] + result.dt_min / 60.0))
    a.set_ylim(0, max(100 * float(result.tx_loading.max()), 1.0) * 1.35)
    if result.voltage is not None:
        b = a.twinx()
        b.grid(False)
        b.spines["right"].set_visible(True)
        b.plot(result.voltage["t_min"] / 60.0, result.voltage["vmin"], color=CURVES[4], lw=1.5, label="lowest bus voltage")
        b.axhline(0.95, color=CURVES[4], ls=":", lw=1)
        b.set_ylabel("lowest voltage (pu)")
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = b.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, loc="upper left")
    else:
        a.legend(loc="upper left")
    # 4. energy per hour and tariff
    a = ax[1, 1]
    nh = int(np.ceil(result.hours))
    per_step = result.p_out * result.dt_min / 60.0
    e_hour = np.array([per_step[(h >= k) & (h < k + 1)].sum() for k in range(nh)])
    a.bar(np.arange(nh) + 0.5, e_hour, width=0.85, color=CURVES[0], alpha=0.85, label="energy delivered")
    a.set(title="Energy and tariff", xlabel="hour of day", ylabel="kWh per hour", xlim=(0, nh))
    b = a.twinx()
    b.grid(False)
    b.spines["right"].set_visible(True)
    b.step(np.arange(nh + 1), [st.tariff.price(k) for k in range(nh)] + [st.tariff.price(nh - 1)], where="post",
           color=CURVES[1], lw=1.5, label="tariff")
    b.set_ylabel("price per kWh")
    a.set_ylim(0, a.get_ylim()[1] * 1.2)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper left")
    fig.suptitle(title or f"{st.name} - {result.meta.get('policy', st.policy)} policy", fontsize=13, fontweight="bold")
    return _finish(fig, save, show)


@modern
def plot_charge_curve(pack, target=0.95, save=None, show=False, dt_min=0.5, title=None):
    """Charge a copy of ``pack`` at its own limit up to ``target``: power, state of charge and temperature."""
    from .battery import BatteryPack
    sim = BatteryPack(pack.capacity_kwh, pack.cells, pack.soc, pack.c_rate, pack.discharge_c_rate, t_amb=pack.t_amb)
    sim.r = pack.r
    t, p, soc, temp = [0.0], [sim.max_charge_power()], [sim.soc], [sim.temp]
    while sim.soc < target - 1e-6 and t[-1] < 600:
        pw = sim.charge(sim.max_charge_power(), dt_min / 60.0)
        if pw <= 1e-6:
            break
        t.append(t[-1] + dt_min)
        p.append(pw)
        soc.append(sim.soc)
        temp.append(sim.temp)
    fig = _figure(show, (8, 4.5))
    a = fig.subplots()
    a.plot(t, p, color=CURVES[0], label="charging power")
    a.set(xlabel="minutes", ylabel="kW", title=title or f"{pack.capacity_kwh:g} kWh pack charge curve (CC-CV with taper)")
    b = a.twinx()
    b.grid(False)
    b.spines["right"].set_visible(True)
    b.plot(t, 100 * np.array(soc), color=CURVES[2], label="state of charge")
    b.set_ylabel("state of charge (%)")
    b.set_ylim(0, 100)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper right")
    return _finish(fig, save, show)
