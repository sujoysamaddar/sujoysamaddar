"""Smart-charging policies: how a limited power budget is shared between the connected vehicles.

Every policy receives the connected vehicles as ``Demand`` records (grid-side kW wanted now, cluster, urgency
information) and returns the grid-side kW granted to each, honouring a station-wide cap and a cap per cluster
(the feeder rating plus the local solar and storage).

    fcfs      first come, first served: earlier arrivals are served fully before later ones
    equal     water-filling: everybody gets the same share, capped at what they can take
    urgency   least laxity first: the vehicle with the least spare time (departure minus the time it needs) first
    tou       urgency, but vehicles with plenty of spare time wait out the peak-price hours
"""
from dataclasses import dataclass

POLICIES = ("fcfs", "equal", "urgency", "tou")


@dataclass
class Demand:
    slot: int
    cluster: int
    want_kw: float             # grid-side power the vehicle could take now
    connect_min: float         # when it plugged in
    laxity_h: float            # hours of spare time: (time to departure) - (time needed at its own pace)
    price_level: str = "shoulder"   # "peak" | "shoulder" | "off"


def allocate(demands, total_cap_kw, cluster_caps_kw, policy="urgency", defer_margin_h=0.75):
    """Return {slot: granted grid kW}.  ``cluster_caps_kw`` is a list indexed by cluster."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {', '.join(POLICIES)}")
    grant = {d.slot: 0.0 for d in demands}
    remaining_c = list(cluster_caps_kw)
    remaining = max(0.0, total_cap_kw)
    todo = [d for d in demands if d.want_kw > 1e-9]
    if policy == "tou":
        # deferrable vehicles wait through the peak, unless their spare time is nearly gone
        todo = [d for d in todo if not (d.price_level == "peak" and d.laxity_h > defer_margin_h)]
    if policy == "equal":
        active = list(todo)
        while active and remaining > 1e-9:
            share = remaining / len(active)
            progressed = False
            nxt = []
            for d in active:
                room = min(d.want_kw - grant[d.slot], remaining_c[d.cluster])
                g = min(room, share)
                if g > 1e-9:
                    grant[d.slot] += g
                    remaining_c[d.cluster] -= g
                    remaining -= g
                    progressed = True
                if d.want_kw - grant[d.slot] > 1e-9 and remaining_c[d.cluster] > 1e-9:
                    nxt.append(d)
            if not progressed:
                break
            active = nxt
        return grant
    order = sorted(todo, key=(lambda d: d.connect_min) if policy == "fcfs" else (lambda d: (d.laxity_h, d.connect_min)))
    for d in order:
        g = min(d.want_kw, remaining_c[d.cluster], remaining)
        if g > 1e-9:
            grant[d.slot] = g
            remaining_c[d.cluster] -= g
            remaining -= g
    return grant
