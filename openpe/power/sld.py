"""One-line (single-line) diagram: automatic layout and drawing with matplotlib.

    plot_sld(ps, lf_result=None, short_circuit=None, save="sld.png")

Buses are horizontal bars; lines are plain connections and transformers are drawn as two interlocked
circles.  Sources, loads, motors, shunts and filters hang from their bus.  A load-flow result adds
bus voltages and branch power flows, a short-circuit object adds the 3-phase fault current per bus.
"""



def auto_layout(ps):
    """{bus: (x, y)}: a layered tree from the slack bus(es); explicit Bus.x / Bus.y win."""
    names = list(ps.buses)
    fixed = {n: (b.x, b.y) for n, b in ps.buses.items() if b.x is not None and b.y is not None}
    if len(fixed) == len(names):
        return fixed
    adj = {n: [] for n in names}
    for br in ps.branches.values():
        adj[br.frm].append(br.to)
        adj[br.to].append(br.frm)
    roots = [n for n in names if ps.buses[n].kind == "slack"] or names[:1]
    depth, children, seen, order = {}, {n: [] for n in names}, set(), []
    queue = []
    for r in roots:
        depth[r] = 0
        seen.add(r)
        queue.append(r)
    while queue:
        n = queue.pop(0)
        order.append(n)
        for m in adj[n]:
            if m not in seen:
                seen.add(m)
                depth[m] = depth[n] + 1
                children[n].append(m)
                queue.append(m)
    for n in names:                                    # disconnected leftovers
        if n not in seen:
            depth[n] = 0
            order.append(n)
    xpos, nxt = {}, [0.0]

    def place(n):
        kids = children[n]
        if not kids:
            xpos[n] = nxt[0]
            nxt[0] += 1.0
            return
        for k in kids:
            place(k)
        xpos[n] = sum(xpos[k] for k in kids) / len(kids)

    for r in roots:
        place(r)
        nxt[0] += 0.5
    for n in names:
        if n not in xpos:
            xpos[n] = nxt[0]
            nxt[0] += 1.0
    pos = {n: (xpos[n] * 6.6, -depth[n] * 3.4) for n in names}
    pos.update({n: v for n, v in fixed.items()})
    return pos


def plot_sld(ps, lf=None, sc=None, save=None, show=False, title=None, figsize=None):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Polygon, Rectangle
    if show:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=figsize or (10, 7))
    else:
        fig = Figure(figsize=figsize or (10, 7))
    ax = fig.subplots()
    pos = auto_layout(ps)
    attached = {n: [] for n in ps.buses}
    for kind, table in (("U", ps.utilities), ("G", ps.generators), ("M", ps.motors), ("L", ps.loads),
                        ("C", ps.shunts), ("F", ps.filters), ("H", ps.harmonic_sources)):
        for e in table.values():
            attached[e.bus].append((kind, e.name))
    nbr = {n: 0 for n in ps.buses}
    for br in ps.branches.values():
        nbr[br.frm] += 1
        nbr[br.to] += 1
    half = {n: max(0.8, 0.4 * (len(attached[n]) + nbr[n]) + 0.4) for n in ps.buses}

    def tap(n, other):
        """x on bus n's bar where the branch towards `other` connects."""
        x, h = pos[n][0], half[n]
        return min(max(pos[other][0], x - h + 0.2), x + h - 0.2)

    ink, wire, soft = "#1f2937", "#0f766e", "#6b7280"

    # branches
    for br in ps.branches.values():
        (y1, y2) = pos[br.frm][1], pos[br.to][1]
        x1, x2 = tap(br.frm, br.to), tap(br.to, br.frm)
        ax.plot([x1, x2], [y1, y2], color=wire if br.in_service else soft, lw=1.8, ls="-" if br.in_service else ":", zorder=1)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if br.kind == "transformer":
            dx = 0.16
            ax.add_patch(Circle((mx - dx, my), 0.26, fill=True, fc="white", ec=ink, lw=1.5, zorder=3))
            ax.add_patch(Circle((mx + dx, my), 0.26, fill=True, fc="white", ec=ink, lw=1.5, zorder=3))
        label = br.name
        if lf is not None:
            r = next((b for b in lf.branches if b.name == br.name), None)
            if r:
                label += f"\n{r.p_from:.2f} MW {r.q_from:.2f} Mvar\n{r.i_ka * 1000:.0f} A"
        ax.text(mx + 0.45, my, label, fontsize=7, color=ink, va="center", zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
    # buses and attached equipment
    for n, b in ps.buses.items():
        x, y = pos[n]
        h = half[n]
        ax.add_patch(Rectangle((x - h, y - 0.06), 2 * h, 0.12, fc=ink, ec=ink, zorder=5))
        lab = f"{n}\n{b.kv:g} kV"
        if lf is not None:
            br_ = lf.bus(n)
            lab += f"\n{br_.vm:.3f} pu  {br_.va:.1f}°"
        if sc is not None:
            lab += f"\nIsc {sc.fault(n, '3ph').i_ka:.2f} kA"
        ax.text(x + h + 0.15, y, lab, fontsize=7.5, ha="left", va="center", color=ink, zorder=6,
                bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
        taps = [tap(n, br.to if br.frm == n else br.frm) for br in ps.branches.values() if n in (br.frm, br.to)]
        slots = [x - h + 0.4 + 0.8 * i for i in range(int(2 * h / 0.8))]
        free = [sx for sx in slots if all(abs(sx - t) > 0.5 for t in taps)] or slots
        for j, (kind, name) in enumerate(attached[n]):
            ex = free[min(j, len(free) - 1)]
            up = kind in ("U",)
            y0 = y + 0.06 if up else y - 0.06
            y1 = y0 + (0.55 if up else -0.55)
            ax.plot([ex, ex], [y0, y1], color=wire, lw=1.4, zorder=2)
            cy = y1 + (0.2 if up else -0.2)
            if kind in ("G", "M", "U", "H", "F", "C"):
                sym = {"G": "G", "M": "M", "U": "U", "H": "~", "F": "F", "C": "C"}[kind]
                ax.add_patch(Circle((ex, cy), 0.2, fc="white", ec=ink, lw=1.4, zorder=3))
                ax.text(ex, cy, sym, ha="center", va="center", fontsize=8, weight="bold", zorder=4)
            else:                                           # load: arrow head
                ax.add_patch(Polygon([[ex - 0.17, y1], [ex + 0.17, y1], [ex, y1 - 0.3]], fc=ink, ec=ink, zorder=3))
                cy = y1 - 0.15
            ax.text(ex + 0.25, cy, name, fontsize=6.5, color=soft, va="center", zorder=4)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 3.0, max(xs) + 4.5)
    ax.set_ylim(min(ys) - 2.0, max(ys) + 2.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title or f"One-line diagram: {ps.name}", fontsize=11)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=130)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
        plt.close(fig)
    return fig
