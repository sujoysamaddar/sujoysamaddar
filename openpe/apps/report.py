"""Self-contained HTML design reports.

    from openpe import report
    r = report.Report("48 V to 12 V buck converter")
    r.text("Design notes ...")
    r.table([["Vout", "12.0 V"], ["Efficiency", "95 %"]], header=["Quantity", "Value"])
    r.figure(report.plot_signals(res, ["V(out)", "I(L1)"]), caption="Start-up")
    r.netlist(circuit)
    r.save("report.html")                 # one file, images embedded, opens in any browser (print to PDF from there)

``report.circuit_report(circuit, res, ...)`` assembles the usual report in one call: measurements table, plots,
optional loss report, EMI result and netlist.
"""
import base64
import html
import io
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_CSS = ("body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#1b2430}"
        "h1{border-bottom:3px solid #2563eb;padding-bottom:.2em}h2{margin-top:1.6em;color:#1e3a8a}"
        "table{border-collapse:collapse;margin:.6em 0}td,th{border:1px solid #cbd5e1;padding:.3em .7em;text-align:left}"
        "th{background:#eff6ff}pre{background:#f1f5f9;padding:.8em;overflow:auto;font-size:.85em}"
        "figure{margin:1em 0}figcaption{font-size:.85em;color:#475569}.meta{color:#64748b;font-size:.85em}")


def plot_signals(res, names, title=None, xlabel="time (ms)", scale=1e3, figsize=(8, 3.2)):
    """Matplotlib figure with the named signals of a Results object (one axes, shared time axis)."""
    fig, ax = plt.subplots(figsize=figsize)
    for n in names:
        ax.plot(res.t * scale, res[n], lw=1.0, label=n)
    ax.set(xlabel=xlabel, title=title or "")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


class Report:
    def __init__(self, title, author=None):
        self.title = title
        self.parts = []
        self.meta = f"Generated {time.strftime('%Y-%m-%d %H:%M')}" + (f" by {html.escape(author)}" if author else "") + " with OpenPE"

    def heading(self, text):
        self.parts.append(f"<h2>{html.escape(text)}</h2>")
        return self

    def text(self, text):
        self.parts.append("".join(f"<p>{html.escape(p)}</p>" for p in text.split("\n\n")))
        return self

    def table(self, rows, header=None):
        h = "<tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in header) + "</tr>" if header else ""
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        self.parts.append(f"<table>{h}{body}</table>")
        return self

    def figure(self, fig, caption=None):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130)
        plt.close(fig)
        b64 = base64.b64encode(buf.getvalue()).decode()
        cap = f"<figcaption>{html.escape(caption)}</figcaption>" if caption else ""
        self.parts.append(f'<figure><img alt="{html.escape(caption or "figure")}" src="data:image/png;base64,{b64}" '
                          f'style="max-width:100%">{cap}</figure>')
        return self

    def code(self, text):
        self.parts.append(f"<pre>{html.escape(text)}</pre>")
        return self

    def netlist(self, circuit):
        """Component list of the circuit (elements, then control blocks)."""
        lines = [repr(e) for e in circuit.elements] + [repr(b) for b in circuit.blocks]
        return self.heading("Circuit").code("\n".join(lines))

    def html(self):
        return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(self.title)}</title>"
                f"<style>{_CSS}</style></head><body><h1>{html.escape(self.title)}</h1><p class='meta'>{self.meta}</p>"
                + "".join(self.parts) + "</body></html>")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.html())
        return path


def circuit_report(circuit, res, title=None, signals=None, measures=None, loss=None, emi_result=None, window=None):
    """One-call report.  ``measures`` = {label: (signal, "mean"|"rms"|"min"|"max"|"ripple")}; ``loss`` a LossReport or
    DeviceLoss list; ``emi_result`` an :class:`openpe.emi.EMIReport`."""
    r = Report(title or getattr(circuit, "title", "Circuit report"))
    w = res.last(window) if window else res
    r.heading("Summary")
    rows = [["Elements", len(circuit.elements)], ["Control blocks", len(circuit.blocks)],
            ["Simulated time", f"{res.t[-1] * 1e3:.3g} ms"], ["Time step", f"{res.meta.get('dt', 0):.3g} s"]]
    for lab, (sig, kind) in (measures or {}).items():
        rows.append([lab, f"{getattr(w, kind)(sig):.5g}"])
    r.table(rows, header=["Item", "Value"])
    r.netlist(circuit)
    if signals:
        r.heading("Waveforms").figure(plot_signals(res, signals), caption=", ".join(signals))
    if loss is not None:
        r.heading("Losses").code(str(loss) if not isinstance(loss, (list, tuple)) else "\n".join(str(x) for x in loss))
    if emi_result is not None:
        r.heading("Conducted EMI").code(str(emi_result))
    return r
