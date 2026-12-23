"""Local web server for the OpenPE schematic editor.

    python -m openpe editor            # opens http://127.0.0.1:8765 in a browser

GET  /              -> the drag-and-drop schematic editor (single HTML file)
GET  /api/ping      -> {"ok": true, "version": ...}
POST /api/converter -> body {"topology", "vin", "vout", "iout", "fsw", "control"}: converter design for the editor wizard
POST /api/simulate  -> body {"netlist": "..."}; runs every analysis in the
                       netlist (.tran/.op/.dc/.ac) and returns JSON results

The server binds to 127.0.0.1 by default and only parses netlist text (no
code execution), so it is safe to run on a workstation.
"""
import json
import math
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

EDITOR_HTML = os.path.join(os.path.dirname(__file__), "editor", "index.html")
MAX_STEPS = 5_000_000
MAX_BODY = 2_000_000


def _decimate(t, series, max_points):
    """Peak-preserving decimation for display (like an oscilloscope's
    peak-detect mode): each bucket keeps its minimum and maximum, in time
    order, so switching ripple and spikes are not lost or aliased."""
    t = np.asarray(t)
    n = len(t)
    if n <= max_points:
        return t, {k: np.asarray(v) for k, v in series.items()}
    nb = max(1, max_points // 2)
    edges = np.linspace(0, n, nb + 1).astype(int)
    t_out = np.empty(2 * nb)
    t_out[0::2] = t[edges[:-1]]
    t_out[1::2] = t[np.maximum(edges[1:] - 1, edges[:-1])]
    out = {}
    for k, v in series.items():
        v = np.asarray(v, float)
        lo, hi = np.empty(nb), np.empty(nb)
        for j in range(nb):
            seg = v[edges[j]:edges[j + 1]]
            if seg.size == 0:
                lo[j] = hi[j] = v[min(edges[j], n - 1)]
                continue
            i_min, i_max = int(np.argmin(seg)), int(np.argmax(seg))
            a, b = (seg[i_min], seg[i_max]) if i_min <= i_max else (seg[i_max], seg[i_min])
            lo[j], hi[j] = a, b
        y = np.empty(2 * nb)
        y[0::2], y[1::2] = lo, hi
        out[k] = y
    return t_out, out


def _clean(a):
    """numpy array -> JSON-safe list (NaN/inf -> None)."""
    out = []
    for v in np.asarray(a, float).tolist():
        out.append(v if np.isfinite(v) else None)
    return out


def _flow_tran(res, window, max_points=300):
    """Per-element current and voltage across (decimated series plus mean / rms over the settled window):
    the editor draws current arrows and voltage polarity from it.  Current is positive from the element's
    first node to its second."""
    nodes = res.meta.get("element_nodes", {})
    n = len(res.t)
    idx = np.unique(np.linspace(0, n - 1, min(max_points, n)).astype(int))
    elems = {}
    for name, nn in nodes.items():
        key = f"I({name})"
        if key not in res.data or len(nn) < 2:
            continue
        try:
            v_all, w_v = res.voltage_across(name), window.voltage_across(name)
        except Exception:
            continue
        i_all, w_i = res.data[key], window.data[key]
        elems[name] = {"nodes": [str(nn[0]), str(nn[1])], "i": _clean(i_all[idx]), "v": _clean(v_all[idx]),
                       "i_mean": float(np.mean(w_i)), "i_rms": float(np.sqrt(np.mean(w_i ** 2))),
                       "v_mean": float(np.mean(w_v)), "v_rms": float(np.sqrt(np.mean(w_v ** 2)))}
    return {"t": _clean(res.t[idx]), "elements": elems}


def _flow_op(nl, op):
    """Same shape for a DC operating point: one time sample."""
    elems = {}
    for e in getattr(nl.circuit, "elements", []):
        key = f"I({e.name})"
        nn = getattr(e, "nodes", ())
        if key not in op.probes or len(nn) < 2:
            continue
        va, vb = (0.0 if str(x) in ("0", "gnd", "GND") else op.voltages.get(str(x)) for x in nn[:2])
        if va is None or vb is None:
            continue
        i, v = float(op.probes[key]), float(va - vb)
        elems[e.name] = {"nodes": [str(nn[0]), str(nn[1])], "i": [i], "v": [v],
                         "i_mean": i, "i_rms": abs(i), "v_mean": v, "v_rms": abs(v)}
    return {"t": [0.0], "elements": elems}


def simulate_netlist(text, max_points=4000):
    """Run all analyses of a netlist and return a JSON-serialisable dict."""
    from .. import __version__
    from ..formats.netlist import parse

    nl = parse(text)
    plot_names = [n for g in nl.plots for n in g]
    warnings = list(nl.warnings)
    out = {"ok": True, "version": __version__, "title": nl.circuit.title, "plots": plot_names,
           "warnings": warnings, "changes": [c.to_dict() for c in nl.circuit.changes]}

    def plotted(res, default):
        missing = [n for n in plot_names if n not in res]
        if missing:
            avail = [k for k in res.names][:30]
            warnings.append(f".plot: {', '.join(missing)} not found. Available: {', '.join(avail)}")
        return [n for n in plot_names if n in res] or default

    for a in nl.analyses:
        if a[0] == "op":
            op = nl.op()
            out["op"] = {"voltages": op.voltages, "probes": op.probes}
            out["flow_op"] = _flow_op(nl, op)
        elif a[0] == "dc":
            r = nl.dc()
            names = plotted(r, [k for k in r.names if k.startswith("V(")][:8])
            out["dc"] = {"source": a[1], "x": _clean(r.t),
                         "signals": {n: _clean(r[n]) for n in names}}
        elif a[0] == "ac":
            r = nl.ac()
            outs = [n for n in plot_names if n.startswith("V(")] or [f"V({n})" for n in list(r._node)[-4:]]
            traces = {}
            for o in outs:
                lo, hi = r.corners(o)
                f_pk, g_pk = r.peak(o)
                traces[o] = {"mag_db": _clean(r.mag_db(o)), "phase_deg": _clean(r.phase_deg(o)),
                             "peak_hz": f_pk, "peak_db": g_pk,
                             "f_low": lo if np.isfinite(lo) else None,
                             "f_high": hi if np.isfinite(hi) else None}
            out["ac"] = {"freq": _clean(r.freq), "traces": traces}

    if nl.tran:
        steps = nl.tran["t_end"] / nl.tran["dt"]
        if steps > MAX_STEPS:
            raise ValueError(f"transient needs {steps:.3g} steps (limit {MAX_STEPS:g}); "
                             f"increase the time step or shorten the simulation")
        res = nl.run()
        names = plotted(res, [n for n in res.names if n.startswith("V(")][:8])
        t, sig = _decimate(res.t, {n: res[n] for n in names}, max_points)
        stats = dict(res.meta["stats"])
        out["flow"] = _flow_tran(res, res.last(nl.window) if nl.window else res.window(res.t[-1] * 0.5))
        out["tran"] = {"t": _clean(t), "signals": {n: _clean(v) for n, v in sig.items()},
                       "stats": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}}
        if nl.losses is not None:
            try:
                lres = res.last(nl.window) if nl.window else res.window(res.t[-1] * 0.5)   # settled half
                out["losses"] = lres.loss_report(nl.losses["devices"] or None, nl.losses["input"] or None,
                                                 nl.losses["output"] or None).to_dict()
            except Exception as exc:                  # a wrong name must not lose the waveforms
                warnings.append(f".losses: {exc}")
        if nl.meters:
            from ..analysis.instruments import read_all
            readings, meter_warns = read_all(res.last(nl.window) if nl.window else res, nl.meters)
            def _json_value(v):                       # NaN / inf are not valid JSON: send null
                if isinstance(v, (float, np.floating)):
                    return float(v) if np.isfinite(v) else None
                if isinstance(v, (int, np.integer, bool, str)) or v is None:
                    return v.item() if isinstance(v, np.generic) else v
                return None
            out["meters"] = [{"name": r.name, "kind": r.kind, "text": r.text,
                              "values": {k: _json_value(v) for k, v in r.values.items()
                                         if isinstance(v, (int, float, np.floating, np.integer, bool, str)) or v is None}}
                             for r in readings]
            warnings.extend(meter_warns)
        if nl.measures:
            from ..analysis.measures import measure as _measure
            mres = res.last(nl.window) if nl.window else res
            out["measures"] = {}
            for m in nl.measures:                # one bad .measure must not lose the results
                label = " ".join(m)
                try:
                    out["measures"][label] = float(_measure(mres, m))
                except Exception as exc:
                    out["measures"][label] = None
                    warnings.append(f".measure {label}: {exc}")
    if not nl.tran and not nl.analyses:
        raise ValueError("the netlist has no analysis: enable Transient, Operating point, AC or DC sweep")
    return out


def converter_design(req):
    """The editor's converter wizard: size a topology, design the compensator and return the text, the loop Bode data and a runnable netlist."""
    from ..powerelec import converters as cvt
    from ..powerelec import magnetics as mg
    from ..powerelec import smallsignal as ss
    from ..core.units import parse_value
    num = lambda k, d: parse_value(str(req.get(k, d)))                      # noqa: E731
    fsw = num("fsw", "100k")
    d = cvt.design(str(req.get("topology", "buck")), num("vin", 24), num("vout", 12), num("iout", 5), fsw, num("ripple_i", 0.3), num("ripple_v", 0.01),
                   rc=num("rc", 0))
    control = str(req.get("control", "open"))
    netlist = d.netlist(control)
    out = {"ok": True, "text": d.to_text(), "netlist": netlist, "duty": d.duty, "title": f"{d.topology} converter"}
    if d.model is not None:
        f = np.logspace(1, math.log10(fsw / 2), 220)
        plant = d.model.gvd.freq_response(f)
        bode = {"freq": _clean(f), "plant_db": _clean(plant["mag_db"]), "plant_deg": _clean(plant["phase_deg"])}
        comp = getattr(d, "compensator", None) if control != "open" else None
        if comp is not None:
            loop = comp.tf * d.model.gvd
            lr = loop.freq_response(f)
            bode.update({"loop_db": _clean(lr["mag_db"]), "loop_deg": _clean(lr["phase_deg"])})
            mgn = getattr(d, "loop_margins", None) or ss.margins(loop, 1.0, fsw / 2)
            out["compensator"] = comp.to_text()
            out["margins"] = {k: (float(v) if v is not None else None) for k, v in mgn.items()}
        out["bode"] = bode
    try:
        p, st = d.parts, d.stress
        if d.topology in ("buck", "boost", "buckboost"):
            out["magnetics"] = mg.design_inductor(p["L"], st["iL_peak"], st["iL_rms"], fsw, di_pp=2 * (st["iL_peak"] - st["iL_avg"])).to_text()
        elif d.topology == "flyback":
            out["magnetics"] = mg.design_flyback_transformer(p["Lm"], st["i_primary_peak"], st["i_primary_peak"] * 0.55, p["n"], fsw, d.spec["iout"]).to_text()
    except ValueError as exc:
        out["magnetics"] = f"(no catalogue core fits: {exc})"
    out["efficiency"] = [[f, d.efficiency(f * d.spec["iout"])["efficiency"]] for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
    return out


class _Handler(BaseHTTPRequestHandler):
    server_version = "OpenPE"

    def log_message(self, fmt, *args):  # keep the console quiet
        if os.environ.get("OPENPE_SERVER_LOG"):
            super().log_message(fmt, *args)

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            with open(EDITOR_HTML, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/ping":
            from .. import __version__
            self._send(200, {"ok": True, "version": __version__})
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in ("/api/simulate", "/api/converter"):
            self._send(404, {"ok": False, "error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                raise ValueError("request too large")
            req = json.loads(self.rfile.read(n) or b"{}")
            result = converter_design(req) if path == "/api/converter" else simulate_netlist(str(req.get("netlist", "")))
            self._send(200, result)
        except Exception as exc:  # report any simulation error to the editor
            self._send(200, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def make_server(host="127.0.0.1", port=8765):
    return ThreadingHTTPServer((host, port), _Handler)


def serve(host="127.0.0.1", port=8765, open_browser=True):
    httpd = make_server(host, port)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"OpenPE schematic editor running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    # Allow "Run" on this file directly (e.g. from PyCharm).
    import sys as _sys
    _sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from openpe.apps.server import serve as _serve
    _serve()
