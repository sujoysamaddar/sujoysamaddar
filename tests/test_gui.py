"""Drive OpenPE Studio (the Tkinter desktop GUI) for real.  Skipped when
Tkinter or a display is unavailable (CI runs it under xvfb)."""
import os
import time

import pytest

tk = pytest.importorskip("tkinter")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture()
def app():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    from openpe.gui import Studio
    a = Studio(root, os.path.join(ROOT, "circuits", "rlc_step.net"))
    root.update()
    yield a
    a.dirty = False
    a.quit()


def _pump(app, cond, timeout=60):
    t0 = time.time()
    while not cond():
        app.root.update()
        time.sleep(0.02)
        assert time.time() - t0 < timeout, "GUI did not finish in time"
    app.root.update()


def test_transient_run_fills_waveform_tab(app):
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    assert "tran" in app.result
    assert app.sig_list.size() == 2                      # V(b), I(L1) from .plot
    assert len(app.fig_w.axes) == 2                      # stacked subplots
    app.overlay.set(True)
    app.plot_waves()
    assert len(app.fig_w.axes) == 1
    assert "max V(b)" in app.measure_var.get()
    assert app.nb.index(app.nb.select()) == 0


def test_op_ac_and_dc_results(app):
    app.load(os.path.join(ROOT, "circuits", "ce_amplifier.net"))
    app.run_netlist()
    _pump(app, lambda: app.result is not None and "op" in app.result and not app.busy)
    groups = app.op_tree.get_children()
    assert len(groups) == 2
    values = {app.op_tree.item(i, "text"): app.op_tree.item(i, "values")[0]
              for g in groups for i in app.op_tree.get_children(g)}
    assert values["V(c)"].startswith("8.99")              # collector bias ~8.997 V
    assert len(app.fig_ac.axes) == 2                      # magnitude + phase
    app.load(os.path.join(ROOT, "circuits", "diode_iv.net"))
    app.result = None
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    assert "dc" in app.result and len(app.fig_dc.axes) == 1


def test_syntax_error_goes_to_log(app):
    app.set_text("R1 a 0 xyz\n.op\n")
    app.run_netlist()
    _pump(app, lambda: not app.busy)
    assert "line 1" in app.log.get("1.0", "end")


def test_edit_save_and_reload(app, tmp_path):
    p = tmp_path / "x.net"
    app.set_text("V1 a 0 DC 2\nR1 a 0 1k\n.op\n")
    app.text.insert("end", "* edited\n")
    app.root.update()
    assert app.dirty
    app.path = str(p)
    app.save()
    assert not app.dirty and "* edited" in p.read_text()
    app.load(str(p))
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    assert app.result["op"]["voltages"]["a"] == pytest.approx(2.0)


def test_example_script_runs_and_shows_plots(app):
    app.run_script(os.path.join(ROOT, "examples", "07_digital_control_cblock.py"))
    _pump(app, lambda: app.proc is not None and app.proc.poll() is not None and not app.busy, timeout=120)
    log = app.log.get("1.0", "end")
    assert "07_digital_control_cblock.py: OK" in log, log
    assert app.img_list.size() >= 1 and app.img_list.get(0).endswith(".png")


def _peak(app, sig="V(b)"):
    return max(v for v in app.result["tran"]["signals"][sig] if v is not None)


def test_design_parameter_panel_edits_and_autoruns(app):
    labels = {app.ptree.item(i, "text") for g in app.ptree.get_children() for i in app.ptree.get_children(g)}
    assert {"value", "time step", "stop time"} <= labels
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    peak_r5 = _peak(app)                                  # R1 = 5 ohm: underdamped, ~44 % overshoot
    app.select_param("R1.value")
    assert app.p_value.get() == "5"
    app.result = None
    app.p_value.set("40")                                 # heavier damping
    assert app.apply_param()
    assert "R1 in a 40" in app.text.get("1.0", "end")
    _pump(app, lambda: app.result is not None and not app.busy)   # auto-run re-simulated
    assert _peak(app) < peak_r5 - 2
    assert "changed" in app.ptree.item("p:R1.value", "tags")
    # slider: nominal x10^0.5, applied on release
    app._scale_moved("0.5")
    assert app.p_value.get() == "15.8"
    # +/-10 % stepping and reset to the original value
    app.p_value.set("10")
    app.step_param(+1)
    assert app.p_value.get() == "11"
    app.reset_param()
    assert "R1 in a 5" in app.text.get("1.0", "end")
    _pump(app, lambda: not app.busy)


def test_parameter_sweep_overlays_runs(app):
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    app.select_param("R1.value")
    app.sw_from.set("2")
    app.sw_to.set("50")
    app.sw_n.set("4")
    app.sw_log.set(True)
    app.sw_signal.set("V(b)")
    app.run_sweep()
    _pump(app, lambda: app.sweep_data is not None and not app.busy, timeout=120)
    runs = app.sweep_data["runs"]
    assert [r["value"] for r in runs] == pytest.approx([2, 2 * 25 ** (1 / 3), 2 * 25 ** (2 / 3), 50])
    peaks = [r["max"] for r in runs]
    assert peaks == sorted(peaks, reverse=True)          # more damping, less overshoot
    assert len(app.fig_w.axes) == 1 and len(app.fig_w.axes[0].lines) == 4
    assert "sweep of R1.value" in app.log.get("1.0", "end")
    assert "R1 in a 5" in app.text.get("1.0", "end")      # the sweep does not modify the design


def test_script_and_simulation_busy_states_are_independent(app):
    app.run_script(os.path.join(ROOT, "examples", "07_digital_control_cblock.py"))
    assert app.script_busy and not app.sim_busy
    app.result = None
    app.run_netlist()                                     # must not be blocked by the script
    _pump(app, lambda: app.result is not None and not app.sim_busy)
    _pump(app, lambda: not app.script_busy, timeout=120)


def test_standard_value_buttons_and_snap(app):
    app.select_param("R1.value")
    app.series_var.set("E24")
    app.p_value.set("4.6k")
    app.std_snap()                                        # nearest E24 value, applied to the netlist
    assert "R1 in a 4.7k" in app.text.get("1.0", "end")
    app.std_step(+1)                                      # 4.7k -> 5.1k
    assert app.p_value.get() == "5.1k" and "R1 in a 5.1k" in app.text.get("1.0", "end")
    app.std_step(-1)
    app.std_step(-1)                                      # 5.1k -> 4.7k -> 4.3k
    assert "R1 in a 4.3k" in app.text.get("1.0", "end")
    app.series_var.set("E96")
    app.std_step(+1)                                      # 4.3k is not an E96 value: next one up is 4.32k
    assert app.p_value.get() == "4.32k"
    app.std_step(+1)
    assert app.p_value.get() == "4.42k"
    _pump(app, lambda: not app.sim_busy and app._autorun_job is None)


def test_snap_whole_design_and_undo(app):
    app.autorun.set(False)
    app.set_text("V1 a 0 DC 5\nR1 a b 4.6k\nC1 b 0 12.3n\nL1 b 0 5.2u\n.op\n")
    app.snap_dialog("E24", "RC")
    txt = app.text.get("1.0", "end")
    assert "R1 a b 4.7k" in txt and "C1 b 0 12n" in txt and "L1 b 0 5.2u" in txt
    assert "R1.value" in app.nominal and app.nominal["R1.value"] == "4.6k"      # original values remembered
    assert "snapped to E24" in app.log.get("1.0", "end")
    app.text.edit_undo()                                                # a single Ctrl+Z restores everything
    restored = app.text.get("1.0", "end")
    assert "R1 a b 4.6k" in restored and "C1 b 0 12.3n" in restored


def test_value_edit_is_one_undo_step(app):
    app.autorun.set(False)
    app.select_param("R1.value")
    app.p_value.set("22")
    app.apply_param()
    assert "R1 in a 22" in app.text.get("1.0", "end")
    app.text.edit_undo()
    assert "R1 in a 5" in app.text.get("1.0", "end") and "R1 in a 22" not in app.text.get("1.0", "end")


def test_scheduled_change_is_inserted_validated_and_marked_on_the_plot(app, monkeypatch):
    shown = []
    monkeypatch.setattr("openpe.gui.messagebox.showerror", lambda title, msg, **kw: shown.append(msg))
    app.autorun.set(False)
    app.schedule_change("2m R1 20")
    txt = app.text.get("1.0", "end")
    assert ".change 2m R1 20" in txt
    assert txt.index(".change 2m R1 20") < txt.index(".tran")           # inserted before the analysis lines
    labels = {app.ptree.item(i, "text") for g in app.ptree.get_children() for i in app.ptree.get_children(g)}
    assert "time" in labels                                             # .change shows up as a design parameter
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    assert app.result["changes"][0]["target"] == "R1"
    assert any(ln.get_linestyle() == "--" for ax in app.fig_w.axes for ln in ax.lines)   # change marker drawn
    n = len(app.result["changes"])
    app.schedule_change("1m NOPE 5")                                    # unknown target: rejected, not inserted
    assert ".change 1m NOPE 5" not in app.text.get("1.0", "end")
    assert shown and "unknown target 'NOPE'" in shown[0]
    app.run_netlist()
    _pump(app, lambda: not app.busy)
    assert len(app.result["changes"]) == n


LOSS_NET = """V1 in 0 DC 100
S1 in out g ron=0.1 eon=100u eoff=100u vref=100 iref=10
R1 out 0 9.9
B1 CONST d value=0.4
B2 PWM g d freq=10k
.tran 0.5u 4m
.window 2m
.losses in=V1 out=R1
.end
"""


def test_losses_tab_shows_the_report(app):
    app.set_text(LOSS_NET)
    app.autorun.set(False)
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    rows = [app.loss_tree.item(i) for i in app.loss_tree.get_children()]
    assert rows[0]["text"] == "S1" and rows[0]["values"][0] == "Switch"
    assert float(rows[0]["values"][2]) == pytest.approx(2.0, rel=0.02)          # 200 uJ x 10 kHz switching loss
    assert rows[-1]["text"] == "all devices"
    assert "Efficiency" in app.loss_summary.get()
    app.set_text("V1 a 0 DC 1\nR1 a 0 1\n.tran 1u 10u\n.end\n")                 # no .losses -> hint
    app.result = None
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    assert not app.loss_tree.get_children() and ".losses" in app.loss_summary.get()


def test_step_metrics_and_solve_for_target(app, monkeypatch):
    shown = []
    monkeypatch.setattr("openpe.gui.messagebox.showerror", lambda title, msg, **kw: shown.append(msg))
    monkeypatch.setattr("openpe.gui.messagebox.showinfo", lambda title, msg, **kw: shown.append(msg))
    assert app.step_metrics("V(b)") is None and "Run a transient" in shown[-1]        # nothing simulated yet
    app.autorun.set(False)
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    info = app.step_metrics("V(b)", t_step=0.0)
    assert info["overshoot_pct"] == pytest.approx(44.43, abs=0.1)
    assert "overshoot 44." in app.measure_var.get() and "[step metrics]" in app.log.get("1.0", "end")
    app.select_param("R1.value")
    app.sw_from.set("2")
    app.sw_to.set("50")
    app.solve_dialog("overshoot V(b) = 20")
    assert app.sim_busy
    _pump(app, lambda: not app.sim_busy, timeout=120)
    txt = app.text.get("1.0", "end")
    assert "R1 in a 9.1" in txt                                                      # solved value written into the netlist
    assert "=== solve R1.value for overshoot V(b) = 20 ===" in app.log.get("1.0", "end")
    assert "R1.value = 9.1" in app.log.get("1.0", "end")
    app.solve_dialog("overshoot V(b) = 20 =")                                         # malformed: rejected, nothing starts
    assert not app.sim_busy and "measurement = value" in shown[-1]
    app.sw_from.set("2")
    app.sw_to.set("3")
    app.solve_dialog("overshoot V(b) = 20")                                          # not bracketed: reported in the Log
    _pump(app, lambda: not app.sim_busy, timeout=120)
    assert "not between the measurements" in app.log.get("1.0", "end")


def test_power_system_file_runs_in_studio(app):
    app.load(os.path.join(ROOT, "powersystems", "industrial_plant.psys"))
    assert app.params == []                                # no design-parameter panel for power-system files
    app.run_netlist()
    _pump(app, lambda: app.power_png is not None and not app.busy)
    report = app.power_text.get("1.0", "end")
    assert "Load flow" in report and "Short circuit" in report and "PPE" in report
    assert os.path.getsize(app.power_png) > 5000
    assert app.nb.select() == str(app.tab_power)
    assert "psys:" + os.path.join(ROOT, "powersystems", "industrial_plant.psys") in app.tree.get_children(
        app.tree.get_children()[-1]) or any(i.startswith("psys:") for g in app.tree.get_children()
                                            for i in app.tree.get_children(g))


def test_meters_tab_shows_instrument_readings(app):
    app.load(os.path.join(ROOT, "circuits", "instrumented_buck.net"))
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    text = app.meter_text.get("1.0", "end")
    assert "voltmeter VM" in text and "power analyzer PA" in text and "indicator LED" in text
    app.load(os.path.join(ROOT, "circuits", "rlc_step.net"))
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    assert "no .meter lines" in app.meter_text.get("1.0", "end")
    if os.path.exists(os.path.join(ROOT, "instrumented_buck.csv")):
        os.remove(os.path.join(ROOT, "instrumented_buck.csv"))


def test_theme_switch_recolours_widgets_and_plots(app):
    from openpe import theme
    app.set_theme("dark")
    dark = theme.palette("dark")
    assert app.text.cget("background") == dark["field"]
    from tkinter import ttk
    assert str(ttk.Style(app.root).lookup("TFrame", "background")) == dark["bg"]
    assert app.fig_w.get_facecolor()[:3] == pytest.approx(tuple(int(dark["plot_bg"][i:i + 2], 16) / 255 for i in (1, 3, 5)), abs=0.01)
    assert app.dark_var.get() is True
    app.set_theme("light")
    light = theme.palette("light")
    assert app.text.cget("background") == light["field"]
    assert app.dark_var.get() is False


def test_waveform_hover_cursor_reads_values(app):
    from matplotlib.backend_bases import MouseEvent
    app.run_netlist()
    _pump(app, lambda: app.result is not None and not app.busy)
    app.canvas_w.draw()
    ax = app.fig_w.axes[0]
    t = app.result["tran"]["t"]
    xd, yd = ax.transData.transform((t[len(t) // 2], 5.0))
    app.canvas_w.callbacks.process("motion_notify_event", MouseEvent("motion_notify_event", app.canvas_w, xd, yd))
    cross = app.fig_w._openpe_crosshair
    assert cross.note is not None and len(cross.vlines) == len(app.fig_w.axes)
    text = cross.note.get_text()
    assert "V(b)" in text and "ms" in text                    # the time and the curve's value at that time
    app.canvas_w.callbacks.process("figure_leave_event", type("E", (), {})())
    assert cross.note is None


def test_ev_station_file_runs_in_studio(app):
    path = os.path.join(ROOT, "evstations", "downtown_hub.evs")
    app.load(path)
    assert app.params == []                                # no design-parameter panel for station files
    app.run_netlist()
    _pump(app, lambda: app.power_png is not None and not app.busy, timeout=120)
    report = app.power_text.get("1.0", "end")
    assert "EV charging station 'downtown_hub'" in report or "EV charging station 'Downtown hub'" in report
    assert "Components" in report and "arc flash at LV" in report
    assert os.path.getsize(app.power_png) > 20000
    assert any(i == "evs:" + path for g in app.tree.get_children() for i in app.tree.get_children(g))


def test_ev_design_brief_runs_in_studio(app):
    path = os.path.join(ROOT, "evstations", "design_highway_limited.evs")
    app.load(path)
    assert app.params == []
    app.run_netlist()
    _pump(app, lambda: app.power_png is not None and not app.busy, timeout=240)
    report = app.power_text.get("1.0", "end")
    assert "Design for" in report and "Capital cost" in report and "Expansion plan" in report
    assert os.path.getsize(app.power_png) > 20000
