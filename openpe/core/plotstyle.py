"""A modern look for every figure OpenPE draws (``Results.plot``, spectra, Bode plots, TCC curves ...).

    from openpe import plotstyle
    plotstyle.set_default("dark")          # all later plots use the dark palette
    with plotstyle.style("light"):         # or one block at a time
        res.plot("V(out)", save="out.png")

The palettes match OpenPE Studio's light and dark themes.  Only matplotlib is needed (no GUI toolkit).
"""
import contextlib
import functools

PALETTES = {
    "light": {"bg": "#ffffff", "fg": "#1f2937", "muted": "#6b7280", "border": "#d3d9e3", "grid": "#e5e7eb"},
    "dark": {"bg": "#171b22", "fg": "#e5e7eb", "muted": "#9aa3b2", "border": "#333a48", "grid": "#2a3140"},
}
# colour cycle for curves: readable on both backgrounds
CURVES = ["#2563eb", "#dc2626", "#15803d", "#d97706", "#7c3aed", "#0f766e", "#db2777", "#475569"]
_default = ["light"]


def set_default(name):
    """Palette used by every plot from now on ('light' or 'dark')."""
    _default[0] = "dark" if name == "dark" else "light"


def default():
    return _default[0]


def rc(name=None):
    """matplotlib rcParams for a palette."""
    from cycler import cycler
    p = PALETTES["dark" if (name or _default[0]) == "dark" else "light"]
    return {
        "figure.facecolor": p["bg"], "axes.facecolor": p["bg"], "savefig.facecolor": p["bg"],
        "axes.edgecolor": p["border"], "axes.labelcolor": p["fg"], "axes.titlecolor": p["fg"],
        "axes.titleweight": "bold", "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.color": p["muted"], "ytick.color": p["muted"], "text.color": p["fg"],
        "axes.grid": True, "grid.color": p["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=CURVES),
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "font.size": 9,
    }


@contextlib.contextmanager
def style(name=None):
    """Draw with the OpenPE look inside the block."""
    import matplotlib as mpl
    with mpl.rc_context(rc(name)):
        yield


def modern(fn):
    """Decorator: run a plotting function with the OpenPE look."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with style():
            return fn(*args, **kwargs)
    return wrapper


def soft_fill(ax, x, y, color, alpha=0.09):
    """Tint the area between a curve and the bottom of the axes (call after the axes limits are set)."""
    lo, hi = ax.get_ylim()
    ax.fill_between(x, y, lo, color=color, alpha=alpha, linewidth=0, zorder=1)
    ax.set_ylim(lo, hi)
