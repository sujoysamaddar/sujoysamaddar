"""Look and feel of OpenPE Studio: a light and a dark palette, ttk styles and matching matplotlib settings.

    from openpe import theme
    p = theme.apply(root, "dark")      # styles every ttk and classic Tk widget under root
    theme.style_axes(ax, p)            # for axes that are drawn outside the normal plot code

The palette is a plain dict, so the rest of the GUI can read colours from it (for example the
syntax highlighting in the netlist editor).
"""
import tkinter as tk
from tkinter import ttk

PALETTES = {
    "light": {
        "bg": "#eef1f6",          # window background
        "panel": "#ffffff",       # cards, notebook pages, buttons
        "field": "#ffffff",       # text areas, lists, entries
        "fg": "#1f2937",
        "muted": "#6b7280",
        "border": "#d3d9e3",
        "accent": "#2563eb",
        "accent_hi": "#1d4ed8",
        "accent_fg": "#ffffff",
        "sel": "#dbe6fb",         # selected rows / hovered buttons
        "head": "#e4eaf4",        # table headings
        "ok": "#15803d",
        "err": "#dc2626",
        "warn": "#d97706",
        "comment": "#6b7280",
        "directive": "#2563eb",
        "block": "#7c3aed",
        "elem": "#0f766e",
        "plot_bg": "#ffffff",
        "plot_fg": "#1f2937",
        "grid": "#e5e7eb",
    },
    "dark": {
        "bg": "#171b22",
        "panel": "#20252f",
        "field": "#11151c",
        "fg": "#e5e7eb",
        "muted": "#9aa3b2",
        "border": "#333a48",
        "accent": "#3b82f6",
        "accent_hi": "#60a5fa",
        "accent_fg": "#0b1220",
        "sel": "#1f3556",
        "head": "#252c39",
        "ok": "#4ade80",
        "err": "#f87171",
        "warn": "#fbbf24",
        "comment": "#8b93a1",
        "directive": "#7fb0ff",
        "block": "#c4a5ff",
        "elem": "#5eead4",
        "plot_bg": "#171b22",
        "plot_fg": "#e5e7eb",
        "grid": "#2a3140",
    },
}

# colour cycle for curves: readable on both backgrounds
CURVES = ["#2563eb", "#dc2626", "#15803d", "#d97706", "#7c3aed", "#0f766e", "#db2777", "#475569"]


def palette(name):
    return PALETTES["dark" if name == "dark" else "light"]


def mpl_rc(name):
    """matplotlib rcParams for a palette: applies to every figure and axes created afterwards."""
    p = palette(name)
    from cycler import cycler
    return {
        "figure.facecolor": p["plot_bg"], "axes.facecolor": p["plot_bg"], "savefig.facecolor": p["plot_bg"],
        "axes.edgecolor": p["border"], "axes.labelcolor": p["plot_fg"], "axes.titlecolor": p["plot_fg"],
        "axes.titleweight": "bold", "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.color": p["muted"], "ytick.color": p["muted"], "text.color": p["plot_fg"],
        "axes.grid": True, "grid.color": p["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.prop_cycle": cycler(color=CURVES),
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 1.3, "font.size": 9,
    }


def style_axes(ax, name):
    """Recolour one existing axes (used when the theme changes while plots are on screen)."""
    p = palette(name)
    ax.set_facecolor(p["plot_bg"])
    ax.title.set_color(p["plot_fg"])
    ax.xaxis.label.set_color(p["plot_fg"])
    ax.yaxis.label.set_color(p["plot_fg"])
    ax.tick_params(colors=p["muted"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(p["border"])
    ax.grid(True, color=p["grid"], linewidth=0.8)
    leg = ax.get_legend()
    if leg is not None:
        for t in leg.get_texts():
            t.set_color(p["plot_fg"])


def apply(root, name="light"):
    """Apply a palette to the ttk styles, the option database and every existing classic Tk widget."""
    p = palette(name)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")                       # the only built-in theme that takes colours everywhere
    except tk.TclError:
        pass
    root.configure(background=p["bg"])
    style.configure(".", background=p["bg"], foreground=p["fg"], fieldbackground=p["field"],
                    bordercolor=p["border"], lightcolor=p["panel"], darkcolor=p["border"],
                    troughcolor=p["bg"], selectbackground=p["accent"], selectforeground=p["accent_fg"],
                    insertcolor=p["fg"], focuscolor=p["accent"])
    style.configure("TFrame", background=p["bg"])
    style.configure("Card.TFrame", background=p["panel"])
    style.configure("TLabel", background=p["bg"], foreground=p["fg"])
    style.configure("Card.TLabel", background=p["panel"], foreground=p["fg"])
    style.configure("Muted.TLabel", background=p["bg"], foreground=p["muted"])
    style.configure("Heading.TLabel", background=p["bg"], foreground=p["fg"], font=("TkDefaultFont", 11, "bold"))
    style.configure("Sub.TLabel", background=p["bg"], foreground=p["fg"], font=("TkDefaultFont", 9, "bold"))
    style.configure("Status.TLabel", background=p["panel"], foreground=p["muted"], padding=(10, 4))
    style.configure("TSeparator", background=p["border"])
    style.configure("TLabelframe", background=p["bg"], bordercolor=p["border"], relief="solid")
    style.configure("TLabelframe.Label", background=p["bg"], foreground=p["muted"])
    style.configure("TPanedwindow", background=p["bg"])
    style.configure("Sash", sashthickness=6, gripcount=0)
    style.configure("TButton", background=p["panel"], foreground=p["fg"], bordercolor=p["border"],
                    lightcolor=p["panel"], darkcolor=p["panel"], padding=(10, 4), relief="flat", focusthickness=0)
    style.map("TButton", background=[("pressed", p["sel"]), ("active", p["sel"]), ("disabled", p["bg"])],
              foreground=[("disabled", p["muted"])], bordercolor=[("active", p["accent"])])
    style.configure("Accent.TButton", background=p["accent"], foreground=p["accent_fg"], bordercolor=p["accent"],
                    lightcolor=p["accent"], darkcolor=p["accent"], padding=(14, 5), font=("TkDefaultFont", 10, "bold"))
    style.map("Accent.TButton", background=[("pressed", p["accent_hi"]), ("active", p["accent_hi"]),
                                             ("disabled", p["border"])],
              foreground=[("disabled", p["muted"])])
    style.configure("TEntry", fieldbackground=p["field"], foreground=p["fg"], bordercolor=p["border"],
                    padding=(4, 2))
    style.configure("TCombobox", fieldbackground=p["field"], foreground=p["fg"], arrowcolor=p["fg"],
                    bordercolor=p["border"])
    style.map("TCombobox", fieldbackground=[("readonly", p["field"])])
    style.configure("TCheckbutton", background=p["bg"], foreground=p["fg"])
    style.configure("TRadiobutton", background=p["bg"], foreground=p["fg"])
    style.map("TCheckbutton", background=[("active", p["bg"])])
    style.configure("TNotebook", background=p["bg"], bordercolor=p["border"], tabmargins=(4, 4, 4, 0))
    style.configure("TNotebook.Tab", background=p["bg"], foreground=p["muted"], padding=(14, 6),
                    bordercolor=p["border"])
    style.map("TNotebook.Tab", background=[("selected", p["panel"]), ("active", p["sel"])],
              foreground=[("selected", p["accent"]), ("active", p["fg"])])
    style.configure("Treeview", background=p["field"], fieldbackground=p["field"], foreground=p["fg"],
                    bordercolor=p["border"], rowheight=22)
    style.map("Treeview", background=[("selected", p["sel"])], foreground=[("selected", p["fg"])])
    style.configure("Treeview.Heading", background=p["head"], foreground=p["fg"], bordercolor=p["border"],
                    font=("TkDefaultFont", 9, "bold"), padding=(6, 3))
    style.map("Treeview.Heading", background=[("active", p["sel"])])
    style.configure("TScrollbar", background=p["panel"], troughcolor=p["bg"], bordercolor=p["bg"],
                    arrowcolor=p["muted"], gripcount=0)
    style.map("TScrollbar", background=[("active", p["border"])])
    style.configure("Horizontal.TProgressbar", background=p["accent"], troughcolor=p["border"], bordercolor=p["border"])
    style.configure("TProgressbar", background=p["accent"], troughcolor=p["border"], bordercolor=p["border"])

    # classic Tk widgets created after this point, and the option database used by dialogs
    root.option_add("*Text.background", p["field"])
    root.option_add("*Text.foreground", p["fg"])
    root.option_add("*Text.insertBackground", p["fg"])
    root.option_add("*Listbox.background", p["field"])
    root.option_add("*Listbox.foreground", p["fg"])
    root.option_add("*Listbox.selectBackground", p["accent"])
    root.option_add("*Listbox.selectForeground", p["accent_fg"])
    root.option_add("*Menu.background", p["panel"])
    root.option_add("*Menu.foreground", p["fg"])
    root.option_add("*Menu.activeBackground", p["accent"])
    root.option_add("*Menu.activeForeground", p["accent_fg"])
    root.option_add("*Canvas.background", p["plot_bg"])
    recolor_tree(root, p)

    import matplotlib as mpl
    mpl.rcParams.update(mpl_rc(name))
    return p


def recolor_tree(widget, p):
    """Re-colour the classic Tk widgets already on screen (ttk widgets follow the style table)."""
    for w in [widget] + _descendants(widget):
        try:
            if isinstance(w, tk.Text):
                w.configure(background=p["field"], foreground=p["fg"], insertbackground=p["fg"],
                            selectbackground=p["accent"], selectforeground=p["accent_fg"])
            elif isinstance(w, tk.Listbox):
                w.configure(background=p["field"], foreground=p["fg"], selectbackground=p["accent"],
                            selectforeground=p["accent_fg"])
            elif isinstance(w, tk.Canvas):
                w.configure(background=p["plot_bg"])
            elif isinstance(w, tk.Button):                # e.g. the matplotlib navigation toolbar
                w.configure(background=p["panel"], foreground=p["fg"], activebackground=p["sel"],
                            activeforeground=p["fg"], highlightbackground=p["bg"])
            elif isinstance(w, tk.Frame):
                w.configure(background=p["bg"])
            elif isinstance(w, tk.Menu):
                w.configure(background=p["panel"], foreground=p["fg"], activebackground=p["accent"],
                            activeforeground=p["accent_fg"])
        except tk.TclError:
            pass


def _descendants(widget):
    out = []
    for child in widget.winfo_children():
        out.append(child)
        out.extend(_descendants(child))
    return out
