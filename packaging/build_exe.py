"""Build a standalone one-folder application with PyInstaller (run it on each operating system you want to ship for):

    pip install .[exe]
    python packaging/build_exe.py            # -> dist/openpe/openpe(.exe), bundled with the editor and the example files

Double-clicking the program starts the schematic editor in the browser; `openpe run file.net`, `openpe converter ...` and the other commands work as usual.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sep = ";" if os.name == "nt" else ":"
cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "openpe", "--onedir",
       "--collect-submodules", "openpe", "--hidden-import", "matplotlib.backends.backend_agg",
       "--add-data", f"{os.path.join(ROOT, 'openpe', 'apps', 'editor')}{sep}openpe/apps/editor"]
for d in ("circuits", "powersystems", "evstations", "examples"):
    cmd += ["--add-data", f"{os.path.join(ROOT, d)}{sep}openpe/data/{d}"]
if os.name != "nt":                                                     # the Windows build keeps Tkinter (python.org Python ships it) for OpenPE Studio
    cmd += ["--exclude-module", "tkinter"]
cmd += [os.path.join(ROOT, "packaging", "openpe_launcher.py")]
sys.exit(subprocess.call(cmd, cwd=ROOT))
