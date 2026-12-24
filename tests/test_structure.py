"""Architecture tests: layering of the sub-packages, import health and backward-compatible import paths."""
import ast
import importlib
import os
import pkgutil

import pytest

import openpe
from openpe import _compat

PKG_DIR = os.path.dirname(openpe.__file__)

# package -> packages it may import at module level (see docs/architecture.md)
ALLOWED = {
    "controls": set(),
    "core": {"controls"},
    "analysis": {"core", "controls"},
    "powerelec": {"core", "controls"},
    "photonics": {"core"},
    "energy": {"core"},
    "power": {"core"},
    "ev": {"core", "energy", "power", "powerelec"},
    "formats": {"core", "controls", "powerelec", "photonics", "embedded"},
    "cosim": {"core", "controls"},
    "embedded": {"core", "controls", "cosim"},
    "vlsi": {"core"},
    "verification": {"core", "formats"},
    "apps": {"core", "controls", "analysis", "powerelec", "photonics", "energy", "power", "ev", "formats", "cosim", "verification", "embedded", "vlsi"},
}
INFRA = {"_paths", "_compat", "__version__", "root"}


def _module_level_imports():
    """{package: {imported package: [(module, imported name)]}} from the module-level import statements."""
    out = {}
    for dp, _dn, fn in os.walk(PKG_DIR):
        if "__pycache__" in dp or os.sep + "data" in dp.replace(PKG_DIR, ""):
            continue
        for f in fn:
            if not f.endswith(".py"):
                continue
            path = os.path.join(dp, f)
            mod = "openpe." + os.path.relpath(path, PKG_DIR)[:-3].replace(os.sep, ".")
            is_pkg = f == "__init__.py"
            if is_pkg:
                mod = mod[:-9]
            parts = mod.split(".")
            if len(parts) < 3 and not is_pkg:
                continue                                   # top-level modules (cli, __main__, _compat ...) are not part of a layer
            here = parts[1] if len(parts) > 1 else "root"
            stack = list(ast.parse(open(path).read()).body)
            while stack:
                n = stack.pop()
                if isinstance(n, (ast.If, ast.Try)):
                    stack += n.body + getattr(n, "orelse", []) + [x for h in getattr(n, "handlers", []) for x in h.body]
                    continue
                names = []
                if isinstance(n, ast.ImportFrom):
                    if n.level:
                        base = parts if is_pkg else parts[:-1]
                        base = base[:len(base) - (n.level - 1)]
                        absn = ".".join(base + ([n.module] if n.module else []))
                    else:
                        absn = n.module or ""
                    names = [absn] + [absn + "." + x.name for x in n.names]
                elif isinstance(n, ast.Import):
                    names = [x.name for x in n.names]
                for m in names:
                    if m.startswith("openpe."):
                        there = m.split(".")[1]
                        if there != here and there not in INFRA:
                            out.setdefault(here, {}).setdefault(there, []).append((mod, m))
    return out


def test_layering_rules_are_respected():
    imports = _module_level_imports()
    bad = []
    for pkg, targets in imports.items():
        for tgt, where in targets.items():
            if pkg in ALLOWED and tgt not in ALLOWED[pkg]:
                bad.append(f"{pkg} must not import {tgt}: {where[0][0]} imports {where[0][1]}")
    assert not bad, "\n".join(bad)


def test_package_dependency_graph_is_acyclic():
    graph = {p: set(t) for p, t in _module_level_imports().items()}
    state = {}

    def visit(n, path):
        state[n] = 1
        for m in graph.get(n, ()):
            if state.get(m) == 1:
                raise AssertionError("import cycle between packages: " + " -> ".join(path + [n, m]))
            if m not in state:
                visit(m, path + [n])
        state[n] = 2
    for n in list(graph):
        if n not in state:
            visit(n, [])


def _tk_modules():
    """The Tk front end is imported by test_gui under a display; here it is skipped (importing it selects the TkAgg backend, which fails headless)."""
    return {"openpe.apps.gui", "openpe.apps.theme", "openpe.gui", "openpe.theme"}


def test_every_module_imports_cleanly():
    skip = _tk_modules()
    failed = []
    for info in pkgutil.walk_packages(openpe.__path__, "openpe."):
        if info.name in skip or ".data" in info.name:
            continue
        try:
            importlib.import_module(info.name)
        except Exception as exc:                            # noqa: BLE001
            failed.append(f"{info.name}: {type(exc).__name__}: {exc}")
    assert not failed, "\n".join(failed)


def test_old_import_paths_resolve_to_the_same_objects():
    for old, new in _compat.ALIASES.items():
        if old in _tk_modules() or new in _tk_modules():
            continue
        a, b = importlib.import_module(old), importlib.import_module(new)
        assert a is b, old
        assert b.__spec__.name == new                       # the real module keeps its own spec
    from openpe.simulator import Simulator
    from openpe.core.simulator import Simulator as S2
    assert Simulator is S2 and openpe.simulator is openpe.core.simulator and openpe.control is openpe.controls.blocks


def test_top_level_is_tidy():
    """New code goes into a sub-package: only the documented entry points live directly under openpe/."""
    top = {f for f in os.listdir(PKG_DIR) if f.endswith(".py")}
    assert top == {"__init__.py", "__main__.py", "cli.py", "_compat.py", "_paths.py"}, top


def test_bundled_data_and_editor_are_found():
    from openpe._paths import data_root
    assert os.path.isdir(os.path.join(data_root(), "circuits"))
    from openpe.apps import server
    assert os.path.exists(server.EDITOR_HTML)
