"""Backward-compatible import paths.

The package used to be a flat collection of modules (``openpe.simulator``, ``openpe.netlist`` ...); it is now organised in sub-packages
(``openpe.core``, ``openpe.formats`` ...).  Importing an old path still works: it returns the *same module object* as the new path, so
``openpe.simulator is openpe.core.simulator`` and ``from openpe.hil import HILRunner`` keep working for existing scripts, notebooks and tests.
New code should import from the sub-packages (see ``docs/architecture.md``).
"""
import importlib
import importlib.abc
import importlib.util
import sys

#: old module path -> new module path
ALIASES = {
    "openpe.apps.plotstyle": "openpe.core.plotstyle",
    "openpe.energy.batterymodel": "openpe.core.batterymodel",
    "openpe.analysis.eseries": "openpe.core.eseries",
    "openpe.banks": "openpe.core.banks",
    "openpe.batterymodel": "openpe.core.batterymodel",
    "openpe.behavioral": "openpe.formats.behavioral",
    "openpe.benchmark": "openpe.verification.benchmark",
    "openpe.changes": "openpe.core.changes",
    "openpe.circuit": "openpe.core.circuit",
    "openpe.codegen": "openpe.cosim.codegen",
    "openpe.control": "openpe.controls.blocks",
    "openpe.converters": "openpe.powerelec.converters",
    "openpe.crossval": "openpe.verification.crossval",
    "openpe.designparams": "openpe.analysis.designparams",
    "openpe.devicelib": "openpe.powerelec.devicelib",
    "openpe.devices": "openpe.core.devices",
    "openpe.drives": "openpe.powerelec.drives",
    "openpe.elements": "openpe.core.elements",
    "openpe.emi": "openpe.analysis.emi",
    "openpe.eseries": "openpe.core.eseries",
    "openpe.fem": "openpe.powerelec.fem",
    "openpe.fmu": "openpe.cosim.fmu",
    "openpe.gridtie": "openpe.powerelec.gridtie",
    "openpe.gui": "openpe.apps.gui",
    "openpe.hil": "openpe.cosim.hil",
    "openpe.instruments": "openpe.analysis.instruments",
    "openpe.losses": "openpe.analysis.losses",
    "openpe.machines": "openpe.powerelec.machines",
    "openpe.magnetics": "openpe.powerelec.magnetics",
    "openpe.measures": "openpe.analysis.measures",
    "openpe.netlist": "openpe.formats.netlist",
    "openpe.optics": "openpe.photonics.optics",
    "openpe.optoelectronics": "openpe.photonics.optoelectronics",
    "openpe.plant": "openpe.energy.plant",
    "openpe.plotstyle": "openpe.core.plotstyle",
    "openpe.pv": "openpe.energy.pv",
    "openpe.pvdb": "openpe.energy.pvdb",
    "openpe.reliability": "openpe.analysis.reliability",
    "openpe.report": "openpe.apps.report",
    "openpe.results": "openpe.core.results",
    "openpe.server": "openpe.apps.server",
    "openpe.simulator": "openpe.core.simulator",
    "openpe.smallsignal": "openpe.powerelec.smallsignal",
    "openpe.solar": "openpe.energy.solar",
    "openpe.solarfin": "openpe.energy.solarfin",
    "openpe.solarlayout": "openpe.energy.solarlayout",
    "openpe.steady": "openpe.analysis.steady",
    "openpe.theme": "openpe.apps.theme",
    "openpe.tolerance": "openpe.analysis.tolerance",
    "openpe.tuning": "openpe.analysis.tuning",
    "openpe.units": "openpe.core.units",
    "openpe.validation": "openpe.verification.validation",
    "openpe.waveforms": "openpe.core.waveforms",
    "openpe.weather": "openpe.energy.weather",
}


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        self._spec = module.__spec__                  # the import machinery overwrites __spec__ with the alias spec; keep the real one
        return module

    def exec_module(self, module):                    # the target module is already executed
        module.__spec__ = self._spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        new = ALIASES.get(fullname)
        if new is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new))


def install():
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())
