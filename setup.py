"""Build hook: copy the example circuits, power systems, charging stations and scripts into the package (openpe/data) so that a wheel is self-contained."""
import os
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py

DATA = ("circuits", "powersystems", "evstations", "examples")


class BuildWithData(build_py):
    def run(self):
        super().run()
        here = os.path.dirname(os.path.abspath(__file__))
        for name in DATA:
            src = os.path.join(here, name)
            if os.path.isdir(src):
                dst = os.path.join(self.build_lib, "openpe", "data", name)
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "output", "*.pyc"))


setup(cmdclass={"build_py": BuildWithData})
