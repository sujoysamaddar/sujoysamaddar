"""Locations of the package and of the bundled example data (installed package or source checkout)."""
import os

PACKAGE = os.path.dirname(os.path.abspath(__file__))


def data_root():
    """Folder holding ``circuits/``, ``powersystems/``, ``evstations/`` and ``examples/``: ``openpe/data`` in an installed package,
    the repository root in a source checkout."""
    for root in (os.path.join(PACKAGE, "data"), os.path.dirname(PACKAGE)):
        if os.path.isdir(os.path.join(root, "circuits")):
            return root
    return os.path.dirname(PACKAGE)
