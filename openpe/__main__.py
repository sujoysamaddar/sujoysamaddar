"""``python -m openpe``  (also works when this file is run directly, e.g. PyCharm: right-click > Run)."""
import os
import sys

if __package__ in (None, ""):
    # Executed as a plain file rather than "python -m openpe": make the package importable so the relative import below works.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import openpe  # noqa: F401
    __package__ = "openpe"

from .cli import main  # noqa: E402,F401

if __name__ == "__main__":
    sys.exit(main())
