"""Entry point for the frozen (PyInstaller) build: double-click starts the browser editor, command-line arguments behave like `openpe`."""
import sys

from openpe.__main__ import main

if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(main(args if args else ["editor"]))
