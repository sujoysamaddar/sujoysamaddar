"""The installable package: version, bundled data and the examples command."""
import os
import re

import openpe

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_version_and_entry_points():
    toml = open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8").read()
    assert re.search(r'^version = \{ attr = "openpe.__version__" \}', toml, re.M) and re.match(r"\d+\.\d+\.\d+$", openpe.__version__)
    assert 'openpe = "openpe.__main__:main"' in toml and 'openpe-studio = "openpe.apps.gui:main"' in toml
    for pkg in ("ev", "power"):                                        # subpackages are found automatically, not listed by hand
        assert os.path.exists(os.path.join(ROOT, "openpe", pkg, "__init__.py"))
    assert 'packages = ["openpe"]' not in toml


def test_examples_command_and_version(tmp_path, capsys):
    import pytest
    from openpe.__main__ import main
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and openpe.__version__ in capsys.readouterr().out
    dest = tmp_path / "ex"
    assert main(["examples", str(dest)]) == 0
    assert (dest / "circuits" / "buck_current_mode.net").exists() and (dest / "powersystems").is_dir() and (dest / "evstations").is_dir()
    assert not (dest / "examples" / "output").exists()
    assert main(["examples", str(dest)]) == 2                          # refuses a folder that already has files
