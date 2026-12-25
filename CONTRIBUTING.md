# Contributing to OpenPE

## Set up

```bash
git clone https://github.com/sujoysamaddar/sujoysamaddar && cd sujoysamaddar
pip install -e ".[dev]"
pytest -q -n auto                       # parallel, about 2 minutes on 4 cores (about 6 minutes serial: drop -n); add -x to stop at the first failure
python -m openpe validate               # closed-form checks
sudo apt install ngspice && python -m openpe validate --ngspice    # cross-simulator checks (optional)
```

The browser-editor tests need Node and Playwright (`npm install --no-save playwright && npx playwright install chromium`); the Tk tests need a display (`xvfb-run -a pytest tests/test_gui.py` on Linux).

## What a good change looks like

* **Tests.** New behaviour comes with tests in `tests/`. A model change should come with a check against an independent reference: a closed-form result, a published example, or a second simulator. Prefer adding a case to `openpe/verification/validation.py` or `openpe/verification/crossval.py`.
* **Honest limits.** Say what a model does not cover, in the module docstring and in the documentation page. Do not describe a simplified analysis as the full method.
* **No regressions in results.** Solver changes must leave existing example circuits unchanged unless the change is the point; compare before and after.
* **Licensing.** Write code from specifications and papers. Do not copy vendor model files, manuals' examples that are not freely licensed, or code from other simulators; do not add vendor models to the repository.
* **Style.** Python 3.10+, type-light, docstrings that explain the model. Keep `pyflakes` clean. Circuit element states must be immutable floats; nonlinear elements set `limited` when they limit a Newton step.

## Workflow

1. Open an issue for anything larger than a bug fix.
2. Branch, commit with a clear message, open a pull request. CI runs the test matrix, the browser tests and the validation suites.
3. Update `CHANGELOG.md` and the relevant page in `docs/`.

## Reporting bugs

Include the netlist or script, the OpenPE version (`openpe --version`), what you expected and what happened. A circuit that disagrees with ngspice or a textbook result is the most useful report.
