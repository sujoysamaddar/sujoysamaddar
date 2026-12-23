# Security policy

OpenPE is a desktop and command-line simulation tool; it runs the files you give it. Points worth knowing:

* **Behavioural expressions** in netlists are parsed into a restricted syntax tree (arithmetic, a fixed function list); no Python beyond that can run.
* **Python scripts** (examples, `PythonBlock` controllers, `.fmu` binaries and generated-C controllers you compile) run with your privileges. Treat them like any other code you download.
* **FMU import** loads a native library from the archive. Only open FMUs from sources you trust. Archive members with absolute or parent-directory paths are rejected.
* **The local editor server** binds to 127.0.0.1 only.

To report a vulnerability, open a private security advisory on the GitHub repository or contact the maintainer; please do not file public issues for exploitable problems.
