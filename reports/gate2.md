# Gate 2 run report

2026-12-20, uncommitted Step 2 workspace, development build 0.1.0.dev0.
Editable .venv, CPython 3.14.0, macOS arm64 CPU, PF 1.8.0 on the [Gate 1 lock](../requirements-macos-arm64-py314.lock).
Static import contract in [test_imports.py](../tests/test_imports.py), no data fixture or random seed.

```sh
.venv/bin/python -m pytest -q tests/test_imports.py --junitxml=reports/gate2.xml
```

The sandbox attempt aborted during native import before producing results. The approved rerun outside the sandbox passed all six checks in 6.78 seconds with no skips or scope deviations.

| Case | Owner | Result | Observation | Evidence |
|---|---|---|---|---|
| T-PKG-2 data | Gate 2 | Pass | 6 identical exports | [JUnit](gate2.xml) |
| T-PKG-2 losses | Gate 2 | Pass | 7 identical exports | [JUnit](gate2.xml) |
| T-PKG-2 metrics | Gate 2 | Pass | 5 identical exports | [JUnit](gate2.xml) |
| T-PKG-2 models.nn | Gate 2 | Pass | 5 identical exports including MultiEmbedding | [JUnit](gate2.xml) |
| T-PKG-3 forward | Gate 2 | Pass | Isolated interpreter exited successfully | [JUnit](gate2.xml) |
| T-PKG-3 reverse | Gate 2 | Pass | Isolated interpreter exited successfully | [JUnit](gate2.xml) |
