# Gate 1 run report

Development build 0.1.0.dev0, pre-commit workspace. macOS 26.6.2 arm64, CPU, CPython 3.14.0, seed 42. Execution timestamps are in the JUnit files. Both pip checks passed. The replay also verified every pin in [the lock](../requirements-macos-arm64-py314.lock).

Initial editable installation and clean wheel replay used the [README setup](../README.md). Both ran tests/test_environment.py. The initial run used pytest -q --tb=short --disable-warnings. The replay used isolated Python mode with TM_VERIFY_LOCK set. PyTorch required execution outside the sandbox. Each run produced 14 warnings, including Lightning fixture advisories and an MLflow SQLAlchemy deprecation.

| Case | Installation | Result | Observation | Evidence |
|---|---|---|---|---|
| T-PKG-1 | initial | Pass | Imports and dependency consistency passed. | [JUnit](gate1-initial.xml) |
| T-SAVE-4 | initial | Pass | One TFT step, exact weights, reconstructed index and matching predictions. | [JUnit](gate1-initial.xml) |
| T-TUNE-1 | initial | Pass | Trial pruned at epoch 0 with validation loss 2.56. | [JUnit](gate1-initial.xml) |
| T-TRACK-1 | initial | Pass | Read fixture_mae 1.25 from a finished SQLite-backed run. | [JUnit](gate1-initial.xml) |
| T-PKG-1 | replay | Pass | Imports and dependency consistency passed. | [JUnit](gate1-replay.xml) |
| T-SAVE-4 | replay | Pass | One TFT step, exact weights, reconstructed index and matching predictions. | [JUnit](gate1-replay.xml) |
| T-TUNE-1 | replay | Pass | Trial pruned at epoch 0 with validation loss 2.56. | [JUnit](gate1-replay.xml) |
| T-TRACK-1 | replay | Pass | Read fixture_mae 1.25 from a finished SQLite-backed run. | [JUnit](gate1-replay.xml) |

## Source fingerprints (SHA-256)

- `tests/test_environment.py` — `6248d6d285cb79c1c3bd7f07173e62ba933ecba7d56399ccb4a0ca4116376157`
- `pyproject.toml` — `6815165c9d78ed206f2a68f12bcf79228abee20fcab6c58a2ae82c0d71e1deaa`
- `requirements-macos-arm64-py314.lock` — `724dad896c68d8c81548961f4cca3e3c31a405b822ae825a6157982914c2e6cb`
- `tm_predictor/__init__.py` — `404521bfcfe96e5d412adb71b1057f474ca892727d2de10ac5e854be0e9bc87d`
