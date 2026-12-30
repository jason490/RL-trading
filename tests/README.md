# Test layout

Default discovery still runs the full suite, including the historical
flat `tests/test_*.py` files.

- `tests/unit/` — platform invariants for the rewrite
- `tests/integration/` — panel, CLI and environment wiring
- `tests/legacy_studies/` — closed-study import shims and catalog checks

Pytest markers: `unit`, `integration`, `legacy`. The rewrite keeps
`unittest discover -s tests` covering every test.
