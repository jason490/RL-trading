"""Pytest markers for the rewritten test tiers."""


def pytest_configure(config):
    config.addinivalue_line("markers", "unit: fast unit tests for the rewritten platform")
    config.addinivalue_line("markers", "integration: panel, CLI and save/load checks")
    config.addinivalue_line("markers", "legacy: closed-study reproduction tests")
