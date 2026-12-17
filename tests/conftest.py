"""Shared test fixtures.

Determinism rule for the project: every stochastic function accepts an injected
`random.Random`, so tests seed it explicitly rather than relying on global state.
"""

import random

import pytest


def pytest_addoption(parser):
    """Add --tier so the integration tests can run against a real architecture
    tier instead of the default tiny CPU-fast smoke config. (pytest requires
    addoption to live in the test-root conftest; the fixtures that consume it
    are in tests/integration/conftest.py.)"""
    parser.addoption(
        "--tier",
        action="store",
        default=None,
        choices=("low", "medium", "high"),
        help="Architecture tier for integration tests (default: tiny smoke config).",
    )


@pytest.fixture
def rng() -> random.Random:
    """A seeded RNG for deterministic tests of stochastic code."""
    return random.Random(1234)


@pytest.fixture(autouse=True)
def dutch(monkeypatch):
    """Every test runs with the Dutch profile active (the CLIs re-select it via
    --lang, default "nl"), and never inherits $KBLM_LANG/$KBLM_UI from
    the shell that runs pytest."""
    from keyboard_lm import language

    monkeypatch.delenv(language.ENV_VAR, raising=False)
    monkeypatch.delenv("KBLM_UI", raising=False)
    previous = language._active
    lang = language.use("nl")
    yield lang
    language._active = previous


@pytest.fixture
def polish():
    """Switch the active language to the Polish profile for one test."""
    from keyboard_lm import language

    return language.use("pl")
