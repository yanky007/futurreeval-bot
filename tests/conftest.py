import pytest

from bot.features import DEFAULTS


@pytest.fixture(autouse=True)
def _switches_off(monkeypatch):
    """Every post-Release-1 switch starts off, so each test states the switches it relies on."""
    for name in DEFAULTS:
        monkeypatch.setenv(name, "false")
