"""Session-wide test setup.

Prime every library that does lazy first-call work, before any test runs. Without
this, the FIRST test in the session to enter a wall-clock-budgeted region pays for
scipy's HiGHS backend and torch's first operations, both charged against that
region's budget. Tests that assert on behaviour under a small budget would then fail
or pass depending on which test ran first and on machine load.

This mirrors what `scripts/evaluate.py` does for real runs (see `cgmde/utils/warmup.py`).
"""
import pytest

from cgmde.utils.warmup import warmup


@pytest.fixture(scope="session", autouse=True)
def _warm_backends():
    warmup(device="cpu")
