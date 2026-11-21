"""
Options for the boundary chains, and the ledger of incidental differences.

`--deep` runs 100,000 seeds, not 2,000. Each test's incidental counts ride
on its report, so they add up across xdist workers; the summary prints
them, and `--ledger PATH` writes them as JSON.
"""

import json
from collections import Counter

import pytest

import boundary

SEEDS = 2_000
DEEP_SEEDS = 100_000


def pytest_addoption(parser):
    """Add --deep and --ledger."""
    parser.addoption("--deep", action="store_true", help="run 100k seeded chains")
    parser.addoption("--ledger", help="write the incidental counts to this file")


def pytest_generate_tests(metafunc):
    """Give every test asking for `seed` the seeds of this run."""
    if "seed" in metafunc.fixturenames:
        count = DEEP_SEEDS if metafunc.config.getoption("deep") else SEEDS
        metafunc.parametrize("seed", range(count))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Put the incidental counts a test's call left on its report."""
    report = yield
    if call.when == "call":
        counts = boundary.take_ledger()
        if counts:
            report.user_properties.append(("incidental", dict(counts)))
    return report


def pytest_terminal_summary(terminalreporter, config):
    """Print the incidental counts, and write them where --ledger says."""
    total, tests = Counter(), 0
    for reports in terminalreporter.stats.values():
        for report in reports:
            for name, counts in getattr(report, "user_properties", ()):
                if name == "incidental":
                    total.update(counts)
                    tests += 1
    if total:
        terminalreporter.section("incidental differences")
        terminalreporter.line(f"{tests} tests: {dict(sorted(total.items()))}")
    if path := config.getoption("ledger"):
        with open(path, "w") as file:
            json.dump({"tests": tests, "counts": dict(sorted(total.items()))}, file)
