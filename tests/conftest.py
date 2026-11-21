"""Options for the boundary chains: `--deep` runs 100,000 seeds, not 2,000."""

SEEDS = 2_000
DEEP_SEEDS = 100_000


def pytest_addoption(parser):
    """Add --deep."""
    parser.addoption("--deep", action="store_true", help="run 100k seeded chains")


def pytest_generate_tests(metafunc):
    """Give every test asking for `seed` the seeds of this run."""
    if "seed" in metafunc.fixturenames:
        count = DEEP_SEEDS if metafunc.config.getoption("deep") else SEEDS
        metafunc.parametrize("seed", range(count))
