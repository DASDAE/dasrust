"""
Options for the boundary chains and CI's shards, and the ledger of
incidental differences.

The chains run 2,000 seeds and `--deep` 100,000, except the spool chains,
which run 1,000 and 2,000 under `--deep`: they cost most of the suite's
time. `--shard K/N` keeps every Nth collected test from the Kth, so the
shards stay even without stored durations. Each test's incidental counts
ride on its report, so they add up across xdist workers; the summary prints
them, and `--ledger PATH` writes them as JSON.

dascore's miniSEED reader writes its keys as dasrust's kernel does, without
the count of samples and with the sample type, the step and its own digest of
the rows after them, so the keys and the ids made of them compare, but in a test
that uses `dascores_keys`; and its index states the key of a miniSEED file's
one patch too (docs/deviations.md). A key it does not find it takes apart to
find a piece that has grown, which it cannot do with one of the kernel's.
"""

import hashlib
import json
from collections import Counter
from dataclasses import replace

import pytest
from dascore.io._index import ingest
from dascore.io.mseed import core as mseed_core
from dascore.io.mseed import utils as mseed_utils

import boundary

# Seed counts per fixture name: (default, --deep).
SEEDS = {"seed": (2_000, 100_000), "spool_seed": (1_000, 2_000)}

DASCORES_KEY = mseed_utils._source_patch_key
ADD_LISTED = mseed_core._add_listed


def _as_the_kernel(group, rows):
    """The key dascore gives a group without its digest and its count of samples,
    then its sample type, its step in nanoseconds and the kernel's digest of its
    rows: their source ids, each with which it is of its source's recordings
    from one start in the file.
    """
    if not group.sample_rate:
        return DASCORES_KEY(group, rows)
    ids = [x.source_id + (f"\0\0{x.repeat}" if x.repeat else "") for x in rows]
    digest = hashlib.blake2b("\0".join(ids).encode(), digest_size=16).hexdigest()
    step = mseed_utils._step_ns(group.sample_rate).limit_denominator(10**8)
    stated = DASCORES_KEY(group, rows).rsplit(":", 2)[0]
    kind = rows[0].sample_type
    return f"{stated}:{kind}@{step.numerator}/{step.denominator}:{digest[:16]}"


def _with_its_key(record, **changes):
    """The index of dascore leaves out the key of a file's one patch, but where it
    is one of `_as_the_kernel`'s.
    """
    if changes == {"source_patch_key": ""} and "@" in record.source_patch_key:
        return record
    return replace(record, **changes)


mseed_utils._source_patch_key = _as_the_kernel
mseed_core._add_listed = lambda groups, keys: None
ingest.replace = _with_its_key


@pytest.fixture
def dascores_keys(monkeypatch):
    """Let dascore's miniSEED reader write the keys it writes."""
    monkeypatch.setattr(mseed_utils, "_source_patch_key", DASCORES_KEY)
    monkeypatch.setattr(mseed_core, "_add_listed", ADD_LISTED)


def pytest_addoption(parser):
    """Add --deep, --ledger and --shard."""
    parser.addoption("--deep", action="store_true", help="run the deep seed counts")
    parser.addoption("--ledger", help="write the incidental counts to this file")
    parser.addoption("--shard", help="run shard K of N, given as K/N")


def pytest_generate_tests(metafunc):
    """Give every test asking for a seed fixture the seeds of this run."""
    deep = metafunc.config.getoption("deep")
    for name, counts in SEEDS.items():
        if name in metafunc.fixturenames:
            metafunc.parametrize(name, range(counts[deep]))


def pytest_collection_modifyitems(config, items):
    """Keep this shard's tests, every Nth from the Kth, in collection order."""
    if shard := config.getoption("shard"):
        index, _, count = shard.partition("/")
        if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
            raise pytest.UsageError(f"--shard takes K/N with 1 <= K <= N, not {shard}")
        index, count = int(index), int(count)
        shards = [items[k::count] for k in range(count)]
        items[:] = shards.pop(index - 1)
        config.hook.pytest_deselected(items=[x for rest in shards for x in rest])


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
        with open(path, "w", encoding="utf-8") as file:
            json.dump({"tests": tests, "counts": dict(sorted(total.items()))}, file)
