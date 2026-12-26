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
the count of samples and with the sample type, the step and a digest of the
rows after them, so the keys and the ids made of them compare, but in a test
that uses `dascores_keys`; and its index states the key of a miniSEED file's
one patch too (docs/deviations.md).
"""

import hashlib
import json
from collections import Counter
from dataclasses import replace
from fractions import Fraction

import pytest
from dascore.io._index import catalog, indexer, ingest
from dascore.io.mseed import core as mseed
from dascore.io.mseed import utils as mseed_utils

import boundary

# Seed counts per fixture name: (default, --deep).
SEEDS = {"seed": (2_000, 100_000), "spool_seed": (1_000, 2_000)}

DASCORES_KEY = mseed._source_patch_key
GROUPS = mseed._group_segments
RECORDS = ingest.summaries_to_records


def _with_rows(segments, *args):
    """The groups of dascore, each with its first row's sample type, a digest
    of its rows' source ids, and how many before it in the file have its key.
    """
    segments = list(segments)
    place = {id(segment): k for k, segment in enumerate(segments)}
    groups, seen = GROUPS(segments, *args), Counter()
    for group, rows in sorted(groups, key=lambda x: place[id(x[1][0])]):
        ids = "\0".join(row.source_id for row in rows).encode()
        digest = hashlib.blake2b(ids, digest_size=16).hexdigest()[:16]
        for name, value in (("kind", rows[0].sample_type), ("rows", digest)):
            object.__setattr__(group, name, value)
        object.__setattr__(group, "copy", 0)
        key = _as_the_kernel(group)
        object.__setattr__(group, "copy", seen[key])
        seen[key] += 1
    return groups


def _as_the_kernel(group):
    """The key dascore gives a group without its count of samples, its sample
    type, its step in nanoseconds and the digest of its rows.
    """
    if not group.sample_rate:
        return DASCORES_KEY(group)
    step = 10**9 / Fraction(str(group.sample_rate))
    step = step.limit_denominator(10**8)
    uncounted, _, _ = DASCORES_KEY(group).rpartition(":")
    key = f"{uncounted}:{group.kind}"
    copy = f"#{group.copy}" if group.copy else ""
    return f"{key}@{step.numerator}/{step.denominator}:{group.rows}{copy}"


def _with_keys(summaries, *args, **kwargs):
    """The records dascore makes, a miniSEED file's one patch with its key."""
    keys = {str(x.source_path): x.source_patch_key for x in summaries}
    alone = iter(keys.values())
    for record in RECORDS(summaries, *args, **kwargs):
        key = next(alone)
        if record.source_format == "MSEED" and len(record.patches) == 1:
            patch = replace(record.patches[0], source_patch_key=key)
            record = replace(record, patches=(patch,))
        yield record


for module in (mseed, mseed_utils):
    module._source_patch_key = _as_the_kernel
    module._group_segments = _with_rows
for module in (ingest, indexer, catalog):
    module.summaries_to_records = lambda *a, **k: list(_with_keys(*a, **k))


@pytest.fixture
def dascores_keys(monkeypatch):
    """Let dascore's miniSEED reader write the keys it writes."""
    for module in (mseed, mseed_utils):
        monkeypatch.setattr(module, "_source_patch_key", DASCORES_KEY)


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
