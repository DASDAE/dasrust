"""
Seed the fuzz corpora with the files the tests write.

Run the IO tests keeping their files, then sort them by the format dascore
detects into ``fuzz/corpus/<target>``:

    pytest tests/io --basetemp=BASE -o tmp_path_retention_policy=all
    python fuzz/seed.py BASE

Copies of the test data's registry files, edited or not, are left out: the
corpora hold only what the tests make.
"""

import hashlib
import struct
import sys
from pathlib import Path

import dascore as dc
from dascore.utils.downloader import fetcher

# the largest input the fuzzers take
MAX_BYTES = 1 << 18
HDF5 = b"\x89HDF\r\n\x1a\n"
TARGETS = {
    "dasarrow": "arrow",
    "dasdae": "dasdae",
    "prodml": "prodml",
    "prodml_flat": "prodml",
    "febus": "febus",
    "febus_bsl_h5": "febus",
    "febus_mtx_h5": "febus",
    "febus_t1": "febus",
    "terra15": "terra15",
    "optodas": "optodas",
    "silixa_h5": "silixa",
    "apsensing": "ap_sensing",
    "neubrexdas": "neubrex",
    "neubrexrfs": "neubrex",
    "gdr_das": "gdr",
    "odh4": "odh4",
    "nokiaofdrh5": "nokia",
    "h5simple": "h5simple",
    "dashdf5": "dashdf5",
    "sac": "sac",
    "mseed": "mseed",
    "tdms": "tdms",
    "segy": "segy",
}


def digest(data):
    """A file's name in the corpora."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def registry(sizes):
    """The digests of the registry's cached files of the sizes given."""
    found = set()
    for path in Path(fetcher.path).rglob("*"):
        if path.is_file() and path.stat().st_size in sizes:
            found.add(digest(path.read_bytes()))
    return found


def targets(path, data):
    """The corpora a file seeds."""
    out = {"detect", "read_bytes"}
    out.add("h5_tree" if data.startswith(HDF5) else "binary")
    try:
        name = dc.get_format(path)[0].lower()
    except Exception:
        return out
    if name in TARGETS:
        out.add(TARGETS[name])
    return out


def tdms(big, decimated, int16, segments):
    """
    A small iDAS TDMS file, as the tests write none: the properties the
    reader parses, three channels of eight samples a segment.
    """
    order = ">" if big else "<"

    def text(s):
        return struct.pack(f"{order}i", len(s)) + s.encode()

    def prop(name, kind, fmt, *value):
        return text(name) + struct.pack(f"{order}i{fmt}", kind, *value)

    # seconds since 1904 and their 2^-64ths, which swap places big-endian
    stamp = (3_000_000_000, 0) if big else (0, 3_000_000_000)
    props = [
        prop("Fibre Length Multiplier", 0x0A, "d", 1.0),
        prop("StartPosition[m]", 0x0A, "d", 0.0),
        prop("SpatialResolution[m]", 0x0A, "d", 1.0),
        prop("MeasureLength[m]", 0x03, "i", 3),
        prop("SamplingFrequency[Hz]", 0x0A, "d", 100.0),
        prop("GPSTimeStamp", 0x44, "qQ" if big else "Qq", *stamp),
        prop("SystemInfomation.OS.HostName", 0x20, "") + text("host"),
    ]
    channels, samples = 3, 8
    kind, item = (0x02, "h") if int16 else (0x09, "f")
    meta = struct.pack(f"{order}i", channels + 2) + text("/")
    meta += struct.pack(f"{order}Ii", 0xFFFFFFFF, len(props)) + b"".join(props)
    meta += text("/'Measurement'") + struct.pack(f"{order}Ii", 0xFFFFFFFF, 0)
    for c in range(channels):
        meta += text(f"/'Measurement'/'{c}'")
        meta += struct.pack(f"{order}iiiQi", 20, kind, 1, samples, 0)
    count = channels * samples
    raw = struct.pack(f"{order}{count}{item}", *range(count))
    # metadata, a new object list, raw data, interleaved unless decimated
    toc = 0b1110 | (0 if decimated else 1 << 5) | (0x40 if big else 0)
    lead = b"TDSm" + struct.pack("<i", toc)
    lead += struct.pack(f"{order}iQQ", 4713, len(meta) + len(raw), len(meta))
    return (lead + meta + raw) * segments


def written(base):
    """The files the tests wrote, none of them registry files."""
    files = [
        p
        for p in Path(base).rglob("*")
        if p.is_file()
        and p.stat().st_size <= MAX_BYTES
        and not p.name.startswith(("edited_", "truncated_"))
    ]
    real = registry({p.stat().st_size for p in files})
    found = {}
    for path in sorted(files):
        data = path.read_bytes()
        found.setdefault(digest(data), path)
    return {k: v for k, v in found.items() if k not in real}


def main(base, corpus):
    """Write each seed to the corpora it seeds."""
    made = [tdms(*(n >> b & 1 for b in range(3)), 1 + (n & 1)) for n in range(8)]
    seeds = [
        (p.read_bytes(), targets(p, p.read_bytes())) for p in written(base).values()
    ]
    seeds += [(data, {"tdms", "binary", "detect", "read_bytes"}) for data in made]
    for data, names in seeds:
        for name in names:
            (corpus / name).mkdir(parents=True, exist_ok=True)
            (corpus / name / digest(data)).write_bytes(data)


if __name__ == "__main__":
    main(sys.argv[1], Path(__file__).parent / "corpus")
