"""
The reader ledger's data, under spools.DATA: 400 DASDAE files the writer
makes, 50 SAC files obspy writes (the test data hold none), and each
native format's registry files, hard linked into a directory per format
and library.
"""

import os
import shutil
from pathlib import Path

from spools import DATA, LIBRARIES, linked, made

# Each native format's registry files, as its tests read them; the large gzip
# PRODML file stands alone.
REGISTRY = {
    "PRODML": (
        "prodml_2.0.h5",
        "prodml_2.1.h5",
        "iDAS005_hdf5_example.626.h5",
        "prodml_fbe_1.h5",
        "prodml_flat_1.h5",
    ),
    "PRODML gzip": ("opta_sense_quantx_v2.h5",),
    "Febus": (
        "febus_1.h5",
        "febus_2.h5",
        "valencia_febus_example.h5",
        "febus_dts.h5",
        "febus_dts_single_reading.h5",
        "febusg1_C2_2026-06-03T17.18.13+0200.bsl.h5",
        "febus-g1-spectra_C2_2026-06-03T17.28.13+0200.mtx.h5",
    ),
    "Terra15": (
        "terra15_das_1_trimmed.hdf5",
        "terra15_das_unfinished.hdf5",
        "terra15_v5_test_file.hdf5",
        "terra15_v6_test_file.hdf5",
    ),
    "OptoDAS": ("opto_das_1.hdf5", "decimated_optodas.hdf5", "opto_das_v7_1.hdf5"),
    "Silixa": ("silixa_h5_1.hdf5", "silixa_h5_ingv_1.h5", "silixa_h5_idas2_1.h5"),
    "TDMS": ("iDAS005_tdms_example.626.tdms", "sample_tdms_file_v4713.tdms"),
    "SEG-Y": ("conoco_segy_1.sgy", "small_channel_patch.sgy"),
    "AP Sensing": ("ap_sensing_1.hdf5",),
    "Neubrex DAS": ("neubrex_das_1.h5",),
    "Neubrex RFS": ("neubrex_dss_forge.h5", "neubrex_dts_forge.h5"),
    "GDR": ("gdr_1.h5",),
    "ODH4": ("optasense_odh4_1.h5",),
    "Nokia H5": ("nokia_ofdr_downsampled_1.h5",),
    "H5Simple": ("h5_simple_1.h5", "h5_simple_2.h5"),
    "DASHDF5": ("PoroTomo_iDAS_1.h5",),
}
# Registry files a read refuses on purpose, as dascore's benchmark leaves
# them out: a Febus A1 file holding only power spectral density.
UNREADABLE = frozenset({"febus_2.h5"})
DASDAE_COUNT, DASDAE_SHAPE = 400, (50, 2000)
SAC_COUNT, SAC_SAMPLES = 50, 60_000


def dasdae() -> dict[str, Path]:
    """400 files of one station, 50 by 2000 float64, end to end in time."""
    import dascore  # noqa: PLC0415 (made only when a row asks)

    root = DATA / "dasdae400"
    if not made("dasdae400").exists():
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        base = dascore.get_example_patch("random_das", shape=DASDAE_SHAPE)
        base = base.update_attrs(history=[])
        time = base.get_coord("time")
        span = time.step * DASDAE_SHAPE[1]
        for i in range(DASDAE_COUNT):
            patch = base.update_coords(time_min=time.min() + i * span)
            dascore.write(patch, root / f"f_{i:05d}.h5", "DASDAE")
        made("dasdae400").touch()
    return {"dascore": root, "dasrust": linked(root, "dasdae400-dasrust")}


def sac() -> dict[str, Path]:
    """50 one-trace files of one station's channels, 60,000 samples each."""
    import numpy as np  # noqa: PLC0415 (made only when a row asks)
    import obspy  # noqa: PLC0415

    root = DATA / "sac50"
    if not made("sac50").exists():
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        data = np.sin(np.arange(SAC_SAMPLES, dtype=np.float32) / 50)
        for i in range(SAC_COUNT):
            header = {
                "network": "XX",
                "station": "S01",
                "channel": f"H{i:02d}",
                "sampling_rate": 1000.0,
                "starttime": obspy.UTCDateTime(2024, 1, 1),
            }
            trace = obspy.Trace(data, header=header)
            trace.write(str(root / f"s_{i:03d}.sac"), format="SAC")
        made("sac50").touch()
    return {"dascore": root, "dasrust": linked(root, "sac50-dasrust")}


def prodml_chunked() -> dict[str, Path]:
    """194 small acquisitions with sixty uncompressed chunks of time labels."""
    import dascore  # noqa: PLC0415
    import h5py  # noqa: PLC0415

    key = "prodml-chunked194"
    root = DATA / key
    if not made(key).exists():
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        base = dascore.get_example_patch(shape=(2, 60_000))
        time = base.get_coord("time")
        encoding = {"time": {"chunksizes": (1000,)}}
        for i in range(194):
            path = root / f"f_{i:03d}.h5"
            patch = base.update_coords(time_min=time.min() + i * time.step * 60_000)
            dascore.write(patch, path, "PRODML", file_version="2.1", encoding=encoding)
            with h5py.File(path, "a") as h5:
                h5["Acquisition"].attrs["schemaVersion"] = "2.0"
        made(key).touch()
    return {"dascore": root, "dasrust": linked(root, key + "-dasrust")}


def registry(name: str) -> dict[str, Path]:
    """A directory of the format's registry files, per library, unindexed."""
    from dascore.utils.downloader import fetch  # noqa: PLC0415

    key = "formats-" + name.replace(" ", "-")
    out = {lib: DATA / key / lib for lib in LIBRARIES}
    if not made(key).exists():
        shutil.rmtree(DATA / key, ignore_errors=True)
        for folder in out.values():
            folder.mkdir(parents=True)
            for file in REGISTRY[name]:
                os.link(fetch(file), folder / file)
        made(key).touch()
    return out


def mixed() -> dict[str, Path]:
    """Every native format's readable registry files and 50 DASDAE files, per
    library.
    """
    key = "formats-mixed"
    out = {lib: DATA / key / lib for lib in LIBRARIES}
    if not made(key).exists():
        shutil.rmtree(DATA / key, ignore_errors=True)
        # a registry folder holds an index once its spool fill row has run
        paths = [x for n in REGISTRY for x in files(registry(n)["dascore"])]
        paths = [x for x in paths if x.name not in UNREADABLE]
        paths += sorted(dasdae()["dascore"].glob("f_*.h5"))[:50]
        for folder in out.values():
            folder.mkdir(parents=True)
            for path in paths:
                os.link(path, folder / path.name)
        made(key).touch()
    return out


def files(folder: Path) -> list[Path]:
    """The data files of a directory, in name order."""
    return sorted(x for x in folder.iterdir() if not x.name.startswith("."))
