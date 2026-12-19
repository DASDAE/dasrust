"""Regenerate the small, original HDF5 layout and read fixture."""

from pathlib import Path

import h5py
import numpy as np


def main():
    """Store the same integer grid in three layouts, plus boundary cases."""
    path = Path(__file__).with_suffix(".h5")
    creation = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    creation.set_sizes(4, 8)
    creation.set_obj_track_times(False)
    access = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    access.set_libver_bounds(h5py.h5f.LIBVER_V110, h5py.h5f.LIBVER_LATEST)
    identifier = h5py.h5f.create(
        bytes(path), h5py.h5f.ACC_TRUNC, fcpl=creation, fapl=access
    )
    grid = np.arange(20, dtype="<i2").reshape(4, 5)
    with h5py.File(identifier) as file:
        group_properties = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
        group_properties.set_obj_track_times(False)
        cases = h5py.Group(h5py.h5g.create(file.id, b"cases", gcpl=group_properties))
        file.create_dataset("contiguous", data=grid.astype(">i2"), track_times=False)
        file.create_dataset("rows", data=grid, chunks=(2, 5), track_times=False)
        file.create_dataset(
            "filtered", data=grid, chunks=(2, 3), compression="gzip", track_times=False
        )
        partial = file.create_dataset(
            "partial", shape=(4, 5), dtype="<i2", chunks=(2, 3), track_times=False
        )
        partial[:, :3] = grid[:, :3]
        extensible = cases.create_dataset(
            "extensible",
            shape=(4, 5),
            maxshape=(None, 5),
            dtype="<i2",
            chunks=(2, 3),
            track_times=False,
        )
        extensible[:, :3] = grid[:, :3]
        cases.create_dataset("scalar", data=np.array(7, dtype="<i2"), track_times=False)
        cases.create_dataset(
            "labels", data=np.array([b"ab", b"cd"], dtype="S2"), track_times=False
        )
        cases.create_dataset("unwritten", shape=(4, 5), dtype="<i2", track_times=False)
        sparse = file.create_dataset(
            "sparse",
            shape=(1_000_000, 5),
            maxshape=(None, 5),
            chunks=(2, 3),
            dtype="<i2",
            compression="gzip",
            track_times=False,
        )
        sparse[4:6, :3] = np.array([[20, 21, 22], [25, 26, 27]], dtype="<i2")
        packed_type = h5py.h5t.STD_I32LE.copy()
        packed_type.set_precision(16)
        packed_type.set_offset(8)
        properties = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        properties.set_obj_track_times(False)
        packed = h5py.h5d.create(
            cases.id,
            b"packed",
            packed_type,
            h5py.h5s.create_simple((4,)),
            dcpl=properties,
        )
        packed.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([1, -2, 7, 23], dtype="<i4"))
        h5py.Dataset(packed).attrs["plain_attr"] = np.array(7, dtype="<i2")
        attribute = h5py.h5a.create(
            packed, b"packed_attr", packed_type, h5py.h5s.create(h5py.h5s.SCALAR)
        )
        attribute.write(np.array(7, dtype="<i4"))


if __name__ == "__main__":
    main()
