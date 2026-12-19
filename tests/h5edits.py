"""
Edited copies of the test data's HDF5 files, for the kernels' parity cases:
a copy with an edit applied, edits that set an attribute or replace a
dataset, and a copy cut short.
"""

import shutil

import h5py
from dascore.utils.downloader import fetch


def edited(tmp_path, name, *edits):
    """A copy of a registry file with each `edit(h5)` applied."""
    path = tmp_path / f"edited_{name}"
    shutil.copy(fetch(name), path)
    with h5py.File(path, "a") as h5:
        for edit in edits:
            edit(h5)
    return path


def truncated(tmp_path, name):
    """A copy of a registry file holding only its first half."""
    data = fetch(name).read_bytes()
    path = tmp_path / f"truncated_{name}"
    path.write_bytes(data[: len(data) // 2])
    return path


def set_attr(where, name, value):
    """An edit setting an attribute of the object at `where`."""

    def edit(h5):
        h5[where].attrs[name] = value

    return edit


def del_attr(where, name):
    """An edit deleting an attribute of the object at `where`."""

    def edit(h5):
        del h5[where].attrs[name]

    return edit


def replace(where, value, **kwargs):
    """An edit replacing the dataset at `where`, its attributes kept."""

    def edit(h5):
        attrs = dict(h5[where].attrs)
        del h5[where]
        node = h5.create_dataset(where, data=value, **kwargs)
        for key, item in attrs.items():
            node.attrs[key] = item

    return edit


def rechunk(where, **kwargs):
    """An edit storing the dataset at `where` again, as `kwargs` say."""

    def edit(h5):
        replace(where, h5[where][()], **kwargs)(h5)

    return edit
