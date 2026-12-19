"""
The inventory example's spools, as the inventory tests compare them: its
patch whole, split at an epoch in time (an inventory of two acquisitions
split there, gauge lengths 10 and 20), or split between its two zones, in
memory or as a directory of DASDAE files carrying the inventory under
`.inventory`, each library reading its own copy.
"""

import shutil

import dascore
from dascore.core.inventory_loader import BLESSED_NAME

PIECES = ("pair", "epochs", "zones")


def inventory(kind):
    """The example's inventory; for split epochs, two acquisitions split there."""
    patch, out = dascore.examples.inventory_patch_pair()
    if kind != "epochs":
        return out
    array = out.networks[0].fiber_arrays[0]
    first, middle = array.acquisitions[0], middle_of(patch)
    later = first.new(time_min=middle, gauge_length=20.0)
    split = array.new(acquisitions=(first.new(time_max=middle), later))
    return out.replace(array, split)


def middle_of(patch):
    """The patch's middle sample in time."""
    time = patch.get_coord("time")
    return time.values[len(time) // 2]


def pieces(dc, kind):
    """The patch whole, split at the epoch in time, or between its zones."""
    patch = dc.examples.inventory_patch_pair()[0]
    if kind == "pair":
        return [patch]
    if kind == "epochs":
        middle, step = middle_of(patch), patch.get_coord("time").step
        return [
            patch.select(time=(None, middle - step)),
            patch.select(time=(middle, None)),
        ]
    # the zones meet at acquisition distance 100
    return [patch.select(distance=(None, 99)), patch.select(distance=(100, None))]


def spool(dc, kind, root=None, parts=None):
    """
    The pieces (or `parts` of dascore's, named `kind`) in memory, or, with
    `root` given, a directory of them carrying the kind's inventory.
    """
    if root is None:
        return dc.spool(parts or pieces(dc, kind))
    folder = root / kind
    if not folder.exists():
        folder.mkdir(parents=True)
        for num, piece in enumerate(parts or pieces(dascore, kind)):
            piece.io.write(folder / f"{num}.h5", "DASDAE")
        inventory(kind).io.to_yaml(folder / f"{BLESSED_NAME}.yaml")
    copy = root / f"{kind}_{dc.__name__}"
    if not copy.exists():
        shutil.copytree(folder, copy)
    return dc.spool(copy).update(progress=None)


def seen(out):
    """A spool's length, contents and patches, each read now."""
    return len(out), out.get_contents(), list(out)
