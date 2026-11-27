"""
Boundary tests for a spool's inventory (IN-c): attaching, enriching and
removing one, and the enrichment pending through every view and applied to
each patch handed out, each compared with dascore at the pin on the
inventory example's patch whole, split at an epoch, split between its two
zones, and as a directory carrying its inventory under `.inventory`.
"""

import inspect
import pickle
import shutil

import dascore
import numpy as np
import pytest
from dascore.constants import enrich_attrs_description
from dascore.core.inventory_loader import BLESSED_NAME

import daso3
from boundary import both

PIECES = ("pair", "epochs", "zones")


def _inventory(kind):
    """The example's inventory; for split epochs, two acquisitions split there."""
    patch, inventory = dascore.examples.inventory_patch_pair()
    if kind != "epochs":
        return inventory
    array = inventory.networks[0].fiber_arrays[0]
    first, middle = array.acquisitions[0], _middle(patch)
    later = first.new(time_min=middle, gauge_length=20.0)
    split = array.new(acquisitions=(first.new(time_max=middle), later))
    return inventory.replace(array, split)


def _middle(patch):
    time = patch.get_coord("time")
    return time.values[len(time) // 2]


def _pieces(dc, kind):
    """The patch whole, split at the epoch in time, or between its zones."""
    patch = dc.examples.inventory_patch_pair()[0]
    if kind == "pair":
        return [patch]
    if kind == "epochs":
        middle, step = _middle(patch), patch.get_coord("time").step
        return [
            patch.select(time=(None, middle - step)),
            patch.select(time=(middle, None)),
        ]
    # the zones meet at acquisition distance 100
    return [patch.select(distance=(None, 99)), patch.select(distance=(100, None))]


def _spool(dc, kind, root=None):
    """The pieces in memory, or (`root` given) a directory carrying the inventory."""
    if root is None:
        return dc.spool(_pieces(dc, kind))
    folder = root / kind
    if not folder.exists():
        folder.mkdir(parents=True)
        for num, piece in enumerate(_pieces(dascore, kind)):
            piece.io.write(folder / f"{num}.h5", "DASDAE")
        _inventory(kind).io.to_yaml(folder / f"{BLESSED_NAME}.yaml")
    copy = root / f"{kind}_{dc.__name__}"
    if not copy.exists():
        shutil.copytree(folder, copy)
    return dc.spool(copy).update(progress=None)


def _seen(spool):
    """A spool's length, contents and patches, each read now."""
    return len(spool), spool.get_contents(), list(spool)


VIEWS = {
    "attached": lambda s, i: s.attach_inventory(i),
    "enriched": lambda s, i: s.enrich(i),
    "named": lambda s, i: s.enrich(i, attrs=("gauge_length",), coords=("zone",)),
    "no_coords": lambda s, i: s.attach_inventory(i).enrich(coords=False),
    "re_enriched": lambda s, i: s.enrich(i, coords=False).enrich(),
    "re_attached": lambda s, i: s.enrich(i).attach_inventory(i),
    "removed": lambda s, i: s.enrich(i).remove_inventory(),
    "selected": lambda s, i: s.enrich(i).select(distance=(50, 150)),
    "sorted": lambda s, i: s.enrich(i).sort("time"),
    "sliced": lambda s, i: s.enrich(i)[::-1],
    "chunked": lambda s, i: s.enrich(i).chunk(time=None),
    "rechunked": lambda s, i: s.enrich(i).chunk(time=2),
    "cut": lambda s, i: s.enrich(i).cut(distance=np.array([[50, 150], [0, 10]])),
    "split": lambda s, i: list(s.enrich(i).split(size=1)),
    "union": lambda s, i: s.enrich(i) + s.select(time=...),
    "pickled": lambda s, i: pickle.loads(pickle.dumps(s.enrich(i))),
    "loaded": lambda s, i: s.enrich(i).load(),
    "loaded_then_enriched": lambda s, i: s.attach_inventory(i).load().enrich(),
    "indexed": lambda s, i: s.enrich(i)[-1],
}


def _outcome(out):
    if isinstance(out, list):
        return [_seen(x) for x in out]
    return out if isinstance(out, dascore.Patch) else _seen(out)


class TestEnrich:
    """Enrichment pending through each view, applied to each patch handed out."""

    @pytest.mark.parametrize("name", sorted(VIEWS))
    @pytest.mark.parametrize("kind", PIECES)
    def test_memory(self, kind, name):
        """Patches in memory."""
        both(lambda dc: _outcome(VIEWS[name](_spool(dc, kind), _inventory(kind))))

    @pytest.mark.parametrize("name", sorted(VIEWS))
    @pytest.mark.parametrize("kind", ["epochs", "zones"])
    def test_directory(self, kind, name, tmp_path_factory):
        """DASDAE files indexed by each library, the inventory beside them."""
        root = tmp_path_factory.getbasetemp() / "inventory_directory"
        both(lambda dc: _outcome(VIEWS[name](_spool(dc, kind, root), _inventory(kind))))

    def test_carried_by_the_directory(self, tmp_path_factory):
        """A directory's own inventory is attached when it opens, and read there."""
        root = tmp_path_factory.getbasetemp() / "inventory_directory"

        def run(dc):
            spool = _spool(dc, "epochs", root)
            removed = spool.remove_inventory()
            return _seen(spool.enrich()), _seen(removed.update(progress=None))

        both(run)

    def test_lazy_patches_stay_unread(self, tmp_path_factory):
        """Enrichment is metadata only: a directory's patches stay unread."""
        root = tmp_path_factory.getbasetemp() / "inventory_directory"
        spool = _spool(daso3, "zones", root).enrich()
        before = _reads()
        patch = spool[0]
        assert _reads() == before
        assert str(patch.backend) == "lazy[daso3]"
        assert "zone" in patch.coords.coord_map
        np.asarray(patch.data)
        assert _reads() != before


def _reads():
    """The engine's counts of stored members read and of windows decoded."""
    return daso3._engine.lazy_reads(), daso3._engine.native_counts()[1]


def _mixed(dc):
    """A spool of a patch the inventory describes and one it does not."""
    patch = dc.examples.inventory_patch_pair()[0]
    stranger = patch.update_attrs(acquisition_key="XX.R2D1..RAW")
    return dc.spool([patch, stranger, dc.get_example_patch("random_das")])


class TestUnresolved:
    """A patch the inventory does not describe, under each policy."""

    @pytest.mark.parametrize("policy", ["warn", "ignore", "raise"])
    def test_policy(self, policy):
        """Warned of once per spool, passed silently, or refused."""

        def run(dc):
            spool = _mixed(dc).enrich(_inventory("pair"), on_unresolved=policy)
            return list(spool), list(spool), spool.select(time=...)[1]

        both(run)

    def test_once_per_spool(self):
        """Each spool says so once; a view after the warning stays quiet."""

        def run(dc):
            spool = _mixed(dc).enrich(_inventory("pair"))
            first = list(spool)
            return first, list(spool.sort("time")), list(spool.enrich())

        both(run)

    def test_iteration_ends_at_a_refusal(self):
        """A patch refused ends the iteration, as a generator's error does."""

        def run(dc):
            spool = _mixed(dc).enrich(_inventory("pair"), on_unresolved="raise")
            patches = iter(spool)
            out = [next(patches)]
            try:
                next(patches)
            except dascore.exceptions.UnresolvedPatchError as error:
                out.append(error)
            return out, list(patches)

        both(run)

    def test_a_file_update_says_it_again(self, tmp_path_factory):
        """A file's update is a new spool of it; a directory's, a view."""
        path = tmp_path_factory.getbasetemp() / "inventory_stranger.h5"
        if not path.exists():
            _mixed(dascore)[1].io.write(path, "DASDAE")

        def run(dc):
            spool = dc.spool(path).enrich(_inventory("pair"))
            return list(spool), list(spool.update())

        both(run)

    def test_straddling(self):
        """A patch across an epoch raises under any policy: it needs splitting."""

        def run(dc):
            spool = _spool(dc, "pair").enrich(
                _inventory("epochs"), on_unresolved="ignore"
            )
            return spool[0]

        both(run)


REFUSED = {
    "not_an_inventory": lambda s, i: s.attach_inventory(42),
    "no_path": lambda s, i: s.attach_inventory("nowhere.yaml"),
    "no_directory": lambda s, i: s.attach_inventory(),
    "none_to_enrich": lambda s, i: s.enrich(),
    "bad_policy": lambda s, i: s.enrich(i, on_unresolved="nope"),
    "attrs_none": lambda s, i: s.enrich(i, attrs=None),
    "bad_conflict": lambda s, i: s.enrich(i, conflict="nope"),
    "bad_key": lambda s, i: s.enrich(i, acquisition_key="broken"),
    "two_inventories": lambda s, i: (
        s.attach_inventory(i) + s.enrich(_inventory("epochs"))
    ),
    "two_enrichments": lambda s, i: s.enrich(i) + s.enrich(i, coords=False),
    "to_xarray": lambda s, i: s.enrich(i).io.to_xarray(),
}


class TestCarried:
    """What a spool's inventory is part of: equality, refusals, conversion."""

    @pytest.mark.parametrize("name", sorted(REFUSED))
    def test_refused(self, name):
        """Each refusal, raised as dascore raises it."""
        both(lambda dc: REFUSED[name](_spool(dc, "pair"), _inventory("pair")))

    def test_equality(self):
        """An attachment and its enrichment are part of what the spool is."""

        def run(dc):
            plain, inventory = _spool(dc, "zones"), _inventory("zones")
            attached = plain.attach_inventory(inventory)
            spools = [
                plain,
                attached,
                plain.attach_inventory(_inventory("epochs")),
                attached.enrich(),
                attached.enrich(coords=False),
                attached.enrich(on_unresolved="raise"),
            ]
            return [[x == y for y in spools] for x in spools]

        both(run)

    def test_empty_enriched_to_xarray(self):
        """Nothing to convert is an empty tree, enrichment or not."""
        both(lambda dc: len(dc.spool([]).enrich(_inventory("pair")).io.to_xarray()))


class TestShown:
    """`enrich` shows dascore's signature and the options' shared descriptions."""

    def test_signature(self):
        """daso3's verb takes dascore's arguments, annotations and all."""
        theirs = inspect.signature(dascore.Spool.enrich)
        assert inspect.signature(daso3.Spool.enrich) == theirs
        spool = daso3.get_example_spool()
        assert inspect.signature(spool.enrich) == inspect.signature(
            dascore.get_example_spool().enrich
        )

    def test_docstring(self):
        """The class, the verb and the bound method show one docstring."""
        doc = daso3.Spool.enrich.__doc__
        assert " ".join(enrich_attrs_description.split()) in " ".join(doc.split())
        assert vars(daso3.Spool)["enrich"].__doc__ == doc
        assert daso3.get_example_spool().enrich.__doc__ == doc
