"""
Boundary tests for subdividing a spool by its inventory (IN-e): selecting
and removing channels along the fiber, a coordinate some patches hold,
`expand_by` and `conform_to_inventory`, each compared with dascore at the
pin on the inventory example's spools (`core.inventory_cases`).
"""

import dascore
import numpy as np
import pytest
from dascore.core.inventory import OpticalPathLabel

from boundary import both
from core.inventory_cases import PIECES, inventory, middle_of, seen, spool

FIBER = {
    "zone": lambda s: s.select(zone="north"),
    "coupling": lambda s: s.select(coupling="trench"),
    "undefined": lambda s: s.select(coupling=None),
    "membership": lambda s: s.select(noisy=True),
    "not_member": lambda s: s.select(noisy=False),
    "numeric": lambda s: s.select(
        **{"optical_components.optical_length": (400.0, 600.0)}
    ),
    "glob": lambda s: s.select(coupling="tren*"),
    "nothing": lambda s: s.select(coupling="cement"),
    "no_op": lambda s: s.select(coupling=...),
    "both": lambda s: s.select(zone="north", coupling="trench"),
    "with_attr": lambda s: s.select(gauge_length=20.0, zone="south"),
    "with_coords": lambda s: s.select(distance=(20, 200), zone="north"),
    "with_windows": lambda s: s.select(
        distance=np.array([[0, 50], [100, 150]]), coupling="trench"
    ),
    "twice": lambda s: s.select(zone="north").select(coupling="trench"),
    "rechunked": lambda s: s.select(coupling="trench").chunk(distance=None),
    "merged_then": lambda s: s.chunk(time=None).select(zone="south"),
    "unselect": lambda s: s.unselect(zone="north"),
    "unselect_with_attr": lambda s: s.unselect(gauge_length=10.0, coupling="trench"),
    "expand": lambda s: s.expand_by("zone"),
    "expand_membership": lambda s: s.expand_by("noisy"),
    "expand_include": lambda s: s.expand_by("zone", include="nor*", exclude="south"),
    "expand_unstamped": lambda s: s.expand_by("zone", stamp=False),
    "expand_nested": lambda s: s.expand_by("zone").expand_by("noisy", stamp=False),
    "expand_selected": lambda s: s.expand_by("zone").select(zone="north"),
    "expand_numeric": lambda s: s.expand_by("optical_components.optical_length"),
    "conform": lambda s: s.conform_to_inventory(on_unresolved="ignore"),
    "conform_enriched": lambda s: s.enrich(coords=False).conform_to_inventory(),
}


class TestAlongTheFiber:
    """Channels selected, removed and expanded by what the fiber states."""

    @pytest.mark.parametrize("name", sorted(FIBER))
    @pytest.mark.parametrize("kind", PIECES)
    def test_memory(self, kind, name):
        """Patches in memory."""
        both(
            lambda dc: seen(
                FIBER[name](spool(dc, kind).attach_inventory(inventory(kind)))
            )
        )

    @pytest.mark.parametrize("name", sorted(FIBER))
    @pytest.mark.parametrize("kind", ["epochs", "zones"])
    def test_directory(self, kind, name, tmp_path_factory):
        """A directory, attached to the inventory it carries."""
        root = tmp_path_factory.getbasetemp() / "inventory_directory"
        both(lambda dc: seen(FIBER[name](spool(dc, kind, root))))

    def test_enriched_pieces(self):
        """The pieces enrich as their own patches would."""

        def run(dc):
            s = spool(dc, "pair").enrich(inventory("pair"))
            return [seen(x) for x in (s.select(zone="north"), s.expand_by("noisy"))]

        both(run)


def _holes(dc):
    """Three patches whose fibers answer differently: two runs, one, none."""
    patch, out = dc.examples.inventory_patch_pair()
    array = out.networks[0].fiber_arrays[0]
    acquisition, path = array.acquisitions[0], array.optical_paths[0]
    holes = tuple(
        OpticalPathLabel(distance_min=lo, distance_max=hi, group="hole", value="a")
        for lo, hi in ((110.0, 150.0), (300.0, 340.0))
    )
    both_paths = out.replace(
        array,
        array.new(
            acquisitions=(acquisition, acquisition.new(location_code="01")),
            optical_paths=(
                path.new(labels=(*path.labels, *holes)),
                path.new(location_code="01", labels=(*path.labels, holes[0])),
            ),
        ),
    )
    patches = [
        patch.update_attrs(tag="split"),
        patch.update_attrs(acquisition_key="DAS.R2D1.01.RAW", tag="solid"),
        patch.update_attrs(acquisition_key="DAS.R2D1..NOPE", tag="unknown"),
    ]
    return dc.spool(patches).attach_inventory(both_paths)


def _mixed_kinds(dc):
    """Two paths, a zone text on one and a number on the other."""
    patch, out = dc.examples.inventory_patch_pair()
    array = out.networks[0].fiber_arrays[0]
    acquisition, path = array.acquisitions[0], array.optical_paths[0]
    label = OpticalPathLabel(
        distance_min=100.0, distance_max=200.0, group="zone", value=1.5
    )
    other = [x for x in path.labels if x.group != "zone"] + [label]
    out = out.replace(
        array,
        array.new(
            acquisitions=(acquisition, acquisition.new(location_code="01")),
            optical_paths=(path, path.new(location_code="01", labels=tuple(other))),
        ),
    )
    second = patch.update_attrs(acquisition_key="DAS.R2D1.01.RAW", tag="second")
    return dc.spool([patch, second]).attach_inventory(out)


class TestPlacements:
    """Rows placed apart keep their own pieces; one placed alike, its own data."""

    @pytest.mark.parametrize(
        "verb",
        [
            lambda s: s.select(hole="a"),
            lambda s: s.unselect(hole="a"),
            lambda s: s.expand_by("hole"),
            lambda s: s.select(zone="north", hole="a"),
        ],
        ids=["select", "unselect", "expand", "and"],
    )
    def test_holes(self, verb):
        """Two runs, one, and an undescribed patch counted once."""
        both(lambda dc: seen(verb(_holes(dc))))

    def test_mixed_kinds(self):
        """A group of text on one path and numbers on another stamps both."""

        def run(dc):
            out = _mixed_kinds(dc).expand_by("zone")
            return seen(out), seen(out.select(zone=1.5)), seen(out.select(zone="north"))

        both(run)

    def test_layouts_alike(self):
        """Rows alike in placement but not in time or data answer alike."""

        def run(dc):
            patch, out = dc.examples.inventory_patch_pair()
            time = patch.get_coord("time")
            span = time.max() - time.min() + time.step
            layouts = [
                patch.new(data=patch.data + k).update_coords(
                    time_min=time.min() + k * span
                )
                for k in range(3)
            ]
            layouts.append(patch.select(distance=(0, 50)))
            layouts.append(patch.convert_units(distance="ft"))
            layouts.append(patch.set_units(distance="ft").update_attrs(tag="feet"))
            s = dc.spool(layouts).attach_inventory(out)
            return [
                seen(x) for x in (s.select(zone="north"), s.unselect(coupling="trench"))
            ]

        both(run)


def _held(dc, root=None):
    """
    A patch holding `y` on its first 50 channels beside one without, its
    values a degree past the inventory's from channel 20.
    """
    patch, out = dc.examples.inventory_patch_pair()
    held = patch.select(distance=(0, 49)).enrich(out, attrs=False, coords=("y",))
    moved = held.get_array("y") + (np.arange(50) >= 20)
    held = held.update_coords(y=("distance", moved)).update_attrs(tag="held")
    parts = [held, patch.update_attrs(tag="bare")]
    if root is None:
        return dc.spool(parts).attach_inventory(out)
    theirs = _held(dascore)
    return spool(dc, "held", root, parts=list(theirs)).attach_inventory(out)


class TestPartlyHeld:
    """A coordinate some patches hold: theirs where held, the fiber's elsewhere."""

    @pytest.mark.parametrize(
        "y", [(40.005, 40.02), (39, 40.02), (41, 42), (None, None), (41.02, 41.03)]
    )
    @pytest.mark.parametrize("where", ["memory", "directory"])
    def test_select(self, where, y, tmp_path_factory):
        """Each patch trimmed by its own values or by the inventory's."""
        root = (
            tmp_path_factory.getbasetemp() / "partly_held"
            if where == "directory"
            else None
        )
        both(lambda dc: seen(_held(dc, root).select(y=y)))

    @pytest.mark.parametrize(
        "y", [(39, 41), [39, 41], slice(39, 41), ("n", "p"), ["n*"], {"n?r*"}]
    )
    def test_held_as_text(self, y):
        """Numbers leave out a patch of text, and ask the fiber of the rest."""

        def run(dc):
            patch, out = dc.examples.inventory_patch_pair()
            size = patch.coords.shape[patch.dims.index("distance")]
            text = patch.update_coords(y=("distance", ["north"] * size))
            s = dc.spool([text.update_attrs(tag="text"), patch])
            return seen(s.attach_inventory(out).select(y=y))

        both(run)

    @pytest.mark.parametrize("y", [[True, False], [False, True]])
    def test_a_mask(self, y):
        """Two bools are a mask of samples, no range, and refused."""

        def run(dc):
            patch, out = dc.examples.inventory_patch_pair()
            size = patch.coords.shape[patch.dims.index("distance")]
            text = patch.update_coords(y=("distance", ["north"] * size))
            return seen(dc.spool([text, patch]).attach_inventory(out).select(y=y))

        assert both(run).error is not None

    def test_after_a_cut(self):
        """A rider a cut left unknown is read before the rows are judged."""
        both(
            lambda dc: seen(
                _held(dc)[::-1].select(distance=(10, 30)).select(y=(41, 42))
            )
        )


def _path_epochs(off_grid=True):
    """The example inventory, its optical path split in the middle."""
    patch, out = dascore.examples.inventory_patch_pair()
    time = patch.get_coord("time")
    when = middle_of(patch) + (time.step / 3 if off_grid else 0)
    array = out.networks[0].fiber_arrays[0]
    path = array.optical_paths[0]
    halves = (path.new(time_max=when), path.new(time_min=when, name="moved"))
    return out.replace(array, array.new(optical_paths=halves)).check()


class TestConform:
    """Patches split at optical-path changes, the undescribed dropped."""

    def test_a_lag_row_beside_a_cut_one(self):
        """A row of lag times, described at the pending instant, stays whole."""

        def run(dc):
            patch = dc.examples.inventory_patch_pair()[0]
            time = patch.get_coord("time")
            lags = patch.update_coords(time=time.values - time.min())
            s = dc.spool([patch, lags]).attach_inventory(_path_epochs())
            s = s.enrich(time=time.min(), attrs=False, coords=False)
            # its contents: extraction refuses the dated row the pending time
            out = s.conform_to_inventory()
            return len(out), out.get_contents()

        both(run)

    @pytest.mark.parametrize(
        "verb",
        [lambda s: s.conform_to_inventory(), lambda s: s.expand_by("zone")],
        ids=["conform", "expand"],
    )
    def test_rows_a_selection_emptied(self, verb):
        """A row a selection left no sample of is not planned, nor kept."""

        def run(dc):
            patch, out = dc.examples.inventory_patch_pair()
            four = patch.select(distance=(0, 4), samples=True)
            four = four.update_coords(distance=np.array([0.0, 1.0, 7.0, 10.0]))
            s = dc.spool(four).attach_inventory(out).select(distance=(2, 3))
            return seen(verb(s))

        both(run)

    @pytest.mark.parametrize("off_grid", [True, False])
    @pytest.mark.parametrize("kind", PIECES)
    def test_split(self, kind, off_grid):
        """A patch spanning a path change becomes two, losing no sample."""

        def run(dc):
            s = spool(dc, kind).attach_inventory(_path_epochs(off_grid))
            out = s.conform_to_inventory()
            return (
                seen(out),
                seen(out.conform_to_inventory()),
                seen(out.chunk(time=None)),
            )

        both(run)

    def test_directory(self, tmp_path_factory):
        """The pieces of a file read back exactly."""
        root = tmp_path_factory.getbasetemp() / "conform_directory"
        both(
            lambda dc: seen(
                spool(dc, "pair", root)
                .attach_inventory(_path_epochs())
                .conform_to_inventory()
            )
        )

    @pytest.mark.parametrize("bound", ["time_min", "time_max"])
    def test_path_lapses(self, bound):
        """A patch reaching outside its path's epochs is undescribed whole."""

        def run(dc):
            patch, out = dc.examples.inventory_patch_pair()
            when = middle_of(patch) + patch.get_coord("time").step / 3
            path = out.networks[0].fiber_arrays[0].optical_paths[0]
            lapsed = out.replace(path, path.new(**{bound: when}))
            s = dc.spool(patch).attach_inventory(lapsed)
            return seen(s.conform_to_inventory(on_unresolved="ignore"))

        both(run)

    @pytest.mark.parametrize("policy", ["raise", "warn", "ignore"])
    def test_undescribed(self, policy, tmp_path_factory):
        """A file the inventory does not describe, named under each policy."""
        root = tmp_path_factory.getbasetemp() / "conform_undescribed"
        patch = dascore.examples.inventory_patch_pair()[0]
        other = patch.update_attrs(acquisition_key="DAS.R2D1..OTHER", tag="other")

        def run(dc):
            s = spool(dc, "pair", root, parts=[patch, other])
            s = s.attach_inventory(_path_epochs())
            return seen(s.conform_to_inventory(on_unresolved=policy))

        both(run)


def _uneven(patch):
    """The patch with every other channel nudged half a step off its grid."""
    distance = np.asarray(patch.get_coord("distance").values, dtype=float)
    return patch.update_coords(distance=distance + (np.arange(len(distance)) % 2) * 0.5)


def _no_map(out):
    """The inventory, its acquisition placing no channel on the path."""
    acquisition = out.networks[0].fiber_arrays[0].acquisitions[0]
    return out.replace(acquisition, acquisition.new(distance_map=None))


SHAPES = {
    "no_map": (
        lambda p: p,
        lambda s, i: s.attach_inventory(_no_map(i)).select(coupling="trench"),
    ),
    # a patch the attrs do not match is not judged, so not refused
    "no_map_unmatched": (
        lambda p: p,
        lambda s, i: s.attach_inventory(_no_map(i)).unselect(
            gauge_length=99.0, coupling="trench"
        ),
    ),
    "no_spacing": (_uneven, lambda s, i: s.select(coupling="trench")),
    "no_spacing_expand": (_uneven, lambda s, i: s.expand_by("zone")),
    "no_axis": (
        lambda p: p.rename_coords(distance="offset"),
        lambda s, i: s.select(zone="north"),
    ),
    "former_name": (
        lambda p: p.rename_coords(distance="instrument_distance"),
        lambda s, i: s.select(zone="north"),
    ),
    "acquisition_change": (
        lambda p: p,
        lambda s, i: s.attach_inventory(inventory("epochs")).conform_to_inventory(
            on_unresolved="ignore"
        ),
    ),
}

MEMORY = {
    "samples": lambda p, i: (p, i, {"coupling": "trench", "samples": True}),
    "through_attrs": lambda p, i: (p, i, {"_attrs": {"coupling": "trench"}}),
    "not_a_length": lambda p, i: (p.set_units(distance="s"), i, {"zone": "north"}),
}

VERBS = {
    "unknown_group": lambda s: s.expand_by("not_a_group"),
    "no_inventory": lambda s: s.remove_inventory().expand_by("zone"),
    "no_inventory_conform": lambda s: s.remove_inventory().conform_to_inventory(),
    "bad_policy": lambda s: s.conform_to_inventory(on_unresolved="drop"),
    "patch_coordinate": lambda s: s.unselect(_coords={"distance": (0, 100)}),
}


def _stamped_key(out):
    """The inventory, a label group named `acquisition_key` on its path."""
    path = out.networks[0].fiber_arrays[0].optical_paths[0]
    label = OpticalPathLabel(
        distance_min=100.0, distance_max=400.0, group="acquisition_key", value="bad"
    )
    return out.replace(path, path.new(labels=(label,)))


class TestRefused:
    """Each refusal, raised as dascore raises it, naming the files it means."""

    @pytest.mark.parametrize("name", sorted(SHAPES))
    def test_files(self, name, tmp_path_factory):
        """A file of the example's patch, reshaped."""
        root = tmp_path_factory.getbasetemp() / "fiber_refused"
        shape, verb = SHAPES[name]
        patch, out = dascore.examples.inventory_patch_pair()
        both(lambda dc: seen(verb(spool(dc, name, root, parts=[shape(patch)]), out)))

    @pytest.mark.parametrize("name", sorted(MEMORY))
    def test_select(self, name):
        """A selection of the example's patch in memory."""

        def run(dc):
            patch, out, query = MEMORY[name](*dc.examples.inventory_patch_pair())
            return seen(dc.spool(patch).attach_inventory(out).select(**query))

        both(run)

    @pytest.mark.parametrize("name", sorted(VERBS))
    def test_verbs(self, name):
        """Another verb on the example's patch in memory."""

        def run(dc):
            patch, out = dc.examples.inventory_patch_pair()
            return seen(VERBS[name](dc.spool(patch).attach_inventory(out)))

        both(run)

    def test_stamp_overwrites(self):
        """A group named as the spool's own bookkeeping is not stamped."""

        def run(dc):
            patch, out = dc.examples.inventory_patch_pair()
            s = dc.spool(patch).attach_inventory(_stamped_key(out))
            return seen(s.expand_by("acquisition_key", stamp=False)), seen(
                s.expand_by("acquisition_key")
            )

        both(run)
