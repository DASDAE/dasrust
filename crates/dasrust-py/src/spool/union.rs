//! `+` and `==`. A union holds its parts' rows in one relation and loads
//! each through the part it came from; a part whose view a table transfer
//! would lose (a selection log, a sort, an order its index does not keep)
//! enters as a plan of its presented rows. Equality compares the
//! presented rows with provenance left out, then what each row loads,
//! reading no file (`Spool._loads`).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dasrust_core::catalog::residual::Residuals;
use dasrust_core::catalog::view::{Memory, Spec, View};
use dasrust_core::index::union::{Origin, Part, path_of, union};
use dasrust_core::path::posix;
use dasrust_core::plan::derived::{SCHEME, identity};
use dasrust_core::relation::coords::{CoordCol, Family};
use dasrust_core::relation::{AttrValues, Relation};
use pyo3::PyTraverseError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyDict, PyList, PyTuple};

use super::{Source, State, state};
use crate::errors::Raised;
use crate::py::{kwarg, none};
use dasrust_core::coords::lattice::precision;

/// A union's parts, and where each of its rows loads from.
#[pyclass(frozen, module = "dasrust._engine")]
pub struct Union {
    /// Each part's state and the rows it loads, by position.
    pub parts: Vec<(Py<State>, Arc<Relation>)>,
    /// Each union row's part and position there, by the row's id less one.
    pub origins: Vec<Origin>,
    /// The `snap_coords` arguments each row's patch is snapped with as it
    /// loads, `(coords, kwargs)`.
    pub snap: Option<Py<PyTuple>>,
    /// Whether the union is one spool's rows restated as they load
    /// (`_materialize_lossy`), which keeps that spool's path.
    pub restated: bool,
    /// The stamp columns presented when the operands were combined.
    pub presented: Vec<String>,
    /// The decode each file the union's parts read is read under, by path,
    /// as its spools held them when combined (`hold_decodes`); none for one
    /// spool's rows restated, a plan in dascore.
    pub decodes: Py<PyDict>,
}

#[pymethods]
impl Union {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        for (part, _) in &self.parts {
            visit.call(part)?;
        }
        visit.call(&self.snap)?;
        visit.call(&self.decodes)
    }
}

/// A fresh plan token: sixteen hex digits, never repeated in a process.
pub fn token() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let count = NEXT.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let seed =
        nanos ^ (u64::from(std::process::id()) << 32) ^ count.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    dasrust_core::values::ids::digest(&[&seed.to_le_bytes()])[..16].to_string()
}

/// One part as a union takes it: its rows there, the rows it loads, the
/// folder its paths are under, and the decode each file it reads is read
/// under.
type Taken<'py> = (Relation, Arc<Relation>, Option<String>, Bound<'py, PyDict>);

/// One part's rows as the union takes them.
fn part_of<'py>(py: Python<'py>, s: &Bound<'py, State>) -> PyResult<Taken<'py>> {
    let state = s.get();
    state.check(py)?;
    // a view, or a spool baked into one, moves the rows its frame presents
    let lossy = state.engine(py, |v| v.lossy())?;
    let rel = match state.is_view() || lossy {
        false => state.engine(py, |v| v.realized())?,
        true => state.framed_rows(py)?,
    };
    if lossy {
        // the dimensions its selections trim, which its rows' definitions
        // no longer describe (`_trimmed_dims`)
        let dims = state.residuals(py)?.trimmed_by(&rel);
        let cands = state.engine(py, |v| v.ordered())?;
        let restated = identity(
            &rel,
            &cands,
            &dims,
            &token(),
            &Default::default(),
            &Default::default(),
        );
        return Ok((restated, rel, None, PyDict::new(py)));
    }
    // a table moves in its sources' order
    let rows = Arc::new(rel.take(&rel.in_source_order()));
    let root = root_of(state);
    let held = decodes(py, state, &rows, root.as_deref())?;
    Ok(((*rows).clone(), rows, root, held))
}

/// The folder a state's relative paths are under, as `as_posix()` spells
/// it; none for a spool of one file, which states the path it was given.
fn root_of(s: &State) -> Option<String> {
    match &s.source {
        Source::Directory(dir) if dir.file.is_none() => Some(posix(&dir.root)),
        _ => None,
    }
}

/// The decode (snap, max_shift) each file a part's rows read is read
/// under, by path, as dascore's union holds them (`hold_decodes`): a file
/// spool's as it was opened, a directory's its index's for each format, a
/// union's those it held. A part entering as a plan holds none.
fn decodes<'py>(
    py: Python<'py>,
    s: &State,
    rows: &Relation,
    root: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match &s.source {
        Source::Directory(dir) if dir.file.is_some() => {
            let resolver = s.resolver(py, dir)?;
            for path in resolver.getattr("_snaps")?.try_iter()? {
                let path = path?;
                out.set_item(&path, resolver.call_method1("decode", (&path,))?)?;
            }
        }
        Source::Directory(dir) => {
            let part = Part { rel: rows, root };
            let r = &rows.rows;
            let sources = (0..rows.len())
                .map(|i| {
                    (
                        path_of(&part, i),
                        r.source_format.value(i),
                        r.source_version.value(i),
                    )
                })
                .collect::<Vec<_>>();
            let found = python!(py, "dasrust._borrowed", "directory_decodes")?
                .call1((s.resolver(py, dir)?, sources))?;
            out.update(found.cast::<PyDict>()?.as_mapping())?;
        }
        Source::Union(u) => out.update(u.decodes.bind(py).as_mapping())?,
        Source::Live(_) | Source::Plan(_) => {}
    }
    Ok(out)
}

/// The spools as one, in a single union; spools reading one file under
/// two decodes are refused, as a union reads each file one way.
pub fn union_of<'py>(
    cls: &Bound<'py, PyAny>,
    spools: &[Bound<'py, PyAny>],
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let held = python!(py, "dasrust._borrowed", "FileResolver")?.call0()?;
    let mut parts = vec![];
    for x in spools {
        let s = state(&super::labels::cut(x)?)?;
        let (rel, rows, root, decodes) = part_of(py, &s)?;
        held.call_method1("hold_decodes", (decodes,))?;
        parts.push((s.unbind(), rel, rows, root));
    }
    let taken: Vec<Part<'_>> = parts
        .iter()
        .map(|(_, rel, _, root)| Part {
            rel,
            root: root.as_deref(),
        })
        .collect();
    let mut host = super::host::PyHost::new(py, 0.0);
    let (rel, origins) = union(&taken, &mut host).raised(py)?;
    let parts = parts.into_iter().map(|(s, _, rows, _)| (s, rows)).collect();
    // as held: the first spelling of each file's snap
    let decodes = PyDict::new(py);
    for path in held.getattr("_snaps")?.try_iter()? {
        let path = path?;
        decodes.set_item(&path, held.call_method1("decode", (&path,))?)?;
    }
    let out = of_parts(cls, rel, parts, origins, None, false, decodes)?;
    let on = super::backend::of_union(spools)?;
    out.setattr(pyo3::intern!(py, "_backend"), on)?;
    super::inventory::combined(spools, &out)?;
    Ok(out)
}

/// A union of these parts, holding `rel` (`union`'s) with each row's origin.
pub fn of_parts<'py>(
    cls: &Bound<'py, PyAny>,
    rel: Relation,
    parts: Vec<(Py<State>, Arc<Relation>)>,
    origins: Vec<Origin>,
    snap: Option<Py<PyTuple>>,
    restated: bool,
    decodes: Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = cls.py();
    let presented = match restated {
        true => vec![],
        false => presented(py, &parts)?,
    };
    let source = Union {
        parts,
        origins,
        snap,
        restated,
        presented,
        decodes: decodes.unbind(),
    };
    let view = View::new(Arc::new(Memory::of(rel)), Spec::default());
    let state = State::new(
        view,
        Source::Union(super::Held::new(py, source)?),
        Residuals::default(),
    );
    let out = python!(py, "builtins", "object")?.call_method1("__new__", (cls,))?;
    out.setattr(pyo3::intern!(py, "_state"), Bound::new(py, state)?)?;
    Ok(out)
}

/// A union's stamp types depend on whole operand catalogs, except that a
/// lossy operand enters as a new catalog of its presented rows and stamps.
fn presented(py: Python<'_>, parts: &[(Py<State>, Arc<Relation>)]) -> PyResult<Vec<String>> {
    let shown: Vec<_> = parts
        .iter()
        .map(|(p, _)| {
            let lossy = p.get().engine(py, |v| v.lossy())?;
            let own = match lossy {
                true => p.get().stamped(py),
                false => p.get().presented(py),
            };
            Ok((own, lossy))
        })
        .collect::<PyResult<_>>()?;
    if shown.iter().all(|(own, _)| own.is_empty()) {
        return Ok(vec![]);
    }
    let catalogs: Vec<HashSet<Arc<str>>> = parts
        .iter()
        .zip(&shown)
        .map(|((p, rows), (_, lossy))| {
            Ok(match lossy {
                true => rows
                    .attrs
                    .iter()
                    .filter(|a| rows.frames_attr(&a.name))
                    .map(|a| a.name.clone())
                    .collect(),
                false => p
                    .get()
                    .engine(py, |v| v.base.meta())?
                    .attrs
                    .into_iter()
                    .map(|a| a.name)
                    .collect(),
            })
        })
        .collect::<PyResult<_>>()?;
    let mut out = vec![];
    for name in shown.iter().flat_map(|(own, _)| own) {
        let kept = shown
            .iter()
            .zip(&catalogs)
            .all(|((own, _), attrs)| own.contains(name) || !attrs.contains(name.as_str()));
        if !out.contains(name) && kept {
            out.push(name.clone());
        }
    }
    Ok(out)
}

/// Combine two spools into one containing the patches of both.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#__add__>.
#[pyfunction]
pub fn spool_add<'py>(
    spool: &Bound<'py, PyAny>,
    other: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let cls = python!(py, "dasrust.core.spool", "Spool")?;
    if !other.is_instance(cls)? {
        return Ok(py.NotImplemented().into_bound(py));
    }
    union_of(cls, &[spool.clone(), other.clone()])
}

/// The columns equality leaves out: identity, provenance and sizes.
const NOT_COMPARED: [&str; 7] = [
    "source_path",
    "origin_id",
    "data_id",
    "source_patch_key",
    "source_format",
    "source_version",
    "data_size",
];

/// What a spool's equality compares (dascore's `_eq_state`): its presented
/// rows, with the hive pairs and each coordinate's dims beside them, and
/// identity and provenance left out, columns sorted; and its rows.
fn eq_state<'py>(spool: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, Arc<Relation>)> {
    let py = spool.py();
    let s = state(spool)?;
    // shallow: columns are added to it, none written in place
    let deep = [("deep", false)].into_py_dict(py)?;
    let frame = s.get().frame(py)?.call_method("copy", (), Some(&deep))?;
    let rel = s.get().engine(py, |v| v.realized())?;
    let r = &rel.rows;
    let paths: Vec<Option<String>> = (0..rel.len())
        .map(|i| {
            rel.side
                .get(r.patch_row.value(i))
                .path_attrs
                .map(|x| x.to_string())
        })
        .collect();
    frame.set_item("_path_attrs", objects(py, paths)?)?;
    let mut names: Vec<Arc<str>> = rel
        .coords
        .iter()
        .filter(|c| (0..rel.len()).any(|i| c.held(i)))
        .map(|c| c.name.clone())
        .collect();
    names.sort();
    names.dedup();
    for name in names {
        let dims: Vec<Option<String>> = (0..rel.len())
            .map(|i| {
                use arrow_array::Array;
                rel.coords_named(&name)
                    .find(|c| c.held(i))
                    .and_then(|c| c.dims.is_valid(i).then(|| c.dims.value(i).to_string()))
            })
            .collect();
        frame.set_item(format!("_{name}_dims"), objects(py, dims)?)?;
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("columns", PyList::new(py, NOT_COMPARED)?)?;
    kwargs.set_item("errors", "ignore")?;
    let out = frame.call_method("drop", (), Some(&kwargs))?;
    let columns = out.getattr("columns")?;
    let sorted = python!(py, "builtins", "sorted")?.call1((columns,))?;
    Ok((out.get_item(sorted)?, rel))
}

/// Whether two spools' rows (`eq_state`) state the same (`_same_rows`): a
/// float coordinate's ends match within twice the float allowance, as a
/// looked-up value matches a grid label, and less than half a step, since
/// a row restates the labels it keeps from its ends and step, where a
/// patch cut from a longer grid counts them from its parent's start.
fn same_rows<'py>(
    py: Python<'py>,
    frames: [&Bound<'py, PyAny>; 2],
    rels: [&Relation; 2],
) -> PyResult<bool> {
    let columns = |f: &Bound<'py, PyAny>| -> PyResult<Vec<String>> {
        f.getattr("columns")?.call_method0("tolist")?.extract()
    };
    let (names, other) = (columns(frames[0])?, columns(frames[1])?);
    if names != other || frames[0].len()? != frames[1].len()? {
        return Ok(false);
    }
    let np = crate::convert::numpy(py)?;
    // the rows stating each coordinate's ends as floats, in both spools; a
    // coordinate holding other kinds in some patches holds them as objects
    let mut floats: Vec<(String, Bound<'py, PyAny>)> = vec![];
    for name in names.iter().filter_map(|x| x.strip_suffix("_step")) {
        let ends = [format!("{name}_min"), format!("{name}_max")];
        if !ends.iter().all(|x| names.contains(x)) {
            continue;
        }
        let mut held = np.call_method1("ones", (frames[0].len()?, "bool"))?;
        for f in frames {
            for end in &ends {
                held = held.bitand(float_cells(py, &f.get_item(end)?)?)?;
            }
        }
        floats.push((name.to_string(), held));
    }
    // the frames with those cells blanked; a column blanked whole goes, so
    // its dtype (float32 or float64) is not compared either
    let without = |f: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let (mut whole, blanked) = (vec![], PyDict::new(py));
        for (name, held) in &floats {
            for end in ["min", "max"] {
                let column = format!("{name}_{end}");
                if held.call_method0("all")?.is_truthy()? {
                    whole.push(column);
                } else {
                    let cells = f.get_item(&column)?.call_method1("mask", (held,))?;
                    blanked.set_item(column, cells)?;
                }
            }
        }
        f.call_method("drop", (), Some(&kwarg(py, "columns", whole)?))?
            .call_method("assign", (), Some(&blanked))
    };
    if !without(frames[0])?
        .call_method1("equals", (without(frames[1])?,))?
        .is_truthy()?
    {
        return Ok(false);
    }
    for (name, held) in &floats {
        let mask: Vec<bool> = held.call_method0("tolist")?.extract()?;
        let rows: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
        let values = |f: &Bound<'py, PyAny>, column: String| -> PyResult<Vec<f64>> {
            let cells = f.get_item(column)?.call_method1("__getitem__", (held,))?;
            cells
                .call_method("to_numpy", (), Some(&kwarg(py, "dtype", "float64")?))?
                .call_method0("tolist")?
                .extract()
        };
        let [these, those] = frames.map(|f| {
            Ok::<_, PyErr>([
                values(f, format!("{name}_min"))?,
                values(f, format!("{name}_max"))?,
            ])
        });
        let (these, those) = (these?, those?);
        let steps = values(frames[0], format!("{name}_step"))?;
        let [one, two] = rels.map(|r| narrow(r, name));
        for (k, &r) in rows.iter().enumerate() {
            let step = steps[k].abs();
            let ends = [these[0][k], these[1][k], those[0][k], those[1][k]];
            // numpy's max: a NaN end leaves only equal ends matching
            let biggest = match ends.iter().any(|x| x.is_nan()) {
                true => f64::NAN,
                false => ends.iter().map(|x| x.abs()).fold(0.0, f64::max),
            };
            let narrow =
                one.get(r).copied().unwrap_or(false) || two.get(r).copied().unwrap_or(false);
            let slack = 2.0 * precision(step, narrow, biggest, 0.0);
            for (a, b) in [(these[0][k], those[0][k]), (these[1][k], those[1][k])] {
                let same = a == b || (a.is_nan() && b.is_nan());
                // never half a step apart, as on a grid at its dtype's precision
                let apart = (a - b).abs();
                let half = matches!(
                    apart.partial_cmp(&(step / 2.0)),
                    Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
                );
                let near = apart <= slack && !half;
                if !(same || near) {
                    return Ok(false);
                }
            }
        }
    }
    Ok(!other_labels(rels))
}

/// Whether a row's labels of text have another id in the second relation,
/// which their ends may not tell (`_other_labels`).
fn other_labels([one, two]: [&Relation; 2]) -> bool {
    let id = |rel: &Relation, name: &str, i: usize| {
        let held = |c: &CoordCol| *c.name == *name && c.held(i) && c.family == Family::Str;
        let id = rel.identity(rel.coords.iter().position(held)?, i)?;
        id.starts_with("fp:").then_some(id)
    };
    let text = |c: &&CoordCol| c.family == Family::Str;
    one.coords.iter().filter(text).any(|c| {
        (0..one.len()).any(|i| {
            let ids = (id(one, &c.name, i), id(two, &c.name, i));
            matches!(ids, (Some(a), Some(b)) if a != b)
        })
    })
}

/// Which cells of a column hold floats, NaN included (`_floats`).
fn float_cells<'py>(py: Python<'py>, column: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let np = crate::convert::numpy(py)?;
    let n = column.len()?;
    let kind: String = column.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind == "f" {
        return np.call_method1("ones", (n, "bool"));
    }
    if kind != "O" {
        return np.call_method1("zeros", (n, "bool"));
    }
    let kinds = PyTuple::new(
        py,
        [python!(py, "builtins", "float")?, &np.getattr("floating")?],
    )?;
    let cells: Vec<bool> = column
        .call_method0("tolist")?
        .try_iter()?
        .map(|x| x?.is_instance(kinds.as_any()))
        .collect::<PyResult<_>>()?;
    np.call_method1("array", (cells, "bool"))
}

/// Which rows of a relation store a name's labels as float32 (`_narrow`).
fn narrow(rel: &Relation, name: &str) -> Vec<bool> {
    use arrow_array::Array;
    (0..rel.len())
        .map(|i| {
            rel.coords_named(name)
                .find(|c| c.held(i))
                .is_some_and(|c| c.dtype.is_valid(i) && c.dtype.value(i) == "float32")
        })
        .collect()
}

/// Row `i`'s data id, where it states one: a plan output, or a row a trim
/// made it untrue for, states none.
pub(super) fn data_id(rel: &Relation, i: usize) -> Option<&str> {
    stored_id(rel, i).filter(|_| !rel.rows.forgot.value(i))
}

/// Row `i`'s data id as its index holds it, a trimmed row's its source's.
pub(super) fn stored_id(rel: &Relation, i: usize) -> Option<&str> {
    use arrow_array::Array;
    let ids = rel.attrs_named("data_id").find_map(|a| match &a.values {
        AttrValues::Str(v) => Some(v),
        _ => None,
    })?;
    (ids.is_valid(i) && !ids.value(i).is_empty()).then(|| ids.value(i))
}

/// What a spool row loads, told without reading a file (`_Loads`).
#[derive(Clone)]
enum Loads<'py> {
    /// A patch in memory, or a stored array by its id; either may be
    /// unknown.
    Held {
        patch: Option<Bound<'py, PyAny>>,
        id: Option<String>,
    },
    /// What a selection or plan does to the rows it loads from.
    Done {
        recipe: Bound<'py, PyAny>,
        sources: Vec<Loads<'py>>,
    },
}

impl<'py> Loads<'py> {
    /// A patch: itself in memory, or its id while its values are unread.
    fn of(patch: &Bound<'py, PyAny>) -> PyResult<Loads<'py>> {
        let lazy = python!(patch.py(), "dasrust._borrowed", "_is_lazy")?
            .call1((patch.getattr("_data")?,))?
            .is_truthy()?;
        let id: String = patch.getattr("attrs")?.getattr("data_id")?.extract()?;
        Ok(Loads::Held {
            patch: (!lazy).then(|| patch.clone()),
            id: (!id.is_empty()).then_some(id),
        })
    }

    fn id(id: Option<&str>) -> Loads<'py> {
        Loads::Held {
            patch: None,
            id: id.map(String::from),
        }
    }

    /// Whether everything the row loads is already in memory.
    fn in_memory(&self) -> bool {
        match self {
            Loads::Held { patch, .. } => patch.is_some(),
            Loads::Done { sources, .. } => sources.iter().all(Loads::in_memory),
        }
    }
}

/// What row `i` of a state's presented rows loads (`_LoadsReader.row`):
/// a live patch, a file's id or the window of it a trim keeps, a plan's
/// members and what it does to them. `whole` says that nothing is selected
/// from the row besides, so a chunk of files has the id of its layout.
fn row_loads<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
    whole: bool,
) -> PyResult<Loads<'py>> {
    let stated = data_id(rel, i);
    let selected = |source: Loads<'py>| -> PyResult<Loads<'py>> {
        if stated.is_some() {
            return Ok(source);
        }
        let recipe = PyDict::new(py);
        recipe.set_item("mode", "select")?;
        Ok(Loads::Done {
            recipe: recipe.into_any(),
            sources: vec![source],
        })
    };
    match &s.source {
        Source::Live(live) => match live.patches.get(rel.rows.source_path.value(i)) {
            Some(patch) => selected(Loads::of(patch.bind(py))?),
            None => selected(Loads::id(stated)),
        },
        Source::Directory(_) => {
            if stated.is_some() {
                return Ok(Loads::id(stated));
            }
            let base = stored_id(rel, i);
            if let (Some(base), Some(window)) = (base, window(s.residuals(py)?, rel, i)) {
                let (windows, extent): (Vec<_>, Vec<_>) = window.into_iter().unzip();
                let id = python!(py, "dascore.extensions", "window_data_id")?
                    .call1((base, windows, extent))?;
                return Ok(Loads::id(Some(&id.extract::<String>()?)));
            }
            selected(Loads::id(base))
        }
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            if whole && let Some(id) = super::chunk::layout_id(py, planned, output)? {
                return Ok(Loads::id(Some(&id)));
            }
            plan_loads(py, planned, output)
        }
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            let part = part.get();
            // a part entering as a plan of its rows loads them as they are
            let presented = match part.engine(py, |v| v.lossy())? {
                true => &part.engine(py, |v| v.realized())?,
                false => rows,
            };
            let whole = whole && part.residuals(py)?.is_empty();
            let source = row_loads(py, part, presented, origin.row, whole)?;
            // what a snap does as the row loads
            if let Some(snap) = &u.snap {
                let recipe = PyDict::new(py);
                recipe.set_item("mode", "identity")?;
                recipe.set_item("snap", snap.bind(py))?;
                return Ok(Loads::Done {
                    recipe: recipe.into_any(),
                    sources: vec![source],
                });
            }
            // a plan's output says itself what it loads
            match rel.rows.source_path.value(i).starts_with(SCHEME) {
                true => Ok(source),
                false => selected(source),
            }
        }
    }
}

/// The samples a trimmed file row keeps of its stored array, where loading
/// names it by them: not where a selection names a coordinate beside its
/// dimensions (`_window_ids`).
fn window(
    taken: &Residuals,
    rel: &Relation,
    i: usize,
) -> Option<dasrust_core::catalog::replay::Window> {
    let dims: HashSet<&str> = rel.rows.dims.value(i).split(',').collect();
    if taken.names().any(|n| !dims.contains(n)) {
        return None;
    }
    dasrust_core::catalog::replay::stored_window(rel, i)
}

/// What a plan's output loads: its members, put together as planned.
fn plan_loads<'py>(
    py: Python<'py>,
    planned: &super::chunk::Planned,
    output: usize,
) -> PyResult<Loads<'py>> {
    let plan = &planned.plan;
    let parent = planned.parent.get();
    let whole = planned.outer.is_empty() && (plan.raw || parent.residuals(py)?.is_empty());
    let sources = plan.members[output]
        .iter()
        .map(|m| row_loads(py, parent, &plan.rows, m.row, whole))
        .collect::<PyResult<Vec<_>>>()?;
    let recipe = PyDict::new(py);
    let mode = match plan.mode {
        dasrust_core::plan::output::Mode::Chunk => "chunk",
        dasrust_core::plan::output::Mode::Concat => "concatenate",
    };
    recipe.set_item("mode", mode)?;
    recipe.set_item("dim", &plan.dim)?;
    let taken = parent.residuals(py)?;
    let mut trims: Vec<String> = taken.trimmed_by(&plan.rows).into_iter().collect();
    trims.sort();
    recipe.set_item("trim_dims", trims)?;
    recipe.set_item("count", plan.count)?;
    recipe.set_item("conflict", format!("{:?}", plan.conflict))?;
    recipe.set_item("merge", planned.merge_py(py)?)?;
    Ok(Loads::Done {
        recipe: recipe.into_any(),
        sources,
    })
}

/// Whether two rows load the same data, told from what they load from
/// (`_compare`): None where that cannot tell.
fn compare(py: Python<'_>, one: &Loads<'_>, two: &Loads<'_>) -> PyResult<Option<bool>> {
    use Loads::*;
    Ok(match (one, two) {
        (
            Done {
                recipe: a,
                sources: x,
            },
            Done {
                recipe: b,
                sources: y,
            },
        ) => {
            let check = python!(py, "dasrust._borrowed", "deep_equality_check")?;
            if x.len() != y.len() || !check.call1((a, b))?.is_truthy()? {
                return Ok(match one.in_memory() && two.in_memory() {
                    true => None,
                    false => Some(false),
                });
            }
            let mut out = Some(true);
            for (p, q) in x.iter().zip(y) {
                match compare(py, p, q)? {
                    Some(false) => return Ok(Some(false)),
                    None => out = None,
                    Some(true) => {}
                }
            }
            out
        }
        (Done { .. }, _) | (_, Done { .. }) => None,
        (Held { patch: Some(a), .. }, Held { patch: Some(b), .. }) => Some(a.is(b) || a.eq(b)?),
        (Held { id: Some(a), .. }, Held { id: Some(b), .. }) => Some(a == b),
        _ => None,
    })
}

/// Whether two rows with equal metadata load the same data: what they load
/// from where that tells, else, in memory, the patches they load; files
/// are known only once read (`_same_loads`).
fn same_loads<'py>(
    py: Python<'py>,
    sides: [(&State, &Relation, usize); 2],
    loads: [&Loads<'py>; 2],
) -> PyResult<bool> {
    if let Some(same) = compare(py, loads[0], loads[1])? {
        return Ok(same);
    }
    let mut loaded = vec![];
    for ((s, rel, i), l) in sides.into_iter().zip(loads) {
        loaded.push(match l {
            Loads::Done { .. } if l.in_memory() => {
                Loads::of(&super::load::presented(py, s, rel, i)?)?
            }
            other => other.clone(),
        });
    }
    Ok(compare(py, &loaded[0], &loaded[1])? != Some(false))
}

/// Python values as an object array.
fn objects<'py>(py: Python<'py>, values: Vec<Option<String>>) -> PyResult<Bound<'py, PyAny>> {
    let list = PyList::new(py, values)?;
    python!(py, "pandas", "Series")?.call((list,), Some(&kwarg(py, "dtype", "object")?))
}

/// Equality check which ignores the state of lazy realization.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#__eq__>.
#[pyfunction]
pub fn spool_eq<'py>(spool: &Bound<'py, PyAny>, other: &Bound<'py, PyAny>) -> PyResult<bool> {
    let py = spool.py();
    if spool.is(other) {
        return Ok(true);
    }
    let check = python!(py, "dasrust._borrowed", "deep_equality_check")?;
    let on = pyo3::intern!(py, "_backend");
    // a spool's default, lazy[dasrust], and none compare as one
    let default = python!(py, "dasrust.core.spool", "Spool")?.getattr(on)?;
    let backend = |s: &Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let b = s.getattr(on)?;
        Ok(if b.eq(&default)? { none(py) } else { b })
    };
    let ours = other.is_instance(python!(py, "dasrust.core.spool", "Spool")?)?;
    if ours && backend(spool)?.ne(backend(other)?)? {
        return Ok(false);
    }
    if ours && !super::inventory::same(spool, other)? {
        return Ok(false);
    }
    if !ours {
        let mine = spool.getattr("__dict__")?;
        let theirs = other
            .getattr_opt("__dict__")?
            .unwrap_or_else(|| PyDict::new(py).into_any());
        return check.call1((mine, theirs))?.is_truthy();
    }
    // a range a cut left unknown compares as it loads
    let (spool, other) = (
        &spool.call_method0("load_coords")?,
        &other.call_method0("load_coords")?,
    );
    let (a, mine) = eq_state(spool)?;
    let (b, theirs) = eq_state(other)?;
    if !same_rows(py, [&a, &b], [&mine, &theirs])? {
        return Ok(false);
    }
    // then what each row loads
    let (s, t) = (state(spool)?, state(other)?);
    for i in 0..mine.len() {
        let one = row_loads(py, s.get(), &mine, i, s.get().residuals(py)?.is_empty())?;
        let two = row_loads(py, t.get(), &theirs, i, t.get().residuals(py)?.is_empty())?;
        let sides = [(s.get(), &*mine, i), (t.get(), &*theirs, i)];
        if !same_loads(py, sides, [&one, &two])? {
            return Ok(false);
        }
    }
    Ok(true)
}
