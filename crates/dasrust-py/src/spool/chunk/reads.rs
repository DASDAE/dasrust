//! Coordinates a plan reads from its rows' sources where the index holds
//! only their ends, as dascore's planning reads them, and the warning
//! that it did.

use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use dasrust_core::assemble::frames::Sources;
use dasrust_core::coords::Coord;
use dasrust_core::error::{Error, Result as CoreResult};
use dasrust_core::manager::CoordManager;
use dasrust_core::plan::output::Mode;
use dasrust_core::relation::Relation;
use dasrust_core::relation::defs::Bound as End;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::assembly::output_coord;
use super::{Over, Planned, Source, State, residuals};
use crate::errors::host;

/// The coordinates a plan reads from the sources of the rows a spool
/// presents (`Spool._read_coord`): the names read, and the files the plan
/// says they were read from.
pub struct Reads<'a, 'py> {
    py: Python<'py>,
    s: &'a State,
    names: BTreeSet<String>,
    files: Files,
}

/// Files, each by its directory and its path there.
type Files = HashSet<(PathBuf, String)>;

impl Sources for Reads<'_, '_> {
    type Error = Error;

    fn coords(
        &mut self,
        rel: &Relation,
        i: usize,
        name: &str,
        told: bool,
    ) -> CoreResult<Option<Arc<CoordManager>>> {
        self.names.insert(name.to_string());
        if told {
            files_read(self.py, (self.s, rel, i), name, false, &mut self.files).map_err(host)?;
        }
        let read = read_coords(self.py, self.s, rel, i, name, false);
        read.and_then(managed).map_err(host)
    }

    fn at_hand(&mut self, rel: &Relation, i: usize) -> CoreResult<Option<Arc<CoordManager>>> {
        if opens(self.s, rel, i) {
            return Ok(None);
        }
        let read = read_coords(self.py, self.s, rel, i, "", true);
        match read.and_then(managed) {
            Err(e) if e.is_instance_of::<PyException>(self.py) => Ok(None),
            read => read.map_err(host),
        }
    }

    fn cut_before(&self, rel: &Relation, name: &str) -> CoreResult<Vec<bool>> {
        Ok(match &self.s.source {
            Source::Plan(p) => vec![plan_cut(self.py, p, name).map_err(host)?; rel.len()],
            Source::Union(u) => {
                let cut = |x| part_cut(self.py, x, name).map_err(host);
                let parts = u.parts.iter().map(cut).collect::<CoreResult<Vec<bool>>>()?;
                let rows = rel.rows.patch_row.values().iter();
                rows.map(|x| parts[u.origins[(x - 1) as usize].part])
                    .collect()
            }
            _ => vec![false; rel.len()],
        })
    }

    fn shares(&self) -> bool {
        fn plans(s: &State) -> bool {
            match &s.source {
                Source::Plan(_) => true,
                Source::Union(u) => u.parts.iter().any(|(part, _)| plans(part.get())),
                _ => false,
            }
        }
        !plans(self.s)
    }
}

/// The coordinate `name` of row `i` a plan over `s` plans over, read from
/// its source and selected as it loads; None where that no longer holds it.
pub fn read_coord(
    py: Python<'_>,
    s: &State,
    over: &Over,
    i: usize,
    name: &str,
) -> PyResult<Option<Coord>> {
    let read = match over.raw {
        true => {
            let source = (over.parent.get(), &*over.rel, i);
            let taken = residuals::as_tuple(py, &over.outer)?;
            selected(py, source_coords(py, source, name, true)?, &taken)?
        }
        false => read_coords(py, s, &over.rel, i, name, false)?,
    };
    Ok(managed(read)?.and_then(|m| Some(m.entry(name)?.coord.clone())))
}

/// The coordinates a manager holds, as the core reads them.
fn managed(read: Option<Bound<'_, PyAny>>) -> PyResult<Option<Arc<CoordManager>>> {
    let Some(read) = read else {
        return Ok(None);
    };
    let manager = read.cast::<crate::manager::Manager>()?;
    Ok(Some(manager.get().inner.clone()))
}

/// The coordinates of row `i` holding `name` as it loads, selected as the
/// spool selects it (`_read_coord`). A plan's output is recovered from its
/// members' coordinates, never assembled (`_planned_manager`): `name` alone
/// where no selection, the spool's or one `whole` stands for, names another
/// coordinate; a union's row as its part's. None where the row's source is
/// gone, or it holds no `name` read alone.
pub fn read_coords<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
    name: &str,
    whole: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let whole = whole || !s.residuals(py)?.only_on(name);
    let coords = source_coords(py, (s, rel, i), name, whole)?;
    selected(py, coords, s.residuals_py(py)?)
}

/// Coordinates a source tells, with the selections that a load of them makes.
fn selected<'py>(
    py: Python<'py>,
    coords: Option<Bound<'py, PyAny>>,
    taken: &Bound<'py, PyTuple>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let select = python!(py, "dasrust._borrowed", "_select_manager")?;
    coords.map(|x| select.call1((x, taken))).transpose()
}

/// The coordinates of row `i` as `s` loads it before its own selections
/// (`read_coords`).
fn source_coords<'py>(
    py: Python<'py>,
    (s, rel, i): (&State, &Relation, usize),
    name: &str,
    whole: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match &s.source {
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            output_coord(py, planned, output, (!whole).then_some(name))
        }
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            // a snap takes the whole coordinates, snapped as the row loads
            let whole = whole || u.snap.is_some();
            let found = read_coords(py, part.get(), rows, origin.row, name, whole)?;
            match (&u.snap, found) {
                (Some(snap), Some(coords)) => snapped(py, snap.bind(py), coords).map(Some),
                (_, found) => Ok(found),
            }
        }
        _ => match super::load::source(py, s, rel, i, None) {
            Ok(patch) => patch.getattr("coords").map(Some),
            Err(e) if super::load::missing(py, &e)? => Ok(None),
            Err(e) => Err(e),
        },
    }
}

/// Whether a plan was made after a selection cut `name`, its own or one of
/// a plan it was made over; a chunk along `name` read the labels left.
fn plan_cut(py: Python<'_>, p: &Planned, name: &str) -> PyResult<bool> {
    if p.plan.mode == Mode::Chunk && p.plan.dim == name {
        return Ok(false);
    }
    let parent = p.parent.get();
    let under = match p.plan.raw {
        true => &p.outer,
        false => parent.residuals(py)?,
    };
    Ok(under.trimmed_by(&p.plan.rows).contains(name) || made_cut(py, parent, name)?)
}

/// Whether a selection cut `name` under what a state's rows load from.
fn made_cut(py: Python<'_>, s: &State, name: &str) -> PyResult<bool> {
    match &s.source {
        Source::Plan(p) => plan_cut(py, p, name),
        Source::Union(u) => {
            for part in &u.parts {
                if part_cut(py, part, name)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

/// Whether a selection cut `name` in a union's part, as `plan_cut` says of
/// a plan's rows.
fn part_cut(
    py: Python<'_>,
    (part, rows): &(Py<State>, Arc<Relation>),
    name: &str,
) -> PyResult<bool> {
    let part = part.get();
    let cut = part.residuals(py)?.trimmed_by(rows).contains(name);
    Ok(cut || made_cut(py, part, name)?)
}

/// Coordinates snapped as a `snap_coords` view snaps its rows' patches, its
/// warnings left to the load.
fn snapped<'py>(
    py: Python<'py>,
    snap: &Bound<'py, PyTuple>,
    coords: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(names) = super::super::snap::names(snap, &coords.getattr("dims")?)? else {
        return Ok(coords);
    };
    python!(py, "dasrust.core._members", "snapped")?.call1((coords, names, snap.get_item(1)?))
}

/// Whether a plan's outputs are recovered projected to `projection`: its
/// dimension, under selections of it alone.
pub(super) fn projected(
    py: Python<'_>,
    planned: &Planned,
    projection: Option<&str>,
) -> PyResult<bool> {
    let dim = planned.plan.dim.as_str();
    let parent = planned.plan.raw || planned.parent.get().residuals(py)?.only_on(dim);
    Ok(projection == Some(dim) && planned.outer.only_on(dim) && parent)
}

/// The files `read_coords` opens for a row's coordinate `name`: a file
/// row's own; a plan output's, those of its members, but where `name` is
/// read alone of the ones their rows state the labels of (not floats, which
/// the index holds only to their rounding); a union row's, its part's; none
/// in memory.
fn files_read(
    py: Python<'_>,
    (s, rel, i): (&State, &Relation, usize),
    name: &str,
    whole: bool,
    out: &mut Files,
) -> PyResult<()> {
    use arrow_array::Array;
    let whole = whole || !s.residuals(py)?.only_on(name);
    match &s.source {
        Source::Directory(dir) if rel.rows.source_path.is_valid(i) => {
            let path = rel.rows.source_path.value(i).to_string();
            out.insert((dir.root.clone(), path));
        }
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            let rows = &*planned.plan.rows;
            let alone = projected(py, planned, (!whole).then_some(name))?;
            for m in planned.plan.members.get(output).into_iter().flatten() {
                let stated = rows
                    .coords_named(name)
                    .find(|c| c.held(m.row))
                    .is_some_and(|c| {
                        let step = c
                            .step
                            .get(m.row)
                            .is_some_and(|b| !matches!(b, End::Num(x) if x.is_nan()));
                        let float =
                            c.dtype.is_valid(m.row) && c.dtype.value(m.row).starts_with("float");
                        step && !float
                    });
                if !(alone && stated) {
                    let parent = (planned.parent.get(), rows, m.row);
                    files_read(py, parent, name, !alone, out)?;
                }
            }
        }
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            let whole = whole || u.snap.is_some();
            files_read(py, (part.get(), rows, origin.row), name, whole, out)?;
        }
        _ => {}
    }
    Ok(())
}

/// Whether making row `i` reads a file: one of its members, for a plan's
/// output.
fn opens(s: &State, rel: &Relation, i: usize) -> bool {
    let at = || (rel.rows.patch_row.value(i) - 1) as usize;
    match &s.source {
        Source::Directory(_) => true,
        Source::Live(_) => false,
        Source::Plan(p) => {
            let mut members = p.plan.members.get(at()).into_iter().flatten();
            members.any(|m| opens(p.parent.get(), &p.plan.rows, m.row))
        }
        Source::Union(u) => {
            let origin = u.origins[at()];
            let (part, rows) = &u.parts[origin.part];
            opens(part.get(), rows, origin.row)
        }
    }
}

impl Reads<'_, '_> {
    /// Reads of the rows `s` presents, none made yet.
    pub fn new<'a, 'py>(py: Python<'py>, s: &'a State) -> Reads<'a, 'py> {
        Reads {
            py,
            s,
            names: BTreeSet::new(),
            files: Files::new(),
        }
    }

    /// Warn where planning read files (`_plan_frames`).
    pub fn warn(&self) -> PyResult<()> {
        let py = self.py;
        if self.files.is_empty() {
            return Ok(());
        }
        let names: Vec<String> = self.names.iter().map(|n| format!("'{n}'")).collect();
        let msg = format!(
            "Planning read the {} labels of {} file(s), since the index holds only the ends \
             of a coordinate with no step. To plan from the index alone, write the data on a \
             grid, eg snapped with Spool.snap_coords.",
            names.join(", "),
            self.files.len()
        );
        let category = python!(py, "dascore.warnings", "DASCoreWarning")?;
        PyErr::warn(py, category, &std::ffi::CString::new(msg)?, 2)
    }
}
