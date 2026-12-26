//! Coordinates a plan reads from its rows' sources where the index holds
//! only their ends, as dascore's planning reads them, and the warning
//! that it did.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use dasrust_core::relation::Relation;
use dasrust_core::relation::defs::Bound as End;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::assembly::output_coord;
use super::{Planned, Source, State};
use crate::errors::Raised;

/// Coordinates a plan read from the rows' sources, as dascore's planning
/// reads those the index holds only the ends of (`Spool._read_coord`): the
/// names read, and the files read them from.
#[derive(Default)]
pub struct Reads {
    names: std::collections::BTreeSet<String>,
    files: Files,
}

/// Files, each by its directory and its path there.
type Files = HashSet<(PathBuf, String)>;

impl Reads {
    /// Row `i`'s coordinate `name`, read from its source and selected as
    /// it loads; an empty patch where the selections leave none, and None
    /// where it lacks the coordinate.
    pub fn coord(
        &mut self,
        py: Python<'_>,
        s: &State,
        rel: &Relation,
        i: usize,
        name: &str,
    ) -> PyResult<Option<dasrust_core::coords::Coord>> {
        self.count(s, rel, i, name);
        let manager = match read_coords(py, s, rel, i, name, false) {
            Ok(Some(manager)) => manager,
            Ok(None) => return Ok(None),
            Err(e) if super::load::missing(py, &e)? => {
                let none = dasrust_core::values::Column::f64s(vec![]);
                let coord =
                    dasrust_core::coords::build::labelled(&none, None, usize::MAX).raised(py)?;
                return Ok(Some(coord));
            }
            Err(e) => return Err(e),
        };
        let manager = manager.cast::<crate::manager::Manager>()?;
        let found = manager.get().inner.entries.iter().find(|e| e.name == name);
        Ok(found.map(|e| e.coord.clone()))
    }

    /// Count reading row `i`'s coordinate `name` among the reads.
    pub(super) fn count(&mut self, s: &State, rel: &Relation, i: usize, name: &str) {
        self.names.insert(name.to_string());
        files_read(s, rel, i, name, &mut self.files);
    }
}

/// The coordinates of row `i` holding `name` as it loads, selected as the
/// spool selects it (`_read_coord`). A plan's output is recovered from its
/// members' coordinates, never assembled (`_planned_manager`): `name` alone
/// where no selection, the spool's or one `whole` stands for, names another
/// coordinate; a union's row as its part's. None where the row holds no
/// `name` read alone.
pub fn read_coords<'py>(
    py: Python<'py>,
    s: &State,
    rel: &Relation,
    i: usize,
    name: &str,
    whole: bool,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let whole = whole || !s.residuals.only_on(name);
    let coords = match &s.source {
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            output_coord(py, planned, output, (!whole).then_some(name))?
        }
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            // a snap takes the whole coordinates, snapped as the row loads
            let whole = whole || u.snap.is_some();
            let found = read_coords(py, part.get(), rows, origin.row, name, whole)?;
            match (&u.snap, found) {
                (Some(snap), Some(coords)) => Some(snapped(py, snap.bind(py), coords)?),
                (_, found) => found,
            }
        }
        _ => {
            return super::load::patch(py, s, rel, i)?
                .getattr("coords")
                .map(Some);
        }
    };
    let Some(coords) = coords else {
        return Ok(None);
    };
    let select = python!(py, "dasrust._borrowed", "_select_manager")?;
    select.call1((coords, s.residuals_py(py)?)).map(Some)
}

/// Coordinates snapped as a `snap_coords` view snaps its rows' patches: the
/// names it gives (every dimension where none) the coordinates hold, its
/// warnings left to the load.
fn snapped<'py>(
    py: Python<'py>,
    snap: &Bound<'py, PyTuple>,
    coords: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    python!(py, "dasrust.core._members", "snapped")?.call1((snap, coords))
}

/// Whether a plan's outputs are recovered projected to `projection`: its
/// dimension, under selections of it alone.
pub(super) fn projected(planned: &Planned, projection: Option<&str>) -> bool {
    let dim = planned.plan.dim.as_str();
    let parent = planned.plan.raw || planned.parent.get().residuals.only_on(dim);
    projection == Some(dim) && planned.outer.only_on(dim) && parent
}

/// The files reading row `i`'s coordinate `name` opens (`_source_manager`):
/// a file row's own; a plan output's, those of the members their rows
/// cannot state the labels of (no step, or floats, which the index holds
/// only to their rounding); a union row's, its part's; none in memory.
fn files_read(s: &State, rel: &Relation, i: usize, name: &str, out: &mut Files) {
    use arrow_array::Array;
    match &s.source {
        Source::Directory(dir) if rel.rows.source_path.is_valid(i) => {
            let path = rel.rows.source_path.value(i).to_string();
            out.insert((dir.root.clone(), path));
        }
        Source::Plan(planned) => {
            let output = (rel.rows.patch_row.value(i) - 1) as usize;
            let rows = &planned.plan.rows;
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
                if !stated {
                    files_read(planned.parent.get(), rows, m.row, name, out);
                }
            }
        }
        Source::Union(u) => {
            let origin = u.origins[(rel.rows.patch_row.value(i) - 1) as usize];
            let (part, rows) = &u.parts[origin.part];
            files_read(part.get(), rows, origin.row, name, out);
        }
        _ => {}
    }
}

impl Reads {
    /// The labels of rows stating no step on `name`, by row (`with_labels`):
    /// each pair a row and the row of `rel` read for it, read once.
    pub(super) fn labels(
        &mut self,
        py: Python<'_>,
        s: &State,
        rel: &Relation,
        name: &str,
        rows: &[(usize, usize)],
    ) -> PyResult<HashMap<usize, dasrust_core::values::Column>> {
        let mut read = HashMap::new();
        let mut out = HashMap::new();
        for &(i, k) in rows {
            if let std::collections::hash_map::Entry::Vacant(slot) = read.entry(k) {
                let labels = match self.coord(py, s, rel, k, name)? {
                    Some(dasrust_core::coords::Coord::Numeric(c)) => {
                        Some(c.labels().raised(py)?.clone())
                    }
                    _ => None,
                };
                slot.insert(labels);
            }
            if let Some(Some(labels)) = read.get(&k) {
                out.insert(i, labels.clone());
            }
        }
        Ok(out)
    }

    /// Warn where planning read files (`_plan_frames`).
    pub fn warn(&self, py: Python<'_>) -> PyResult<()> {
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
