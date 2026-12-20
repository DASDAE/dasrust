//! A directory's member made from its index row, as its file's read makes
//! it, its file opened when its samples are used (the core's
//! `catalog::made`, whose rules dasrust's Python makes its members by too).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use dasrust_core::catalog::made::{Laid, Row, Runs};
use dasrust_core::coords::Coord;
use dasrust_core::coords::numeric::NumericCoord;
use dasrust_core::index::base::Directory;
use dasrust_core::io::kernels;
use dasrust_core::lazy::source::{Stat, changed, stat_of};
use dasrust_core::manager::CoordManager;
use dasrust_core::pool::locked;
use dasrust_core::relation::{AttrValues, CoordCol, Family, Relation, text_at};
use dasrust_core::values::ids::read::{Ids, Origin};

use super::records;
use crate::attrs::{Attrs, Value, base_attrs};
use crate::error::Result;
use crate::patch::Patch;
use crate::read::{self, Found, Read, Shift, load};

/// The runs of an index's rows, and the directory its ids name.
#[derive(Default)]
pub(super) struct Rows {
    runs: Runs<Template>,
    /// The directory with every link resolved.
    root: OnceLock<PathBuf>,
    /// The patch last read from its file, unused, and its row's id.
    last: Mutex<Option<(i64, Patch)>>,
}

/// What a run's rows do not state, as its first row's read gave it.
struct Template {
    laid: Laid,
    /// The read's key, where the rows store none.
    key: Arc<str>,
    /// Its attrs: their order, the types of their numbers, and those unset.
    attrs: Attrs,
}

impl Template {
    /// The template a row's read gives; None where its rows do not state all
    /// a read of theirs holds.
    fn of(row: &Row<'_>, found: &Found) -> Option<Template> {
        let patch = &found.patch;
        let window = |extent: &[u64]| {
            !extent
                .iter()
                .map(|&n| n as usize)
                .eq(patch.shape().iter().copied())
        };
        if !patch.attrs().is_complete() || found.source.extent().is_some_and(window) {
            return None;
        }
        let template = Template {
            laid: Laid::of(patch.coords())?,
            key: found.source.key().into(),
            attrs: patch.attrs().clone(),
        };
        // every attr the read holds is the row's, or unset
        let base = base_attrs();
        let unset = |name: &str, value: &Value| base.iter().any(|(n, d)| *n == name && d == value);
        let stated = |name: &str| row.attrs.iter().any(|&k| *row.rel.attrs[k].name == *name);
        let known = |(name, value): (&str, &Value)| {
            ["origin_id", "data_id"].contains(&name) || stated(name) || unset(name, value)
        };
        let held = row
            .attrs
            .iter()
            .all(|&k| patch.attrs().get(&row.rel.attrs[k].name).is_some());
        (held && patch.attrs().iter().all(known)).then_some(template)
    }

    /// The row's attrs with its ids.
    fn attrs(&self, row: &Row<'_>, ids: &Ids) -> Option<Attrs> {
        let stated = |name: &str, like: &Value| match name {
            "origin_id" => Some(Value::from(ids.origin_id.as_str())),
            "data_id" => Some(Value::from(ids.data_id.as_str())),
            _ => match row.attrs.iter().find(|&&k| *row.rel.attrs[k].name == *name) {
                Some(&k) => value(&row.rel.attrs[k].values, row.i, like),
                None => Some(like.clone()),
            },
        };
        let entries = (self.attrs.iter()).map(|(n, like)| Some((Arc::from(n), stated(n, like)?)));
        Some(Attrs::stated(entries.collect::<Option<_>>()?, true))
    }
}

/// A row's value of the type `like` is, which the run's read gave it.
fn value(values: &AttrValues, i: usize, like: &Value) -> Option<Value> {
    Some(match (values, like) {
        (AttrValues::Num(v), Value::Int(_)) => Value::Int(v.value(i) as i64),
        (AttrValues::Num(v), Value::Float(_)) => Value::Float(v.value(i)),
        (AttrValues::Str(v), Value::Str(_)) => v.value(i).into(),
        (AttrValues::Bool(v), Value::Bool(_)) => Value::Bool(v.value(i)),
        (AttrValues::Ticks(v), Value::Time(_)) => Value::Time(v.value(i)),
        (AttrValues::Ticks(v), Value::Duration(_)) => Value::Duration(v.value(i)),
        _ => return None,
    })
}

impl Rows {
    /// The patch of a row whose run is kept, made from it with no file
    /// opened; None where its file is to be read.
    pub fn patch(&self, dir: &Directory, row: &Row<'_>, shift: &Shift) -> Result<Option<Patch>> {
        match self.runs.kept(row) {
            Some(template) => self.made(dir, row, &template, shift),
            None => Ok(None),
        }
    }

    fn made(
        &self,
        dir: &Directory,
        row: &Row<'_>,
        template: &Template,
        shift: &Shift,
    ) -> Result<Option<Patch>> {
        // a definition counts times in nanoseconds, as these files do
        let counted = |col: &CoordCol, coord: Arc<NumericCoord>| -> Result<_> {
            let time = matches!(col.family, Family::Time | Family::Dur);
            let held = !time || text_at(&col.dtype, row.i) == coord.dtype.name();
            Ok(held.then_some(coord))
        };
        let Some(coords) = self.runs.coords(row, &template.laid, counted)? else {
            return Ok(None);
        };
        let own = || own_key(row, &coords).map(Arc::from);
        let (key, certain): (Arc<str>, bool) = match row.key {
            "" => own().map_or((template.key.clone(), template.key.is_empty()), |k| {
                (k, true)
            }),
            _ if row.positional() => ("".into(), true),
            key => (key.into(), true),
        };
        let path = dir.file_path(text_at(&row.rel.rows.source_path, row.i));
        let Some(ids) = self.ids(dir, &path, row, (&key, certain), shift) else {
            return Ok(None);
        };
        let Some(attrs) = template.attrs(row, &ids) else {
            return Ok(None);
        };
        let kernel = kernels::kernel(row.reader.0, row.reader.1);
        let told_by = match row.key {
            "" if key.is_empty() => kernel.and_then(|kernel| kernel.told_by(&coords)),
            _ => None,
        };
        let stored = match row.key {
            "" => told_by.as_deref().unwrap_or(&key),
            key => key,
        };
        // a file read before it was indexed as it is now
        load::NATIVES.forget_replaced(&path, row.stat);
        let dtype = text_at(&row.rel.rows.dtype, row.i);
        let named = (dtype, ids.data_id.as_str());
        let Some(array) = read::array(&path, row.stat, row.reader, stored, named) else {
            return Ok(None);
        };
        let data = read::data(array, &coords.shape()?, None)?;
        Patch::read(data, coords, attrs, key).map(Some)
    }

    /// The ids a read of the row's file gives its patch, found as `key`,
    /// which may be `certain`; None where nothing proves them
    /// (`Runs::named`).
    fn ids(
        &self,
        dir: &Directory,
        path: &Path,
        row: &Row<'_>,
        (key, certain): (&str, bool),
        shift: &Shift,
    ) -> Option<Ids> {
        let (key, ordinal) = row.hashed(key);
        let of = |path: &Path| {
            let origin = Origin {
                format: row.reader.0,
                version: row.reader.1,
                path: &path.to_string_lossy(),
                key,
                ordinal,
                size_bytes: Some(row.stat.size as i64),
                mtime_ns: Some(row.stat.mtime_ns),
            };
            read::ids(&origin, shift)
        };
        // links below the directory are followed only where its own were not
        // enough
        let root = self.root.get_or_init(|| resolved(&dir.root));
        let under = path.strip_prefix(&dir.root).map(|rest| root.join(rest));
        (under.ok().and_then(|path| of(&path)))
            .filter(|ids| row.states(&ids.origin_id, &ids.data_id))
            .or_else(|| of(&resolved(path)))
            .filter(|ids| self.runs.named(row, ids, certain))
    }

    /// The patch of a row, where it is the last one read from its file: one
    /// of its own, as a read gives. The windows of one long file are all of
    /// one row.
    pub fn again(&self, row: &Row<'_>) -> Option<Patch> {
        let last = locked(&self.last);
        let (_, patch) = last.as_ref().filter(|(id, _)| *id == row.id())?;
        let own = patch.handed_out();
        Some(own.made(
            own.coords().clone(),
            own.attrs().clone(),
            own.data().clone(),
        ))
    }

    /// Keep the patch a row's read gave, for `again`.
    pub fn keep(&self, row: &Row<'_>, patch: &Patch) {
        *locked(&self.last) = Some((row.id(), patch.handed_out()));
    }

    /// What a read of the file of `rows`' row `i` tells the runs of its
    /// patches: the row's, then every other it holds, so a file of several
    /// patches of a run confirms the run it began. A run that reads its
    /// files is told nothing.
    pub fn learn(
        &self,
        dir: &Directory,
        (rows, i): (&Relation, usize),
        read: &Read,
        shift: &Shift,
    ) -> Result<()> {
        if Row::of(rows, i).is_none_or(|row| self.runs.read(&row)) {
            return Ok(());
        }
        let alone = read.found.len() == 1;
        let others = match alone {
            true => vec![],
            false => self.runs.beside(rows, i),
        };
        // each patch by its key; None for a key of several
        let mut keyed: HashMap<String, Option<&Found>> = HashMap::new();
        for (k, found) in read.found.iter().enumerate() {
            let place = keyed.entry(records::keeps(found, k));
            place.and_modify(|one| *one = None).or_insert(Some(found));
        }
        for j in std::iter::once(i).chain(others) {
            let Some(row) = Row::of(rows, j) else {
                continue;
            };
            let found = match row.key {
                "" => alone.then(|| &read.found[0]),
                key => keyed.get(key).copied().flatten(),
            };
            let Some(found) = found else {
                continue;
            };
            self.runs.hold(&row, found.patch.coords());
            let id = |name: &str| match found.patch.attrs().get(name) {
                Some(Value::Str(id)) => id.to_string(),
                _ => String::new(),
            };
            (self.runs).read_as(&row, &id("origin_id"), &id("data_id"));
            self.runs.learn(
                &row,
                || Ok(Template::of(&row, found)),
                |template| -> Result<bool> {
                    let made = self.made(dir, &row, template, shift)?;
                    Ok(made.is_some_and(|made| same(&made, &found.patch)))
                },
            )?;
        }
        Ok(())
    }
}

/// The key the kernel gives a file's one patch, from what its row states.
fn own_key(row: &Row<'_>, coords: &CoordManager) -> Option<String> {
    let number = |name: &str| {
        let held = (row.attrs.iter()).find(|&&k| *row.rel.attrs[k].name == *name)?;
        match &row.rel.attrs[*held].values {
            AttrValues::Num(v) => Some(v.value(row.i)),
            _ => None,
        }
    };
    let (format, version) = row.reader;
    let dtype = text_at(&row.rel.rows.dtype, row.i);
    kernels::kernel(format, version)?.key_of((version, dtype), coords, &number)
}

/// `path` with every link resolved, itself where it cannot be.
fn resolved(path: &Path) -> PathBuf {
    dasrust_core::path::canonical(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Whether a patch made from a row is the one its file's read gave.
fn same(made: &Patch, read: &Patch) -> bool {
    let (ours, theirs) = (made.coords(), read.coords());
    let alike = |(a, b): (&Coord, &Coord)| match (a, b) {
        (Coord::Numeric(a), Coord::Numeric(b)) => {
            let id = a.id().ok();
            (id.is_some() && id == b.id().ok())
                && a.step.map(|s| s.ty()) == b.step.map(|s| s.ty())
                && (&a.dtype, &a.units, &a.shape) == (&b.dtype, &b.units, &b.shape)
        }
        (Coord::Text(a), Coord::Text(b)) => a.id() == b.id(),
        _ => false,
    };
    ours.dims == theirs.dims
        && ours.entries.len() == theirs.entries.len()
        && (ours.entries.iter().zip(&theirs.entries))
            .all(|(a, b)| (&a.name, &a.dims) == (&b.name, &b.dims) && alike((&a.coord, &b.coord)))
        && made.attrs() == read.attrs()
        && made.dtype() == read.dtype()
        && made.source_key() == read.source_key()
}

/// Refuse a file that is not the one its row was made of; one that is gone
/// is left for its read to tell.
pub(super) fn unchanged(path: &Path, stat: Stat) -> Result<()> {
    match stat_of(path) {
        now @ Some(there) if there != stat => Err(changed(path.display(), now).into()),
        _ => Ok(()),
    }
}
