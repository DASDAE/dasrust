//! A patch a kernel read, stamped as `_stamp_source_ids` stamps it: its
//! ids, from what its validated attrs state of its read; its attrs given
//! them, each validation run as there; and the source of its whole stored
//! array. An update's records, a read's and a scan's stamp and a spool row
//! share it.

use daso3_core::io::h5::File;
use daso3_core::io::kernels::found::Named;
use daso3_core::lazy::source::Stat;
use daso3_core::values::ids::read::{Ids, Origin, SnapNames, read_operation, stamp};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use super::meta;

/// What of a file a patch's ids are derived from: its canonical path and
/// its stat, which outlive the file read.
pub struct Place {
    pub path: String,
    pub stat: Stat,
}

impl Place {
    pub fn of(file: &File) -> Place {
        Place {
            path: file.canonical().to_string(),
            stat: file.stat,
        }
    }
}

/// What a patch's validated attrs state of its read, read there as
/// `_stamp_source_ids` reads them: the origin id its file stores (else
/// empty), the data id beside it, and the dims its labels were snapped on;
/// by default, nothing: the derived ids of labels the decode snapped.
#[derive(Default)]
pub struct Stated {
    stored: String,
    given: String,
    snapped: Option<String>,
}

impl Stated {
    /// What `get` gives, an attr's value where it is held and not None.
    pub fn read<'py>(
        get: impl Fn(&str) -> PyResult<Option<Bound<'py, PyAny>>>,
    ) -> PyResult<Stated> {
        let text = |name: &str| -> PyResult<String> {
            match get(name)? {
                Some(v) if v.is_truthy()? => Ok(v.str()?.to_string()),
                _ => Ok(String::new()),
            }
        };
        let stored = text(meta::STORED_ORIGIN_ID)?;
        let given = match stored.is_empty() {
            true => String::new(),
            false => text("data_id")?,
        };
        let snapped = match get(meta::SNAPPED_DIMS)? {
            Some(v) => Some(v.extract()?),
            None => None,
        };
        Ok(Stated {
            stored,
            given,
            snapped,
        })
    }

    /// What attrs state (`attrs.get`).
    pub fn of(attrs: &Bound<'_, PyAny>) -> PyResult<Stated> {
        Stated::read(|name| {
            let value = attrs.call_method1("get", (name,))?;
            Ok((!value.is_none()).then_some(value))
        })
    }
}

/// A patch's ids, at `key` (else its ordinal) in its file, at `place`,
/// read under a snap, the format's default snap and a `max_shift`: an
/// origin id its file stores and the data id beside it win; the decode
/// derives the data id: the one its attrs say it was snapped under, else a
/// snap other than the default or a `max_shift` not the default.
pub fn ids(
    place: &Place,
    reader: (&str, &str),
    key: &str,
    stated: &Stated,
    (ordinal, (snap, default), max_shift): (usize, (&SnapNames, &SnapNames), f64),
) -> Ids {
    let decode = match &stated.snapped {
        Some(text) => read_operation(&SnapNames::listed(text), &SnapNames::of([]), max_shift),
        None => read_operation(snap, default, max_shift),
    };
    let origin = Origin {
        format: reader.0,
        version: reader.1,
        path: &place.path,
        key,
        ordinal,
        size_bytes: Some(place.stat.size as i64),
        mtime_ns: Some(place.stat.mtime_ns),
    };
    stamp(&origin, &stated.stored, &stated.given, decode.as_deref())
}

/// The ids, as attrs take them in an update.
pub fn update<'py>(py: Python<'py>, ids: &Ids) -> PyResult<Bound<'py, PyDict>> {
    let update = PyDict::new(py);
    update.set_item("origin_id", &ids.origin_id)?;
    update.set_item("data_id", &ids.data_id)?;
    Ok(update)
}

/// A patch's validated attrs, stamped: ids its file states validated with
/// the rest and derived ones copied in, then the names a read stamps from
/// dropped.
pub fn attrs<'py>(
    attrs: Bound<'py, PyAny>,
    ids: Option<&Ids>,
    stated: &Stated,
) -> PyResult<Bound<'py, PyAny>> {
    let py = attrs.py();
    let mut attrs = attrs;
    if let Some(ids) = ids {
        let update = update(py, ids)?;
        attrs = match stated.stored.is_empty() {
            false => attrs.call_method("update", (), Some(&update))?,
            true => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("update", update)?;
                attrs.call_method("model_copy", (), Some(&kwargs))?
            }
        };
    }
    let mut present = vec![];
    for name in [meta::STORED_ORIGIN_ID, meta::SNAPPED_DIMS] {
        if attrs.hasattr(name)? {
            present.push(name);
        }
    }
    match present.is_empty() {
        true => Ok(attrs),
        false => attrs.call_method1("drop", PyTuple::new(py, present)?),
    }
}

/// The source `_stamp_source_ids` describes for a patch at `path`: the
/// whole of its stored array, keyed (by its ordinal among several where its
/// file names no key), with its data id, and with byte offsets only where
/// they describe the whole array.
pub fn source<'py>(
    py: Python<'py>,
    (stat, reader): (Stat, (&str, &str)),
    path: &str,
    named: &Named,
    (index, count): (usize, usize),
    (shape, dtype): (&[i64], &Bound<'py, PyAny>),
    data_id: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let source = PyDict::new(py);
    source.set_item("path", path)?;
    source.set_item("format", reader.0)?;
    source.set_item("version", reader.1)?;
    match named.key() {
        "" if count > 1 => source.set_item("key", index.to_string())?,
        own => source.set_item("key", own)?,
    }
    let windows: Vec<(i64, i64)> = shape.iter().map(|&n| (0, n)).collect();
    source.set_item("windows", PyTuple::new(py, windows)?)?;
    source.set_item("shape", PyTuple::new(py, shape)?)?;
    source.set_item("extent", PyTuple::new(py, shape)?)?;
    source.set_item("dtype", dtype)?;
    source.set_item("origin_id", data_id)?;
    if let Named::Dataset(_, Some((layout, extent))) = named
        && (layout.offsets.is_empty() || extent.iter().map(|&n| n as i64).eq(shape.iter().copied()))
    {
        source.set_item("offsets", PyTuple::new(py, &layout.offsets)?)?;
        source.set_item("chunk_rows", layout.chunk_rows)?;
        source.set_item("mtime_ns", stat.mtime_ns)?;
        source.set_item("size_bytes", stat.size)?;
    }
    python!(py, "dascore.core.source", "ArraySource")?.call((), Some(&source))
}
