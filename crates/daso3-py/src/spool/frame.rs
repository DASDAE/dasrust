//! The pandas edge: a relation presented as dascore's `get_contents` frame,
//! its columns in dascore's order. Outside the base and hot columns, a
//! column's dtype follows the kind of value it holds, not pandas' inference
//! (`docs/deviations.md`): a units column holds objects; another
//! coordinate's envelopes and an attr hold their kind's dtype, or objects
//! where they are held in several kinds.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow_array::{Array, StringArray};
use daso3_core::relation::{AttrValues, Bounds, CoordCol, Family, Kind, Relation};
use daso3_core::values::NAT;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict, PyList, PyString};

use super::select::stateable_dtype;
use crate::convert::numpy;

/// The pandas module.
fn pandas(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Ok(py.import("pandas")?.into_any())
}

/// A writable numpy array of eight-byte values, each written once into
/// the buffer it views.
pub(super) fn written<'py>(
    py: Python<'py>,
    values: impl ExactSizeIterator<Item = [u8; 8]>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let bytes = PyByteArray::new_with(py, values.len() * 8, |buffer| {
        for (slot, value) in buffer.chunks_exact_mut(8).zip(values) {
            slot.copy_from_slice(&value);
        }
        Ok(())
    })?;
    numpy(py)?.getattr("frombuffer")?.call1((bytes, dtype))
}

/// A float64 array, NaN for nulls.
pub(super) fn floats<'py>(
    py: Python<'py>,
    values: impl ExactSizeIterator<Item = Option<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    written(
        py,
        values.map(|x| x.unwrap_or(f64::NAN).to_ne_bytes()),
        "float64",
    )
}

/// A datetime64[ns] or timedelta64[ns] array, NaT for nulls.
pub(super) fn ticks<'py>(
    py: Python<'py>,
    values: impl ExactSizeIterator<Item = Option<i64>>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    written(py, values.map(|x| x.unwrap_or(NAT).to_ne_bytes()), dtype)
}

/// Python strings, one object per distinct text.
struct Texts<'py> {
    py: Python<'py>,
    seen: HashMap<String, Bound<'py, PyString>>,
}

impl<'py> Texts<'py> {
    fn new(py: Python<'py>) -> Texts<'py> {
        Texts {
            py,
            seen: HashMap::new(),
        }
    }

    fn get(&mut self, s: &str) -> Bound<'py, PyAny> {
        if let Some(x) = self.seen.get(s) {
            return x.clone().into_any();
        }
        let x = PyString::new(self.py, s);
        self.seen.insert(s.to_string(), x.clone());
        x.into_any()
    }

    /// An object array of a string column, `missing` where null; pandas
    /// infers its dtype as it does for a column it is handed.
    fn column(
        &mut self,
        values: &StringArray,
        missing: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if values.is_empty() {
            // every row trimmed away: the column keeps the text dtype
            let kwargs = [("dtype", "str")].into_py_dict(self.py)?;
            return python!(self.py, "pandas", "Series")?
                .call((PyList::empty(self.py),), Some(&kwargs));
        }
        let items: Vec<Bound<'py, PyAny>> = (0..values.len())
            .map(|i| {
                if values.is_null(i) {
                    missing.clone()
                } else {
                    self.get(values.value(i))
                }
            })
            .collect();
        objects(self.py, items)
    }
}

/// A column of these items that pandas keeps as objects.
pub(super) fn object_series<'py>(
    py: Python<'py>,
    items: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let kwargs = [("dtype", "object")].into_py_dict(py)?;
    python!(py, "pandas", "Series")?.call((objects(py, items)?,), Some(&kwargs))
}

/// An object numpy array of these items.
pub(super) fn objects<'py>(
    py: Python<'py>,
    items: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let list = PyList::new(py, items)?;
    let np = numpy(py)?;
    let out = np.getattr("empty")?.call1((list.len(), "object"))?;
    out.set_item(pyo3::types::PySlice::full(py), list)?;
    Ok(out)
}

/// How dascore's frame types an envelope column: as pandas types the
/// values its rows map to (`Series.map` of a dict, `pd.to_numeric` where
/// every row holds numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Typed {
    Float,
    Datetime,
    Timedelta,
    Text,
    Objects,
}

/// A value's kind as dascore reads one (`_value_family`): an absolute
/// time's step is a duration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Seen {
    Number,
    Datetime,
    Timedelta,
    Text,
}

impl Seen {
    fn of(family: Family, which: usize) -> Seen {
        match family {
            Family::Num => Seen::Number,
            Family::Time if which < 2 => Seen::Datetime,
            Family::Time | Family::Dur => Seen::Timedelta,
            Family::Str => Seen::Text,
        }
    }

    /// The dtype a column of this kind alone takes; `_coerce`'s, for a part
    /// of the frame `_kind_parts` gives a number or time kind.
    fn typed(self, which: usize) -> Typed {
        match self {
            Seen::Number => Typed::Float,
            Seen::Datetime if which < 2 => Typed::Datetime,
            Seen::Datetime | Seen::Timedelta => Typed::Timedelta,
            Seen::Text => Typed::Text,
        }
    }
}

/// The min, max or step of a column.
fn bound(c: &CoordCol, which: usize) -> &Bounds {
    [&c.lo, &c.hi, &c.step][which]
}

/// The column holding row `i`'s coordinate in one of `families`.
fn holder<'a>(
    rel: &'a Relation,
    name: &'a str,
    families: &[Family],
    i: usize,
) -> Option<&'a CoordCol> {
    rel.coords_named(name)
        .find(|c| families.contains(&c.family) && c.held(i))
}

/// The kinds of the values rows give a column, in order.
fn seen(rel: &Relation, name: &str, families: &[Family], which: usize) -> Vec<Seen> {
    let mut out = vec![];
    for i in 0..rel.len() {
        if let Some(c) = holder(rel, name, families, i)
            && !bound(c, which).is_blank(i)
            && !out.contains(&Seen::of(c.family, which))
        {
            out.push(Seen::of(c.family, which));
        }
    }
    out
}

/// How the index's rows type a column: numbers where every row holding
/// the coordinate holds numbers, else the one kind its values hold, or
/// objects for several or none.
fn inferred(rel: &Relation, name: &str, families: &[Family], which: usize) -> Typed {
    let held: Vec<Family> = (0..rel.len())
        .filter_map(|i| holder(rel, name, families, i).map(|c| c.family))
        .collect();
    if !held.is_empty() && held.iter().all(|f| *f == Family::Num) {
        return Typed::Float;
    }
    match seen(rel, name, families, which).as_slice() {
        [one] => one.typed(which),
        _ => Typed::Objects,
    }
}

/// The frame a coordinate's columns are built from: the rows presented,
/// the index's rows (which type the columns), those its patterns kept
/// (which a replay splits), and whether selections were replayed.
pub struct Rels<'a> {
    pub rel: &'a Relation,
    pub cands: &'a Relation,
    pub matched: &'a Relation,
    pub replayed: bool,
}

/// Each presented row's part where a replay splits the frame by kind
/// (`_kind_parts`): the kind of the first value the row's envelope
/// states before the replay, None for none. None where no column of the
/// matched rows holds objects of several kinds, which is not split.
fn parts(rels: &Rels<'_>, name: &str, families: &[Family]) -> Option<Vec<Option<Seen>>> {
    let mixed = (0..3).any(|which| {
        inferred(rels.cands, name, families, which) == Typed::Objects
            && seen(rels.matched, name, families, which).len() > 1
    });
    if !rels.replayed || !mixed {
        return None;
    }
    let at = rels.cands.positions();
    let first = |rel: &Relation, k: usize| {
        let c = holder(rel, name, families, k)?;
        (0..3)
            .find(|&which| !bound(c, which).is_blank(k))
            .map(|which| Seen::of(c.family, which))
    };
    let mut out: Vec<Option<Seen>> = (0..rels.rel.len())
        .map(|i| {
            let k = *at.get(&rels.rel.rows.patch_row.value(i))?;
            first(rels.cands, k)
        })
        .collect();
    if out.is_empty() && !rels.matched.is_empty() {
        // no row left: the frame keeps the first part's dtypes
        out.push(first(rels.matched, 0));
    }
    Some(out)
}

/// A coordinate's min, max and step columns as dascore's frame maps them
/// from the index's rows (`_pivot_coords`): each typed by the values the
/// index's rows give it, then, after a replay that split the rows by
/// kind, each part in its kind's dtype and the parts joined, a column
/// typed one dtype before the split getting it back.
fn mapped<'py>(
    py: Python<'py>,
    rels: &Rels<'_>,
    name: &str,
    texts: &mut Texts<'py>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let families = families(rels.cands, name);
    let rel = rels.rel;
    let n = rel.len();
    let holding: Vec<Option<&CoordCol>> = (0..n).map(|i| holder(rel, name, &families, i)).collect();
    let parts = parts(rels, name, &families);
    let nan = f64::NAN.into_pyobject(py)?.into_any();
    let nat = python!(py, "pandas", "NaT")?.clone();
    let mut out = vec![];
    for which in 0..3 {
        let base = inferred(rels.cands, name, &families, which);
        // each row's dtype: its part's, or the frame's
        // a part of text keeps the frame's dtype (`_kind_parts` coerces
        // only numbers and times)
        let typed: Vec<Typed> = match &parts {
            Some(parts) => parts
                .iter()
                .map(|p| match p {
                    Some(Seen::Text) | None => base,
                    Some(s) => s.typed(which),
                })
                .collect(),
            None => vec![base; n],
        };
        let column = match typed.first().copied().unwrap_or(base) {
            // a column one dtype held before the split holds it again, so
            // a row's null is that dtype's
            t if typed.iter().any(|x| *x != t) && base != Typed::Objects => base,
            t if typed.iter().any(|x| *x != t) => Typed::Objects,
            t => t,
        };
        let at = |i: usize| {
            holding[i]
                .filter(|c| !bound(c, which).is_blank(i))
                .map(|c| (c, bound(c, which)))
        };
        let shown = match column {
            Typed::Float => floats(
                py,
                (0..n).map(|i| match at(i) {
                    Some((_, Bounds::Num(a))) => Some(a.value(i)),
                    _ => None,
                }),
            )?,
            Typed::Datetime | Typed::Timedelta => {
                let dtype = if column == Typed::Datetime {
                    "datetime64[ns]"
                } else {
                    "timedelta64[ns]"
                };
                let values = (0..n).map(|i| match at(i) {
                    Some((_, Bounds::Ticks(a))) => Some(a.value(i)),
                    _ => None,
                });
                ticks(py, values, dtype)?
            }
            Typed::Text => {
                let values: StringArray = (0..n)
                    .map(|i| match at(i) {
                        Some((_, Bounds::Str(a))) => Some(a.value(i)),
                        _ => None,
                    })
                    .collect();
                text_series(py, texts.column(&values, &nan)?)?
            }
            Typed::Objects => {
                let items = (0..n)
                    .map(|i| match at(i) {
                        Some((c, b)) => value_object(py, b, c.family, i, which, texts),
                        // a part's null, and objects' own: None where held,
                        // but a number's end NaN (`_add_envelope_objects`)
                        None => Ok(match typed[i] {
                            Typed::Datetime | Typed::Timedelta => nat.clone(),
                            Typed::Objects
                                if holding[i]
                                    .is_some_and(|c| c.family != Family::Num || which == 2) =>
                            {
                                py.None().into_bound(py)
                            }
                            _ => nan.clone(),
                        }),
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                object_series(py, items)?
            }
        };
        out.push(shown);
    }
    Ok(out)
}

/// A bound as the Python object a column of objects holds: a float, a
/// Timestamp, a Timedelta or text.
fn value_object<'py>(
    py: Python<'py>,
    bounds: &Bounds,
    family: Family,
    i: usize,
    which: usize,
    texts: &mut Texts<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match bounds {
        Bounds::Num(a) => a.value(i).into_pyobject(py)?.into_any(),
        Bounds::Ticks(a) if Seen::of(family, which) == Seen::Datetime => {
            python!(py, "pandas", "Timestamp")?.call1((a.value(i),))?
        }
        Bounds::Ticks(a) => python!(py, "pandas", "Timedelta")?.call1((a.value(i),))?,
        Bounds::Str(a) => texts.get(a.value(i)),
    })
}

/// The families some row holds a coordinate name in.
fn families(rel: &Relation, name: &str) -> Vec<Family> {
    let mut out = vec![];
    for c in rel.coords_named(name) {
        if (0..rel.len()).any(|i| c.held(i)) && !out.contains(&c.family) {
            out.push(c.family);
        }
    }
    out
}

/// A hot coordinate's min, max and step columns as the index's patch
/// table holds them: the rows holding it in `family`, in its dtype.
fn cached<'py>(
    py: Python<'py>,
    rel: &Relation,
    name: &str,
    family: Family,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let n = rel.len();
    let holding: Vec<Option<&CoordCol>> = (0..n).map(|i| holder(rel, name, &[family], i)).collect();
    let mut out = vec![];
    for which in 0..3 {
        let at = |i: usize| holding[i].map(|c| bound(c, which));
        let column = match family {
            Family::Num => floats(
                py,
                (0..n).map(|i| match at(i) {
                    Some(Bounds::Num(a)) if a.is_valid(i) => Some(a.value(i)),
                    _ => None,
                }),
            )?,
            _ => {
                let dtype = if which < 2 {
                    "datetime64[ns]"
                } else {
                    "timedelta64[ns]"
                };
                let values = (0..n).map(|i| match at(i) {
                    Some(Bounds::Ticks(a)) if a.is_valid(i) => Some(a.value(i)),
                    _ => None,
                });
                ticks(py, values, dtype)?
            }
        };
        out.push(column);
    }
    Ok(out)
}

/// A column of text as pandas' `str` dtype.
fn text_series<'py>(py: Python<'py>, values: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    python!(py, "pandas", "Series")?.call((values,), Some(&[("dtype", "str")].into_py_dict(py)?))
}

/// The columns every frame has, before its coordinates'.
const BASE_COLUMNS: [&str; 13] = [
    "source_path",
    "source_format",
    "source_version",
    "source_patch_key",
    "dims",
    "dtype",
    "data_size",
    "time_min",
    "time_max",
    "time_step",
    "distance_min",
    "distance_max",
    "distance_step",
];

/// The coordinate names the candidates hold, sorted, and whether the
/// index states each one's envelope (a dtype it states).
fn coordinate_names(cands: &Relation) -> Vec<(Arc<str>, bool)> {
    let nc = cands.len();
    let names: BTreeSet<Arc<str>> = cands
        .coords
        .iter()
        .filter(|c| (0..nc).any(|i| c.held(i)))
        .map(|c| c.name.clone())
        .collect();
    names
        .into_iter()
        .map(|name| {
            let stateable = cands.coords_named(&name).any(|c| {
                (0..nc)
                    .any(|i| c.held(i) && c.dtype.is_valid(i) && stateable_dtype(c.dtype.value(i)))
            });
            (name, stateable)
        })
        .collect()
}

/// The attr names the rows hold, in order.
fn attr_names(rel: &Relation) -> Vec<Arc<str>> {
    let mut out: Vec<Arc<str>> = vec![];
    for a in &rel.attrs {
        if !out.contains(&a.name) {
            out.push(a.name.clone());
        }
    }
    out
}

/// The attrs the presented frame leaves out, each named as one of its
/// columns or as a coordinate's units, in the rows' order
/// (`_apply_attr_columns`).
pub fn collisions(rel: &Relation, cands: &Relation) -> Vec<String> {
    left_out(attr_names(rel), &coordinate_names(cands))
}

/// Whether the frame of some candidates of a base could leave an attr out:
/// some attr of the base is named as a column of one of its coordinates.
pub fn may_leave_out(meta: &daso3_core::catalog::view::Meta) -> bool {
    let names: Vec<(Arc<str>, bool)> = meta.coords.iter().map(|c| (c.name.clone(), true)).collect();
    let attrs = meta.attrs.iter().map(|a| a.name.clone()).collect();
    !left_out(attrs, &names).is_empty()
}

/// The attrs a frame of coordinates `names` (each with whether the index
/// states its envelope) leaves out.
fn left_out(attrs: Vec<Arc<str>>, names: &[(Arc<str>, bool)]) -> Vec<String> {
    // only a coordinate the index states an envelope for has columns
    let column = |attr: &str| {
        BASE_COLUMNS.contains(&attr)
            || names
                .iter()
                .filter(|(_, stateable)| *stateable)
                .any(|(name, _)| {
                    let envelope = !matches!(&**name, "time" | "distance");
                    attr.strip_suffix("_units") == Some(&**name)
                        || (envelope
                            && ["_min", "_max", "_step"]
                                .iter()
                                .any(|end| attr.strip_suffix(end) == Some(&**name)))
                })
    };
    attrs
        .into_iter()
        .filter(|a| column(a))
        .map(|a| a.to_string())
        .collect()
}

/// The presented frame of a relation, the candidates it was kept from
/// deciding which columns it has and how they are typed.
pub fn frame<'py>(py: Python<'py>, rels: &Rels<'_>) -> PyResult<(Bound<'py, PyAny>, Vec<String>)> {
    let (rel, cands) = (rels.rel, rels.cands);
    let n = rel.len();
    let nc = cands.len();
    let pd = pandas(py)?;
    let mut texts = Texts::new(py);
    let none = py.None().into_bound(py);
    let mut cols: Vec<(String, Bound<'py, PyAny>)> = vec![];
    let r = &rel.rows;
    for (name, values) in [
        ("source_path", &r.source_path),
        ("source_format", &r.source_format),
        ("source_version", &r.source_version),
        ("source_patch_key", &r.source_patch_key),
        ("dims", &r.dims),
        ("dtype", &r.dtype),
    ] {
        let column = if nc == 0 {
            objects(py, vec![])?
        } else {
            texts.column(values, &none)?
        };
        cols.push((name.into(), column));
    }
    let sizes: Vec<Option<i64>> = (0..n)
        .map(|i| (!r.forgot.value(i) && r.data_size.is_valid(i)).then(|| r.data_size.value(i)))
        .collect();
    let size_col = if sizes.iter().any(Option::is_none) {
        let values = floats(py, sizes.iter().map(|x| x.map(|v| v as f64)))?;
        pd.getattr("array")?
            .call1((values,))?
            .call_method1("astype", ("Int64",))?
    } else {
        written(
            py,
            sizes.iter().map(|x| x.unwrap_or(0).to_ne_bytes()),
            "int64",
        )?
    };
    cols.push(("data_size".into(), size_col));
    // the hot envelopes: absolute times and numeric distances
    let mut at: HashMap<String, usize> = HashMap::new();
    for (name, family) in [("time", Family::Time), ("distance", Family::Num)] {
        let shown = if nc == 0 && family == Family::Num {
            vec![written(py, std::iter::empty(), "int64")?; 3]
        } else {
            cached(py, rel, name, family)?
        };
        for (suffix, column) in ["_min", "_max", "_step"].iter().zip(shown) {
            at.insert(format!("{name}{suffix}"), cols.len());
            cols.push((format!("{name}{suffix}"), column));
        }
    }
    for (name, stateable) in &coordinate_names(cands) {
        if !stateable {
            continue;
        }
        let units: Vec<Bound<'py, PyAny>> = (0..n)
            .map(|i| {
                let stated = rel
                    .coords_named(name)
                    .find(|c| c.held(i) && c.units.is_valid(i));
                stated.map_or(none.clone(), |c| texts.get(c.units.value(i)))
            })
            .collect();
        cols.push((format!("{name}_units"), object_series(py, units)?));
        // the hot columns are mapped only where no candidate states the hot
        // family's envelope
        if cands.hot(name).is_some() {
            continue;
        }
        let shown = mapped(py, rels, name, &mut texts)?;
        for (suffix, column) in ["_min", "_max", "_step"].iter().zip(shown) {
            let column_name = format!("{name}{suffix}");
            match at.get(&column_name) {
                Some(&k) => cols[k].1 = column,
                None => cols.push((column_name, column)),
            }
        }
    }
    // attrs, an attr named as a column the frame holds left out, and one no
    // row states (`Relation::frames_attr`)
    let clobbered = collisions(rel, cands);
    for name in attr_names(rel) {
        if clobbered.iter().any(|c| **c == *name) {
            continue;
        }
        if !rel.frames_attr(&name) {
            continue;
        }
        let parts: Vec<_> = rel.attrs_named(&name).collect();
        let column = match parts.as_slice() {
            [one] => attr_column(py, &pd, one, rel, &mut texts)?,
            _ => {
                let nan = f64::NAN.into_pyobject(py)?.into_any();
                let items = (0..n)
                    .map(|i| match parts.iter().find(|a| a.values.is_valid(i)) {
                        Some(a) => attr_object(py, a, i, &mut texts),
                        None => Ok(nan.clone()),
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                object_series(py, items)?
            }
        };
        cols.push((name.to_string(), column));
    }
    let dict = PyDict::new(py);
    for (k, v) in &cols {
        dict.set_item(k, v)?;
    }
    let frame = pd.getattr("DataFrame")?.call1((dict,))?;
    Ok((frame, clobbered))
}

use pyo3::types::IntoPyDict;

/// A single-kind attr column, in its kind's dtype.
fn attr_column<'py>(
    py: Python<'py>,
    pd: &Bound<'py, PyAny>,
    a: &daso3_core::relation::AttrCol,
    rel: &Relation,
    texts: &mut Texts<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let n = rel.len();
    Ok(match &a.values {
        AttrValues::Num(v) => floats(py, (0..n).map(|i| v.is_valid(i).then(|| v.value(i))))?,
        AttrValues::Ticks(v) => {
            let dtype = if a.kind == Kind::Time {
                "datetime64[ns]"
            } else {
                "timedelta64[ns]"
            };
            ticks(py, (0..n).map(|i| v.is_valid(i).then(|| v.value(i))), dtype)?
        }
        AttrValues::Bool(v) => {
            let items = (0..n)
                .map(|i| match v.is_valid(i) {
                    true => pyo3::types::PyBool::new(py, v.value(i))
                        .to_owned()
                        .into_any(),
                    false => py.None().into_bound(py),
                })
                .collect::<Vec<_>>();
            pd.getattr("array")?.call(
                (objects(py, items)?,),
                Some(&[("dtype", "boolean")].into_py_dict(py)?),
            )?
        }
        AttrValues::Str(v) => {
            // missing text is "", unless a trim forgot the row's data id
            let empty = texts.get("");
            let items = (0..n)
                .map(|i| {
                    if &*a.name == "data_id" && rel.rows.forgot.value(i) {
                        f64::NAN.into_pyobject(py).expect("a float").into_any()
                    } else if v.is_valid(i) {
                        texts.get(v.value(i))
                    } else {
                        empty.clone()
                    }
                })
                .collect::<Vec<_>>();
            text_series(py, objects(py, items)?)?
        }
    })
}

/// One attr value as a column of several kinds holds it.
fn attr_object<'py>(
    py: Python<'py>,
    a: &daso3_core::relation::AttrCol,
    i: usize,
    texts: &mut Texts<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(match &a.values {
        AttrValues::Num(v) => v.value(i).into_pyobject(py)?.into_any(),
        AttrValues::Str(v) => texts.get(v.value(i)),
        AttrValues::Bool(v) => pyo3::types::PyBool::new(py, v.value(i))
            .to_owned()
            .into_any(),
        AttrValues::Ticks(v) if a.kind == Kind::Time => {
            python!(py, "pandas", "Timestamp")?.call1((v.value(i),))?
        }
        AttrValues::Ticks(v) => python!(py, "pandas", "Timedelta")?.call1((v.value(i),))?,
    })
}

/// The frame's columns of the attrs a cut stated typed as the cut types
/// them: a row's window or annotation a nullable integer, its feature
/// text; a column no row states is held all the same.
pub fn stamped(py: Python<'_>, frame: &Bound<'_, PyAny>, names: &[String]) -> PyResult<()> {
    let n = frame.len()?;
    let cut = names
        .iter()
        .filter(|x| daso3_core::plan::cut::STAMPS.contains(&x.as_str()));
    for name in cut {
        let dtype = match name.as_str() {
            "feature_id" => "str",
            _ => "Int64",
        };
        let column = match frame.call_method1("get", (name,))? {
            c if !c.is_none() => c,
            _ if dtype == "str" => objects(py, vec![PyString::new(py, "").into_any(); n])?,
            _ => objects(py, vec![py.None().into_bound(py); n])?,
        };
        let typed = python!(py, "pandas", "array")?
            .call((column,), Some(&[("dtype", dtype)].into_py_dict(py)?))?;
        frame.set_item(name, typed)?;
    }
    Ok(())
}
