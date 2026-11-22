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
fn object_series<'py>(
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

/// A bound as the Python object a column of several kinds holds: a float,
/// a Timestamp, a Timedelta or text. After a selection, which replays each
/// kind apart, a row's missing bound is its kind's null (`_kind_parts`).
fn bound_object<'py>(
    py: Python<'py>,
    bounds: &Bounds,
    (family, replayed): (Family, bool),
    i: usize,
    step: bool,
    texts: &mut Texts<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    if bounds.is_null(i) {
        return match (replayed, family) {
            (true, Family::Num) => Ok(f64::NAN.into_pyobject(py)?.into_any()),
            (true, Family::Time | Family::Dur) => Ok(python!(py, "pandas", "NaT")?.clone()),
            _ => Ok(py.None().into_bound(py)),
        };
    }
    Ok(match bounds {
        Bounds::Num(a) => a.value(i).into_pyobject(py)?.into_any(),
        Bounds::Ticks(a) if family == Family::Time && !step => {
            python!(py, "pandas", "Timestamp")?.call1((a.value(i),))?
        }
        Bounds::Ticks(a) => python!(py, "pandas", "Timedelta")?.call1((a.value(i),))?,
        Bounds::Str(a) => texts.get(a.value(i)),
    })
}

/// Of several `kinds` the candidates hold a name in, those the presented
/// rows hold, or the first candidate's where no row is presented.
fn presented_kinds(rel: &Relation, cands: &Relation, name: &str, kinds: &[Family]) -> Vec<Family> {
    if kinds.len() < 2 {
        return kinds.to_vec();
    }
    let held: Vec<Family> = families(rel, name)
        .into_iter()
        .filter(|f| kinds.contains(f))
        .collect();
    if !held.is_empty() {
        return held;
    }
    let first = (0..cands.len()).find_map(|i| {
        cands
            .coords_named(name)
            .find(|c| c.held(i) && kinds.contains(&c.family))
            .map(|c| c.family)
    });
    first.map_or_else(|| kinds.to_vec(), |f| vec![f])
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

/// A coordinate's min, max and step columns over the rows holding it in
/// one of `families`: that family's dtype, or objects for several.
fn envelopes<'py, 'a>(
    py: Python<'py>,
    (rel, replayed): (&'a Relation, bool),
    name: &'a str,
    families: &[Family],
    texts: &mut Texts<'py>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let n = rel.len();
    let holding: Vec<Option<&CoordCol>> = (0..n)
        .map(|i| {
            rel.coords_named(name)
                .find(|c| families.contains(&c.family) && c.held(i))
        })
        .collect();
    let mut out = vec![];
    for which in 0..3 {
        let bound = |c: &'a CoordCol| -> &'a Bounds { [&c.lo, &c.hi, &c.step][which] };
        let column = match families {
            [Family::Num] => floats(
                py,
                holding.iter().enumerate().map(|(i, c)| match c.map(bound) {
                    Some(Bounds::Num(a)) if a.is_valid(i) => Some(a.value(i)),
                    _ => None,
                }),
            )?,
            [family @ (Family::Time | Family::Dur)] => {
                let dtype = if *family == Family::Time && which < 2 {
                    "datetime64[ns]"
                } else {
                    "timedelta64[ns]"
                };
                let values = holding.iter().enumerate().map(|(i, c)| match c.map(bound) {
                    Some(Bounds::Ticks(a)) if a.is_valid(i) => Some(a.value(i)),
                    _ => None,
                });
                ticks(py, values, dtype)?
            }
            [Family::Str] => {
                let values: StringArray = holding
                    .iter()
                    .enumerate()
                    .map(|(i, c)| match c.map(bound) {
                        Some(Bounds::Str(a)) if a.is_valid(i) => Some(a.value(i)),
                        _ => None,
                    })
                    .collect();
                let nan = f64::NAN.into_pyobject(py)?.into_any();
                text_series(py, texts.column(&values, &nan)?)?
            }
            _ => {
                let items = holding
                    .iter()
                    .enumerate()
                    .map(|(i, c)| match c {
                        Some(c) => {
                            let kind = (c.family, replayed);
                            bound_object(py, bound(c), kind, i, which == 2, texts)
                        }
                        None => Ok(py.None().into_bound(py)),
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                object_series(py, items)?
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

/// The presented frame of a relation, the candidates it was kept from
/// deciding which columns it has; `replayed` where selections were
/// replayed onto the rows.
pub fn frame<'py>(
    py: Python<'py>,
    rel: &Relation,
    cands: &Relation,
    replayed: bool,
) -> PyResult<(Bound<'py, PyAny>, Vec<String>)> {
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
            envelopes(py, (rel, replayed), name, &[family], &mut texts)?
        };
        for (suffix, column) in ["_min", "_max", "_step"].iter().zip(shown) {
            at.insert(format!("{name}{suffix}"), cols.len());
            cols.push((format!("{name}{suffix}"), column));
        }
    }
    // each coordinate the candidates hold, by name
    let names: BTreeSet<Arc<str>> = cands
        .coords
        .iter()
        .filter(|c| (0..nc).any(|i| c.held(i)))
        .map(|c| c.name.clone())
        .collect();
    for name in names.iter().filter(|_| nc > 0) {
        let stateable = cands.coords_named(name).any(|c| {
            (0..nc).any(|i| c.held(i) && c.dtype.is_valid(i) && stateable_dtype(c.dtype.value(i)))
        });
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
        let hot = match &**name {
            "time" => Some(Family::Time),
            "distance" => Some(Family::Num),
            _ => None,
        };
        if let Some(hot) = hot {
            // the hot columns show the candidates' other families where none
            // holds the hot one's envelopes, typed as dascore's are
            let mut others: Vec<Family> = vec![];
            for c in cands.coords_named(name) {
                if c.family != hot && (0..nc).any(|i| c.held(i)) && !others.contains(&c.family) {
                    others.push(c.family);
                }
            }
            let shows_hot = cands
                .coords_named(name)
                .filter(|c| c.family == hot)
                .any(|c| (0..nc).any(|i| c.held(i) && !c.lo.is_null(i)));
            if !shows_hot && !others.is_empty() {
                // kinds a selection's replay left no presented row of fall
                // away, as a spool of the others alone shows (`_kind_parts`)
                let kept = presented_kinds(rel, cands, name, &others);
                let shown = envelopes(py, (rel, replayed), name, &kept, &mut texts)?;
                for (suffix, column) in ["_min", "_max", "_step"].iter().zip(shown) {
                    cols[at[&format!("{name}{suffix}")]].1 = column;
                }
            }
            continue;
        }
        // the families the presented rows hold, else the candidates'
        let mut held = families(rel, name);
        if held.is_empty() {
            held = families(cands, name);
        }
        let shown = envelopes(py, (rel, replayed), name, &held, &mut texts)?;
        for (suffix, column) in ["_min", "_max", "_step"].iter().zip(shown) {
            cols.push((format!("{name}{suffix}"), column));
        }
    }
    // attrs, an attr named as a column the frame holds left out
    let taken: std::collections::HashSet<String> = cols.iter().map(|(k, _)| k.clone()).collect();
    let collides = |name: &str| {
        taken.contains(name)
            || name
                .strip_suffix("_units")
                .is_some_and(|c| names.iter().any(|x| &**x == c) && nc > 0)
    };
    let mut clobbered = vec![];
    let mut seen: Vec<Arc<str>> = vec![];
    for a in &rel.attrs {
        if !seen.contains(&a.name) {
            seen.push(a.name.clone());
        }
    }
    for name in &seen {
        if collides(name) {
            clobbered.push(name.to_string());
            continue;
        }
        let parts: Vec<_> = rel.attrs_named(name).collect();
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
