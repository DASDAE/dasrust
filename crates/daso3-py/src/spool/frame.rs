//! The pandas edge: a relation presented as dascore's `get_contents` frame,
//! its columns in dascore's order and of dascore's dtypes.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow_array::{Array, StringArray};
use daso3_core::relation::{AttrValues, Bounds, CoordCol, Family, Kind, Relation};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

use crate::convert::numpy;

/// The pandas module.
fn pandas(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    Ok(py.import("pandas")?.into_any())
}

/// A numpy array of plain values, copied once.
fn typed<'py, T: Copy>(py: Python<'py>, values: &[T], dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: plain numbers, read as their bytes.
    let bytes =
        unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u8, size_of_val(values)) };
    let bytes = PyBytes::new(py, bytes);
    numpy(py)?
        .getattr("frombuffer")?
        .call1((bytes, dtype))?
        .call_method0("copy")
}

const NAT: i64 = i64::MIN;

/// A float64 array, NaN for nulls.
fn floats<'py>(
    py: Python<'py>,
    values: impl Iterator<Item = Option<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let v: Vec<f64> = values.map(|x| x.unwrap_or(f64::NAN)).collect();
    typed(py, &v, "float64")
}

/// A datetime64[ns] or timedelta64[ns] array, NaT for nulls.
fn ticks<'py>(
    py: Python<'py>,
    values: impl Iterator<Item = Option<i64>>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let v: Vec<i64> = values.map(|x| x.unwrap_or(NAT)).collect();
    typed(py, &v, dtype)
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

/// An object numpy array of these items.
fn objects<'py>(py: Python<'py>, items: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    let list = PyList::new(py, items)?;
    let np = numpy(py)?;
    let out = np.getattr("empty")?.call1((list.len(), "object"))?;
    out.set_item(pyo3::types::PySlice::full(py), list)?;
    Ok(out)
}

/// The rows' values of a family's bound column, as Python objects the way
/// dascore's relation holds envelopes: floats, Timestamps, Timedeltas, text.
fn envelope_objects<'py>(
    py: Python<'py>,
    bounds: &Bounds,
    family: Family,
    rows: &[usize],
    step: bool,
    texts: &mut Texts<'py>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let ts = python!(py, "pandas", "Timestamp")?;
    let td = python!(py, "pandas", "Timedelta")?;
    rows.iter()
        .map(|&i| {
            if bounds.is_null(i) {
                return Ok(py.None().into_bound(py));
            }
            Ok(match bounds {
                Bounds::Num(a) => a.value(i).into_pyobject(py)?.into_any(),
                Bounds::Ticks(a) if family == Family::Time && !step => ts.call1((a.value(i),))?,
                Bounds::Ticks(a) => td.call1((a.value(i),))?,
                Bounds::Str(a) => texts.get(a.value(i)),
            })
        })
        .collect()
}

/// `patch_row.map({held row: value})`, as dascore pivots a coordinate's
/// per-row values: the held rows' values inferred as one Series, nulls
/// elsewhere.
fn mapped<'py>(
    py: Python<'py>,
    n: usize,
    held: &[usize],
    values: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let pd = pandas(py)?;
    let keys = PyList::new(py, held)?;
    let mapping = PyDict::new(py);
    for (k, v) in held.iter().zip(values) {
        mapping.set_item(k, v)?;
    }
    let rows: Vec<usize> = (0..n).collect();
    let _ = keys;
    let series = pd.getattr("Series")?.call1((PyList::new(py, rows)?,))?;
    series.call_method1("map", (mapping,))
}

/// Whether a dtype has an envelope the index can state.
fn stateable(dtype: &str) -> bool {
    let d = dtype.trim_start_matches(['<', '>', '|', '=']);
    !d.is_empty() && !d.starts_with("bool") && d != "?" && d != "b1"
}

/// The presented frame of a relation.
pub fn frame<'py>(
    py: Python<'py>,
    rel: &Relation,
    cands: &Relation,
    any_units: bool,
) -> PyResult<(Bound<'py, PyAny>, Vec<String>)> {
    // dtypes are decided on the candidates, before the log trims them
    let n = rel.len();
    let nc = cands.len();
    let pd = pandas(py)?;
    let mut texts = Texts::new(py);
    let none = py.None().into_bound(py);
    let nan = f64::NAN.into_pyobject(py)?.into_any();
    let mut cols: Vec<(String, Bound<'py, PyAny>)> = vec![];
    let r = &rel.rows;
    let empty_objects = |py: Python<'py>| -> PyResult<Bound<'py, PyAny>> { objects(py, vec![]) };
    for (name, values) in [
        ("source_path", &r.source_path),
        ("source_format", &r.source_format),
        ("source_version", &r.source_version),
        ("source_patch_key", &r.source_patch_key),
        ("dims", &r.dims),
        ("dtype", &r.dtype),
    ] {
        let column = if nc == 0 {
            empty_objects(py)?
        } else {
            texts.column(values, &none)?
        };
        cols.push((name.into(), column));
    }
    let forgot = |i: usize| r.forgot.value(i);
    let sizes: Vec<Option<i64>> = (0..n)
        .map(|i| (!forgot(i) && r.data_size.is_valid(i)).then(|| r.data_size.value(i)))
        .collect();
    let size_col = if sizes.iter().any(Option::is_none) {
        let values = floats(py, sizes.iter().map(|x| x.map(|v| v as f64)))?;
        pd.getattr("array")?
            .call1((values,))?
            .call_method1("astype", ("Int64",))?
    } else {
        let v: Vec<i64> = sizes.iter().map(|x| x.unwrap_or(0)).collect();
        typed(py, &v, "int64")?
    };
    cols.push(("data_size".into(), size_col));
    // the hot envelopes: absolute times and numeric distances
    let time = rel
        .coords
        .iter()
        .find(|c| &*c.name == "time" && c.family == Family::Time);
    let distance = rel
        .coords
        .iter()
        .find(|c| &*c.name == "distance" && c.family == Family::Num);
    let tick_col = |c: Option<&CoordCol>, b: fn(&CoordCol) -> &Bounds| -> Vec<Option<i64>> {
        (0..n)
            .map(|i| {
                c.and_then(|c| match b(c) {
                    Bounds::Ticks(a) if c.held(i) && a.is_valid(i) => Some(a.value(i)),
                    _ => None,
                })
            })
            .collect()
    };
    let float_col = |c: Option<&CoordCol>, b: fn(&CoordCol) -> &Bounds| -> Vec<Option<f64>> {
        (0..n)
            .map(|i| {
                c.and_then(|c| match b(c) {
                    Bounds::Num(a) if c.held(i) && a.is_valid(i) => Some(a.value(i)),
                    _ => None,
                })
            })
            .collect()
    };
    fn lo(c: &CoordCol) -> &Bounds {
        &c.lo
    }
    fn hi(c: &CoordCol) -> &Bounds {
        &c.hi
    }
    fn step(c: &CoordCol) -> &Bounds {
        &c.step
    }
    let mut at: HashMap<String, usize> = HashMap::new();
    for (name, b, kind) in [
        ("time_min", lo as fn(&CoordCol) -> &Bounds, "M"),
        ("time_max", hi, "M"),
        ("time_step", step, "m"),
    ] {
        let dtype = if kind == "M" {
            "datetime64[ns]"
        } else {
            "timedelta64[ns]"
        };
        at.insert(name.into(), cols.len());
        cols.push((
            name.into(),
            ticks(py, tick_col(time, b).into_iter(), dtype)?,
        ));
    }
    for (name, b) in [
        ("distance_min", lo as fn(&CoordCol) -> &Bounds),
        ("distance_max", hi),
        ("distance_step", step),
    ] {
        at.insert(name.into(), cols.len());
        let column = if nc == 0 {
            typed::<i64>(py, &[], "int64")?
        } else {
            floats(py, float_col(distance, b).into_iter())?
        };
        cols.push((name.into(), column));
    }
    // each coordinate the rows hold, by name
    let names: BTreeSet<Arc<str>> = cands
        .coords
        .iter()
        .filter(|c| (0..nc).any(|i| c.held(i)))
        .map(|c| c.name.clone())
        .collect();
    let mut coord_columns: Vec<String> = vec![];
    if nc > 0 {
        for name in &names {
            let parts: Vec<&CoordCol> = rel.coords_named(name).collect();
            let held: Vec<(usize, &CoordCol)> = (0..n)
                .filter_map(|i| parts.iter().find(|c| c.held(i)).map(|c| (i, *c)))
                .collect();
            let cparts: Vec<&CoordCol> = cands.coords_named(name).collect();
            let cheld: Vec<(usize, &CoordCol)> = (0..nc)
                .filter_map(|i| cparts.iter().find(|c| c.held(i)).map(|c| (i, *c)))
                .collect();
            if !cheld
                .iter()
                .any(|(i, c)| c.dtype.is_valid(*i) && stateable(c.dtype.value(*i)))
            {
                continue;
            }
            // units: text where any row states some, else objects
            let units: Vec<Option<&str>> = held
                .iter()
                .map(|(i, c)| c.units.is_valid(*i).then(|| c.units.value(*i)))
                .collect();
            let stated = cheld.iter().any(|(i, c)| c.units.is_valid(*i));
            let column = if stated {
                let mut all: Vec<Option<&str>> = vec![None; n];
                for ((i, _), u) in held.iter().zip(&units) {
                    all[*i] = *u;
                }
                // text, even where every unit the candidates state is trimmed away
                let column = texts.column(&StringArray::from(all), &nan)?;
                pd.getattr("Series")?
                    .call((column,), Some(&[("dtype", "str")].into_py_dict(py)?))?
            } else if any_units {
                floats(py, std::iter::repeat_n(None, n))?
            } else {
                let mut items = vec![nan.clone(); n];
                for (i, _) in &held {
                    items[*i] = none.clone();
                }
                objects(py, items)?
            };
            let units_name = format!("{name}_units");
            coord_columns.push(units_name.clone());
            cols.push((units_name, column));
            let hot_name = &**name == "time" || &**name == "distance";
            if hot_name {
                let column = format!("{name}_min");
                let family = if &**name == "time" {
                    Family::Time
                } else {
                    Family::Num
                };
                let hot = cands
                    .coords
                    .iter()
                    .find(|c| c.name == *name && c.family == family);
                let all_null = hot.is_none_or(|c| (0..nc).all(|i| !c.held(i) || c.lo.is_null(i)));
                if !all_null {
                    continue;
                }
                let rows: Vec<usize> = held.iter().map(|(i, _)| *i).collect();
                let replaced = envelopes(py, (n, &rows, &held), (nc, &cheld), &mut texts)?;
                for (suffix, values) in ["_min", "_max", "_step"].iter().zip(replaced) {
                    let key = format!("{name}{suffix}");
                    cols[at[&key]].1 = values;
                }
                let _ = column;
                continue;
            }
            let rows: Vec<usize> = held.iter().map(|(i, _)| *i).collect();
            for (suffix, values) in ["_min", "_max", "_step"].iter().zip(envelopes(
                py,
                (n, &rows, &held),
                (nc, &cheld),
                &mut texts,
            )?) {
                let key = format!("{name}{suffix}");
                coord_columns.push(key.clone());
                cols.push((key, values));
            }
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
        let cpart = cands.attrs_named(name).next().expect("the same columns");
        let column =
            if nc == 0 && !matches!(parts[0].values, AttrValues::Bool(_) | AttrValues::Ticks(_)) {
                empty_objects(py)?
            } else if parts.len() == 1 {
                let held = (0..nc).any(|i| cpart.values.is_valid(i));
                attr_column(py, &pd, parts[0], rel, held, &mut texts)?
            } else {
                let items = (0..n)
                    .map(|i| {
                        for a in &parts {
                            if a.values.is_valid(i) {
                                return attr_object(py, a, i, &mut texts);
                            }
                        }
                        Ok(nan.clone())
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                pd.getattr("Series")?.call(
                    (objects(py, items)?,),
                    Some(&[("dtype", "object")].into_py_dict(py)?),
                )?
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

/// A single-kind attr column, as dascore's flat relation holds one.
fn attr_column<'py>(
    py: Python<'py>,
    pd: &Bound<'py, PyAny>,
    a: &daso3_core::relation::AttrCol,
    rel: &Relation,
    held: bool,
    texts: &mut Texts<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let n = rel.len();
    Ok(match &a.values {
        AttrValues::Num(_) if !held => objects(py, vec![py.None().into_bound(py); n])?,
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
                .map(|i| {
                    if v.is_valid(i) {
                        pyo3::types::PyBool::new(py, v.value(i))
                            .to_owned()
                            .into_any()
                    } else {
                        py.None().into_bound(py)
                    }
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
            let any = held;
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
            let array = objects(py, items)?;
            if any {
                pd.getattr("Series")?
                    .call((array,), Some(&[("dtype", "str")].into_py_dict(py)?))?
            } else {
                pd.getattr("Series")?
                    .call((array,), Some(&[("dtype", "object")].into_py_dict(py)?))?
            }
        }
    })
}

/// One attr value as dascore's coalesced object column holds it.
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

/// The min, max and step columns of a coordinate pivoted from its rows,
/// each of the dtype its candidates' values give.
fn envelopes<'py>(
    py: Python<'py>,
    (n, rows, held): (usize, &[usize], &[(usize, &CoordCol)]),
    (nc, cheld): (usize, &[(usize, &CoordCol)]),
    texts: &mut Texts<'py>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let only_num = cheld.iter().all(|(_, c)| c.family == Family::Num);
    let column = |which: usize, held: &[(usize, &CoordCol)], n: usize, texts: &mut Texts<'py>| {
        let mut values = vec![];
        for (i, c) in held {
            let bounds = [&c.lo, &c.hi, &c.step][which];
            values.extend(envelope_objects(
                py,
                bounds,
                c.family,
                &[*i],
                which == 2,
                texts,
            )?);
        }
        let rows: Vec<usize> = held.iter().map(|(i, _)| *i).collect();
        let mut out = mapped(py, n, &rows, values)?;
        if only_num {
            out = python!(py, "pandas", "to_numeric")?.call1((out,))?;
        }
        Ok::<_, PyErr>(out)
    };
    let _ = rows;
    let mut out = vec![];
    for which in 0..3 {
        // a trim can blank every value, which keeps the candidates' dtype
        let mut values = column(which, held, n, texts)?;
        let dtype = column(which, cheld, nc, texts)?.getattr("dtype")?;
        if !values.getattr("dtype")?.eq(&dtype)? {
            values = values.call_method1("astype", (dtype,))?;
        }
        out.push(values);
    }
    Ok(out)
}
