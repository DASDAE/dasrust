//! Selection at the edge: a caller's selectors resolved to names, their
//! values typed as the index types the columns they meet, and turned into
//! the engine's predicates and log. Name resolution and value coercion are
//! dascore's own helpers, so every refusal is dascore's.

use std::collections::HashSet;
use std::sync::Arc;

use daso3_core::catalog::pred::{
    AttrPred, AttrTest, CoordPred, CoordRange, CoordTest, Pred, Span, Typed, Value,
};
use daso3_core::catalog::replay::{Amount, Offset, Rel, Sel, Selection};
use daso3_core::catalog::view::Meta;
use daso3_core::relation::defs::Bound as End;
use daso3_core::relation::{Family, Kind};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySet, PyString, PyTuple};

use super::{State, dascore_error, spool_of, state};

/// The names a base's selectors resolve against.
pub struct Names {
    pub attrs: Vec<String>,
    pub coords: Vec<String>,
    pub meta: Meta,
}

impl Names {
    pub fn of(py: Python<'_>, s: &State) -> PyResult<Names> {
        let meta = s.engine(py, |v| v.base.meta())?;
        let mut attrs: Vec<String> = vec![];
        for a in &meta.attrs {
            if !attrs.iter().any(|x| **x == *a.name) {
                attrs.push(a.name.to_string());
            }
        }
        let mut coords: Vec<String> = vec![];
        for c in &meta.coords {
            let stateable = c.dtype.as_deref().is_some_and(stateable_dtype);
            if stateable && !coords.iter().any(|x| **x == *c.name) {
                coords.push(c.name.to_string());
            }
        }
        Ok(Names {
            attrs,
            coords,
            meta,
        })
    }

    fn attr_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        let names: Vec<&str> = self
            .attrs
            .iter()
            .map(String::as_str)
            .chain(["source_path"])
            .collect();
        PySet::new(py, names)
    }

    fn coord_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        PySet::new(py, &self.coords)
    }
}

/// Whether a coordinate dtype has an envelope a query can meet.
fn stateable_dtype(dtype: &str) -> bool {
    let d = dtype.trim_start_matches(['<', '>', '|', '=']);
    !(d.is_empty() || d.starts_with("bool") || d == "?" || d == "b1")
}

/// A dascore TypedValue as the engine's value.
fn typed_in(t: &Bound<'_, PyAny>) -> PyResult<Typed> {
    let kind: String = t.getattr("kind")?.extract()?;
    let v = t.getattr("value")?;
    let (kind, value) = match kind.as_str() {
        "num" => (Kind::Num, Value::Num(v.extract()?)),
        "str" => (Kind::Str, Value::Str(Arc::from(v.extract::<String>()?))),
        "bool" => (Kind::Bool, Value::Bool(v.extract()?)),
        "time" => (Kind::Time, Value::Ticks(v.extract()?)),
        _ => (Kind::Dur, Value::Ticks(v.extract()?)),
    };
    Ok(Typed { kind, value })
}

fn value_of(kind: Kind, v: &Bound<'_, PyAny>) -> PyResult<Value> {
    Ok(match kind {
        Kind::Num => Value::Num(v.extract()?),
        Kind::Str => Value::Str(Arc::from(v.extract::<String>()?)),
        Kind::Bool => Value::Bool(v.extract()?),
        Kind::Time | Kind::Dur => Value::Ticks(v.extract()?),
    })
}

/// One attr selector as a predicate, as dascore's `build_attr_clause`
/// reads it.
fn attr_pred(
    py: Python<'_>,
    s: &State,
    names: &Names,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<AttrPred> {
    let query = py.import("dascore.io.index.query")?;
    let rows: Vec<_> = names
        .meta
        .attrs
        .iter()
        .filter(|a| &*a.name == name)
        .collect();
    let (kinds, units): (Vec<String>, Vec<(String, Option<String>)>) = if name == "source_path" {
        (vec!["str".into()], vec![])
    } else {
        if rows.is_empty() {
            let msg = format!("'{name}' is not an attribute of any patch in this spool.");
            return Err(dascore_error(py, "InvalidSpoolQueryError", msg));
        }
        let units = rows
            .iter()
            .map(|a| {
                let u = a.units.as_deref().map(|u| u.to_string());
                let u = match u {
                    Some(u) => python!(py, "dascore.utils.misc", "stated_units")?
                        .call1((u,))?
                        .extract::<Option<String>>()?,
                    None => None,
                };
                Ok((a.kind.to_string(), u))
            })
            .collect::<PyResult<Vec<_>>>()?;
        (rows.iter().map(|a| a.kind.to_string()).collect(), units)
    };
    let kind_set = PySet::new(py, &kinds)?;
    let unit_of = |k: &str| {
        units
            .iter()
            .find(|(x, _)| x == k)
            .and_then(|(_, u)| u.clone())
    };
    let name_s = PyString::new(py, name);
    let pattern = python!(py, "re", "Pattern")?;
    let test = if value.is_instance(pattern)? {
        if !kinds.iter().any(|k| k == "str") {
            AttrTest::Nothing
        } else {
            let texts = s.distinct_texts(py, name)?;
            let mut matched = HashSet::new();
            for t in texts {
                if value.call_method1("search", (&t,))?.is_truthy()? {
                    matched.insert(Arc::from(t.as_str()));
                }
            }
            AttrTest::Pattern(Arc::new(matched))
        }
    } else if python!(py, "dascore.utils.misc", "is_range")?
        .call1((value,))?
        .is_truthy()?
    {
        let mut probe = None;
        for x in value.try_iter()? {
            let x = x?;
            if !x.is_none() && !x.is(py.Ellipsis()) {
                probe = Some(query.getattr("_coerce_scalar")?.call1((x, &kind_set))?);
                break;
            }
        }
        let target = match &probe {
            Some(p) => unit_of(&p.getattr("kind")?.extract::<String>()?),
            None => None,
        };
        let out = query
            .getattr("_range_bounds")?
            .call1((value, &kind_set, target, &name_s))?;
        let kind: String = out.get_item(0)?.extract()?;
        if !kinds.contains(&kind) {
            AttrTest::Nothing
        } else {
            let k = Kind::parse(&kind).unwrap_or(Kind::Str);
            let bound = |i: usize| -> PyResult<Option<Value>> {
                let b = out.get_item(i)?;
                if b.is_none() {
                    Ok(None)
                } else {
                    value_of(k, &b).map(Some)
                }
            };
            AttrTest::Range {
                kind: k,
                lo: bound(1)?,
                hi: bound(2)?,
            }
        }
    } else if query
        .getattr("_is_collection")?
        .call1((value,))?
        .is_truthy()?
    {
        let mut items = vec![];
        for v in value.try_iter()? {
            let typed = query.getattr("_coerce_scalar")?.call1((v?, &kind_set))?;
            let kind: String = typed.getattr("kind")?.extract()?;
            if !kinds.contains(&kind) {
                continue;
            }
            let converted =
                query
                    .getattr("_to_target_unit")?
                    .call1((&typed, unit_of(&kind), &name_s))?;
            let k = Kind::parse(&kind).unwrap_or(Kind::Str);
            items.push(Typed {
                kind: k,
                value: value_of(k, &converted)?,
            });
        }
        if items.is_empty() {
            AttrTest::Nothing
        } else {
            AttrTest::In(items)
        }
    } else if value
        .cast::<PyString>()
        .is_ok_and(|v| v.to_str().is_ok_and(|t| t.contains(['*', '?', '['])))
    {
        if !kinds.iter().any(|k| k == "str") {
            AttrTest::Nothing
        } else {
            AttrTest::Glob(Arc::from(value.extract::<String>()?))
        }
    } else {
        let typed = query.getattr("_coerce_scalar")?.call1((value, &kind_set))?;
        let kind: String = typed.getattr("kind")?.extract()?;
        if !kinds.contains(&kind) {
            AttrTest::Nothing
        } else {
            let converted =
                query
                    .getattr("_to_target_unit")?
                    .call1((&typed, unit_of(&kind), &name_s))?;
            let mut t = typed_in(&typed)?;
            t.value = value_of(t.kind, &converted)?;
            AttrTest::Eq(t)
        }
    };
    Ok(AttrPred {
        name: Arc::from(name),
        test,
    })
}

/// A coordinate range's bounds and units, typed against the coordinate's
/// stored kinds: candidacy as SQL converts them, and the replay as the
/// loaded patch will.
struct Range {
    family: Family,
    candidacy: CoordRange,
    replay: CoordRange,
}

fn family_of(kind: &str) -> Option<Family> {
    Some(match kind {
        "num" => Family::Num,
        "time" => Family::Time,
        "dur" => Family::Dur,
        "str" => Family::Str,
        _ => return None,
    })
}

fn bound_of(family: Family, v: &Bound<'_, PyAny>) -> PyResult<Option<End>> {
    if v.is_none() {
        return Ok(None);
    }
    Ok(Some(match family {
        Family::Num => End::Num(v.extract()?),
        Family::Time | Family::Dur => End::Ticks(v.extract()?),
        Family::Str => End::Str(Arc::from(v.extract::<String>()?)),
    }))
}

/// The units a coordinate is stored under, as the index states them.
fn stored_units(py: Python<'_>, names: &Names, name: &str) -> PyResult<Vec<Option<String>>> {
    let mut out = vec![];
    for c in names.meta.coords.iter().filter(|c| &*c.name == name) {
        let u = match &c.units {
            Some(u) => python!(py, "dascore.utils.misc", "stated_units")?
                .call1((u.as_ref(),))?
                .extract::<Option<String>>()?,
            None => None,
        };
        if !out.contains(&u) {
            out.push(u);
        }
    }
    Ok(out)
}

fn convertible(py: Python<'_>, to: &str, from: &str) -> PyResult<bool> {
    let units = py.import("dascore.units")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("to_units", to)?;
    kwargs.set_item("from_units", from)?;
    match units.getattr("convert_units")?.call((1.0,), Some(&kwargs)) {
        Ok(_) => Ok(true),
        Err(e)
            if e.is_instance(
                py,
                &python!(py, "dascore.exceptions", "UnitError")?
                    .cast::<pyo3::types::PyType>()?
                    .clone(),
            ) =>
        {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

fn convert(py: Python<'_>, value: &Bound<'_, PyAny>, to: &str, from: &str) -> PyResult<Py<PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("to_units", to)?;
    kwargs.set_item("from_units", from)?;
    Ok(py
        .import("dascore.units")?
        .getattr("convert_units")?
        .call((value,), Some(&kwargs))?
        .unbind())
}

fn coord_range(
    py: Python<'_>,
    names: &Names,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Range> {
    let query = py.import("dascore.io.index.query")?;
    let mut kinds: Vec<String> = vec![];
    for c in names.meta.coords.iter().filter(|c| &*c.name == name) {
        if !kinds.contains(&c.kind.to_string()) {
            kinds.push(c.kind.to_string());
        }
    }
    if kinds.is_empty() {
        kinds = vec!["time".into(), "num".into(), "str".into()];
    }
    let kind_set = PySet::new(py, &kinds)?;
    let out = query.getattr("_range_bounds")?.call1((value, &kind_set))?;
    let kind: String = out.get_item(0)?.extract()?;
    if kind == "bool" {
        // dascore's clause builder has no column for booleans
        return Err(pyo3::exceptions::PyKeyError::new_err("bool"));
    }
    let family = family_of(&kind).ok_or_else(|| {
        dascore_error(
            py,
            "InvalidSpoolQueryError",
            format!(
                "Cannot use {} as a spool query value.",
                value.repr().map(|r| r.to_string()).unwrap_or_default()
            ),
        )
    })?;
    let lo = out.get_item(1)?;
    let hi = out.get_item(2)?;
    let typed: Vec<Bound<'_, PyAny>> = out.get_item(3)?.extract()?;
    let native = Span {
        lo: bound_of(family, &lo)?,
        hi: bound_of(family, &hi)?,
    };
    // the units of the bounds that carry some
    let mut query_units: Vec<String> = vec![];
    for t in &typed {
        if let Some(u) = t.getattr("units")?.extract::<Option<String>>()? {
            if !query_units.contains(&u) {
                query_units.push(u);
            }
        }
    }
    if query_units.is_empty() {
        let range = CoordRange {
            family,
            native,
            by_unit: None,
        };
        return Ok(Range {
            family,
            candidacy: range.clone(),
            replay: range,
        });
    }
    let first = query_units[0].clone();
    for other in &query_units[1..] {
        convert(py, &1.0f64.into_pyobject(py)?.into_any(), &first, other)?;
    }
    let stored = stored_units(py, names, name)?;
    let mut compatible: Vec<String> = vec![];
    for u in stored.iter().flatten() {
        if convertible(py, u, &first)? && !compatible.contains(u) {
            compatible.push(u.clone());
        }
    }
    compatible.sort();
    if compatible.is_empty() && !stored.contains(&None) {
        let msg = format!("Coordinate '{name}' has no units compatible with '{first}'.");
        return Err(dascore_error(py, "UnitError", msg));
    }
    // each side's bound with the units it carries, in (lo, hi) order
    let mut sides: Vec<(bool, Bound<'_, PyAny>, Option<String>)> = vec![];
    for (is_lo, b) in [(true, &lo), (false, &hi)] {
        if b.is_none() {
            continue;
        }
        let units: Option<String> = typed[sides.len()].getattr("units")?.extract()?;
        sides.push((is_lo, b.clone(), units));
    }
    let mut by_unit = vec![];
    for unit in &compatible {
        let mut span = Span { lo: None, hi: None };
        for (is_lo, b, units) in &sides {
            let v = match units {
                None => b.clone().unbind(),
                Some(u) => convert(py, b, unit, u)?,
            };
            let v = bound_of(family, v.bind(py))?;
            if *is_lo {
                span.lo = v;
            } else {
                span.hi = v;
            }
        }
        by_unit.push((Arc::from(unit.as_str()), span));
    }
    let candidacy = CoordRange {
        family,
        native: native.clone(),
        by_unit: Some(by_unit),
    };
    // the load reads the range per row unit as dascore's canonical form
    let canonical = python!(py, "dascore.utils.misc", "_canonical_range")?.call1((value,))?;
    let replay = if canonical.is_none() {
        candidacy.clone()
    } else {
        let magnitudes: Vec<Option<f64>> = canonical.getattr("magnitudes")?.extract()?;
        let span = |m: Vec<Option<f64>>| Span {
            lo: m[0].map(End::Num),
            hi: m[1].map(End::Num),
        };
        let mut by_unit = vec![];
        for unit in &compatible {
            let m: Vec<Option<f64>> = canonical
                .call_method1("magnitudes_in", (unit,))?
                .extract()?;
            by_unit.push((Arc::from(unit.as_str()), span(m)));
        }
        CoordRange {
            family,
            native: span(magnitudes),
            by_unit: Some(by_unit),
        }
    };
    Ok(Range {
        family,
        candidacy,
        replay,
    })
}

/// Select as dascore's `Spool.select` does, without an inventory.
#[pyfunction]
#[pyo3(signature = (spool, *, _attrs=None, _coords=None, samples=false, relative=false, **kwargs))]
pub fn spool_select<'py>(
    spool: &Bound<'py, PyAny>,
    _attrs: Option<&Bound<'py, PyAny>>,
    _coords: Option<&Bound<'py, PyAny>>,
    samples: bool,
    relative: bool,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let s = s.get();
    let names = Names::of(py, s)?;
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    refuse_windows(py, &names, _coords, &kwargs)?;
    let call = PyDict::new(py);
    call.set_item("_attrs", _attrs)?;
    call.set_item("_coords", _coords)?;
    for (k, v) in kwargs.iter() {
        call.set_item(k, v)?;
    }
    let resolve = python!(py, "dascore.io.index.query", "resolve_query")?;
    let q = resolve.call((names.attr_set(py)?, names.coord_set(py)?), Some(&call))?;
    let attrs = q.getattr("attrs")?.cast_into::<PyDict>()?;
    let coords = q.getattr("coords")?.cast_into::<PyDict>()?;
    let mut spec = s.view.spec.clone();
    let mut residuals: Vec<Bound<'_, PyAny>> = s.residuals.bind(py).iter().collect();
    if samples {
        if !attrs.is_empty() {
            let mut keys: Vec<String> = attrs.keys().extract()?;
            keys.sort();
            let shown: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
            let msg = format!(
                "samples=True selections are coordinate-only; got attrs [{}].",
                shown.join(", ")
            );
            return Err(dascore_error(py, "InvalidSpoolQueryError", msg));
        }
        let mut sel = vec![];
        for (k, v) in coords.iter() {
            sel.push((
                Arc::from(k.extract::<String>()?.as_str()),
                sample_sel(py, &v)?,
            ));
        }
        spec.log.push(Selection {
            coords: sel,
            samples: true,
            relative,
        });
        residuals.push(
            PyTuple::new(
                py,
                [
                    coords.copy()?.into_any(),
                    true.into_pyobject(py)?.to_owned().into_any(),
                    relative.into_pyobject(py)?.to_owned().into_any(),
                ],
            )?
            .into_any(),
        );
        let out = s.derive(py, spec, Some(PyTuple::new(py, residuals)?.unbind()));
        return spool_of(spool, out);
    }
    // dascore judges selector values only when the rows are asked for
    let mut failed = None;
    for (k, v) in attrs.iter() {
        let name: String = k.extract()?;
        match attr_pred(py, s, &names, &name, &v) {
            Ok(p) => spec.preds.push(Pred::Attr(p)),
            Err(e) => {
                failed.get_or_insert(e);
            }
        }
    }
    if relative && !coords.is_empty() {
        let mut sel = vec![];
        for (k, v) in coords.iter() {
            let name: String = k.extract()?;
            let kinds: Vec<&str> = names
                .meta
                .coords
                .iter()
                .filter(|c| *c.name == *name)
                .map(|c| &*c.kind)
                .collect();
            if !kinds.is_empty() && kinds.iter().all(|k| *k == "str") {
                let msg =
                    format!("String coordinate '{name}' does not support relative selection.");
                return Err(dascore_error(py, "InvalidSpoolQueryError", msg));
            }
            let not_str = kinds.contains(&"str");
            let units = relative_units(py, &names, &name, &v)?;
            spec.preds.push(Pred::Coord(CoordPred {
                name: Arc::from(name.as_str()),
                test: CoordTest::Exists { not_str, units },
            }));
            sel.push((
                Arc::from(name.as_str()),
                relative_sel(py, &names, &name, &v)?,
            ));
        }
        spec.log.push(Selection {
            coords: sel,
            samples: false,
            relative: true,
        });
        residuals.push(
            PyTuple::new(
                py,
                [
                    coords.copy()?.into_any(),
                    false.into_pyobject(py)?.to_owned().into_any(),
                    true.into_pyobject(py)?.to_owned().into_any(),
                ],
            )?
            .into_any(),
        );
        let mut out = s.derive(py, spec, Some(PyTuple::new(py, residuals)?.unbind()));
        if let Some(e) = failed {
            out.failed
                .get_or_insert_with(|| Arc::new(e.value(py).clone().into_any().unbind()));
        }
        return spool_of(spool, out);
    }
    if !coords.is_empty() {
        let residual = PyDict::new(py);
        let mut sel = vec![];
        for (k, v) in coords.iter() {
            let name: String = k.extract()?;
            let range = match coord_range(py, &names, &name, &v) {
                Ok(r) => r,
                Err(e) => {
                    failed.get_or_insert(e);
                    continue;
                }
            };
            spec.preds.push(Pred::Coord(CoordPred {
                name: Arc::from(name.as_str()),
                test: CoordTest::Overlap(range.candidacy),
            }));
            let _ = range.family;
            sel.push((Arc::from(name.as_str()), Sel::Range(range.replay)));
            let numeric = names
                .meta
                .coords
                .iter()
                .any(|c| *c.name == *name && &*c.kind == "num");
            let canonical = if numeric {
                python!(py, "dascore.utils.misc", "_canonical_range")?.call1((&v,))?
            } else {
                py.None().into_bound(py)
            };
            residual.set_item(&k, if canonical.is_none() { v } else { canonical })?;
        }
        spec.log.push(Selection {
            coords: sel,
            samples: false,
            relative: false,
        });
        residuals.push(
            PyTuple::new(
                py,
                [
                    residual.into_any(),
                    false.into_pyobject(py)?.to_owned().into_any(),
                    false.into_pyobject(py)?.to_owned().into_any(),
                ],
            )?
            .into_any(),
        );
    }
    let mut out = s.derive(py, spec, Some(PyTuple::new(py, residuals)?.unbind()));
    if let Some(e) = failed {
        out.failed
            .get_or_insert_with(|| Arc::new(e.value(py).clone().into_any().unbind()));
    }
    spool_of(spool, out)
}

/// The units a relative range's bounds constrain its coordinate to: None
/// for none, else the stored units compatible (empty: only unitless rows).
fn relative_units(
    py: Python<'_>,
    names: &Names,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<Arc<str>>>> {
    let is_range = python!(py, "dascore.utils.misc", "is_range")?
        .call1((value,))?
        .is_truthy()?;
    if !is_range {
        return Ok(None);
    }
    let bounds = python!(py, "dascore.io.index.query", "_dimensional_bounds")?.call1((value,))?;
    let bounds: Vec<Bound<'_, PyAny>> = bounds.extract()?;
    let stored = stored_units(py, names, name)?;
    if bounds.is_empty() || stored.is_empty() {
        return Ok(None);
    }
    let first: String = bounds[0].getattr("units")?.extract()?;
    for b in &bounds[1..] {
        let u: String = b.getattr("units")?.extract()?;
        convert(py, &1.0f64.into_pyobject(py)?.into_any(), &first, &u)?;
    }
    let mut compatible = vec![];
    for u in stored.iter().flatten() {
        if convertible(py, u, &first)? {
            compatible.push(Arc::from(u.as_str()));
        }
    }
    if compatible.is_empty() && !stored.contains(&None) {
        let msg = format!("Coordinate '{name}' has no units compatible with '{first}'.");
        return Err(dascore_error(py, "UnitError", msg));
    }
    compatible.sort();
    Ok(Some(compatible))
}

/// A sample selector as the envelopes follow it.
fn sample_sel(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Sel> {
    let is_range = python!(py, "dascore.utils.misc", "is_range")?
        .call1((value,))?
        .is_truthy()?;
    if !is_range {
        return Ok(Sel::Opaque);
    }
    let mut ends = vec![];
    for x in value.try_iter()? {
        let x = x?;
        if x.is_none() || x.is(py.Ellipsis()) {
            ends.push(None);
        } else if x.is_instance(&python!(py, "numbers", "Integral")?.clone())?
            && !x.is_instance_of::<pyo3::types::PyBool>()
        {
            ends.push(Some(x.extract::<i64>()?));
        } else {
            return Ok(Sel::Opaque);
        }
    }
    if ends.len() != 2 {
        return Ok(Sel::Opaque);
    }
    Ok(Sel::Samples(ends[0], ends[1]))
}

/// Refuse an explicit-window selection, which daso3 does not make yet.
fn refuse_windows(
    py: Python<'_>,
    names: &Names,
    coords: Option<&Bound<'_, PyAny>>,
    kwargs: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let looks = python!(py, "dascore.utils.explicit_ranges", "looks_explicit")?;
    let mut items: Vec<(String, Bound<'_, PyAny>)> = vec![];
    for (k, v) in kwargs.iter() {
        items.push((k.extract()?, v));
    }
    if let Some(c) = coords.and_then(|c| c.cast::<PyDict>().ok()) {
        for (k, v) in c.iter() {
            items.push((k.str()?.extract()?, v));
        }
    }
    for (name, value) in items {
        let coordinate = names.coords.contains(&name) && !names.attrs.contains(&name);
        let empty = value.cast::<PyList>().is_ok_and(|l| l.is_empty())
            || value.cast::<PyTuple>().is_ok_and(|t| t.is_empty());
        if coordinate && !empty && looks.call1((&value,))?.is_truthy()? {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "daso3's Spool does not implement explicit-window select.",
            ));
        }
    }
    Ok(())
}

/// The spool without the patches an attr selection keeps.
#[pyfunction]
#[pyo3(signature = (spool, *, _attrs=None, _coords=None, samples=false, relative=false, **kwargs))]
pub fn spool_unselect<'py>(
    spool: &Bound<'py, PyAny>,
    _attrs: Option<&Bound<'py, PyAny>>,
    _coords: Option<&Bound<'py, PyAny>>,
    samples: bool,
    relative: bool,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    if samples || relative {
        let msg = "Spool.unselect does not support samples or relative selections.";
        return Err(dascore_error(py, "ParameterError", msg));
    }
    let s = state(spool)?;
    let names = Names::of(py, s.get())?;
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    let pd = py.import("dascore.utils.pd")?;
    let call = PyDict::new(py);
    call.set_item("_attrs", _attrs)?;
    call.set_item("_coords", _coords)?;
    call.set_item("kwargs", &kwargs)?;
    let out = pd
        .getattr("resolve_selector_namespaces")?
        .call((names.attr_set(py)?, names.coord_set(py)?), Some(&call))?;
    let attrs = out.get_item(0)?.cast_into::<PyDict>()?;
    let coords = out.get_item(1)?.cast_into::<PyDict>()?;
    if !coords.is_empty() {
        let mut keys: Vec<String> = coords.keys().extract()?;
        keys.sort();
        let shown: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
        let msg = format!(
            "[{}] name coordinates of the patches themselves, which unselect cannot take: \
             removing a range means cutting every patch into the pieces outside it rather \
             than choosing between patches. Select the ranges to keep instead, or use \
             Patch.unselect on each patch. The coordinates an inventory defines along the \
             fiber are different -- removing one of those chooses channels.",
            shown.join(", ")
        );
        return Err(dascore_error(py, "InvalidSpoolQueryError", msg));
    }
    let stated = PyDict::new(py);
    for (k, v) in attrs.iter() {
        if !v.is_none() && !v.is(py.Ellipsis()) {
            stated.set_item(k, v)?;
        }
    }
    if stated.is_empty() {
        let requested = pd
            .getattr("requested_selector_names")?
            .call1((_attrs, _coords, &kwargs))?;
        let requested: Vec<String> = python!(py, "builtins", "sorted")?
            .call1((requested,))?
            .extract()?;
        let shown = if requested.is_empty() {
            "nothing".to_string()
        } else {
            let items: Vec<String> = requested.iter().map(|k| format!("'{k}'")).collect();
            format!("[{}]", items.join(", "))
        };
        let msg = format!(
            "unselect needs something to remove; {shown} names no selection. Naming nothing \
             could mean the whole spool (the complement of selecting all of it) or none of \
             it, so it says neither."
        );
        return Err(dascore_error(py, "ParameterError", msg));
    }
    let select_kwargs = PyDict::new(py);
    select_kwargs.set_item("_attrs", &stated)?;
    let matched = spool.getattr("select")?.call((), Some(&select_kwargs))?;
    let matched = state(&matched)?;
    matched.get().check(py)?;
    s.get().check(py)?;
    let drop: HashSet<i64> = matched
        .get()
        .engine(py, |v| v.ordered_ids())?
        .into_iter()
        .collect();
    let ids = s.get().engine(py, |v| v.ordered_ids())?;
    if !ids.iter().any(|x| drop.contains(x)) {
        return Ok(spool.clone());
    }
    let kept: Vec<i64> = ids.into_iter().filter(|x| !drop.contains(x)).collect();
    let mut spec = s.get().view.spec.clone();
    spec.ids = Some(Arc::new(kept));
    spool_of(spool, s.get().derive(py, spec, None))
}

/// A relative range as the envelopes resolve it, a quantity's magnitude
/// converted once per stored unit of the coordinate.
fn relative_sel(
    py: Python<'_>,
    names: &Names,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Sel> {
    let is_range = python!(py, "dascore.utils.misc", "is_range")?
        .call1((value,))?
        .is_truthy()?;
    if !is_range {
        return Ok(Sel::Opaque);
    }
    let ends: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    if ends.len() != 2 {
        return Ok(Sel::Opaque);
    }
    let stored = stored_units(py, names, name)?;
    Ok(Sel::Relative(
        relative_end(py, &stored, &ends[0])?,
        relative_end(py, &stored, &ends[1])?,
    ))
}

/// A number of seconds as nanoseconds, as dascore's `to_timedelta64`
/// gives them; None where it refuses.
fn seconds_ticks(py: Python<'_>, x: &Bound<'_, PyAny>) -> Option<i64> {
    python!(py, "dascore.utils.time", "to_timedelta64")
        .ok()?
        .call1((x,))
        .and_then(|t| t.call_method1("astype", ("int64",)))
        .and_then(|t| t.extract::<i64>())
        .ok()
}

/// One end of a relative range, as dascore's `_relative_bound` reads it.
fn relative_end(py: Python<'_>, stored: &[Option<String>], x: &Bound<'_, PyAny>) -> PyResult<Rel> {
    if x.is_none() || x.is(py.Ellipsis()) {
        return Ok(Rel::Open);
    }
    if x.hasattr("units")? {
        let percent = python!(py, "dascore.units", "is_percent")?
            .call1((x,))?
            .is_truthy()?;
        let Ok(magnitude) = x.getattr("magnitude")?.extract::<f64>() else {
            return Ok(Rel::Unresolved);
        };
        if percent {
            return Ok(Rel::Percent(magnitude));
        }
        let units = x.getattr("units")?.str()?.to_string();
        let mag = magnitude.into_pyobject(py)?.into_any();
        let ticks = convert(py, &mag, "s", &units)
            .ok()
            .and_then(|s| seconds_ticks(py, s.bind(py)));
        let mut by_unit = vec![];
        for u in stored.iter().flatten() {
            if let Ok(m) = convert(py, &mag, u, &units).and_then(|m| m.extract::<f64>(py)) {
                by_unit.push((Arc::from(u.as_str()), m));
            }
        }
        return Ok(Rel::Offset(Offset {
            from_start: magnitude >= 0.0,
            finite: magnitude.is_finite(),
            amount: Amount::Quantity { ticks, by_unit },
        }));
    }
    let isnull = python!(py, "pandas", "isnull")?.call1((x,))?;
    if isnull.is_instance_of::<pyo3::types::PyBool>() && isnull.is_truthy()? {
        return Ok(Rel::Open);
    }
    let Ok(num) = python!(py, "dascore.utils.time", "to_float")?
        .call1((x,))
        .and_then(|f| f.extract::<f64>())
    else {
        return Ok(Rel::Unresolved);
    };
    let duration = x.is_instance(python!(py, "numpy", "timedelta64")?)?
        || x.is_instance(python!(py, "datetime", "timedelta")?)?;
    let amount = if duration {
        match seconds_ticks(py, x) {
            Some(t) => Amount::Duration(t),
            None => return Ok(Rel::Unresolved),
        }
    } else if x.is_instance(&python!(py, "numbers", "Real")?.clone())? {
        Amount::Number {
            num,
            ticks: seconds_ticks(py, x),
        }
    } else {
        return Ok(Rel::Unresolved);
    };
    Ok(Rel::Offset(Offset {
        from_start: num >= 0.0,
        finite: num.is_finite(),
        amount,
    }))
}
