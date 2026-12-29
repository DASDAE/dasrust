//! Selection at the edge: a caller's selectors resolved to names, their
//! values typed as the index types the columns they meet, and turned into
//! the engine's predicates and log. Name resolution is dascore's own
//! helper; values coerce as `crate::typed` does, refusing as dascore does.

use std::sync::Arc;

use dasrust_core::catalog::frame;
use dasrust_core::catalog::pred::{
    AttrPred, AttrTest, CoordPred, CoordRange, CoordTest, Pred, Span, Typed, Value, flags_refused,
};
use dasrust_core::catalog::replay::{Amount, Offset, Rel, Sel, Selection};
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::catalog::view::{CoordMeta, Meta};
use dasrust_core::index::records::Value as Coerced;
use dasrust_core::relation::defs::Bound as End;
use dasrust_core::relation::{Family, Kind};
use dasrust_core::values::Num;
use dasrust_core::values::glob::Glob;
use dasrust_core::values::text::py_list;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyFloat, PySet, PyString, PyTuple};

use super::labels::names_labels;
use super::report::{convert, convertible};
use super::residuals::residual;
use super::{Source, State, spool_of, state};
use crate::edge::{is_duration, no_durations};
use crate::errors::dascore;
use crate::helpers::{is_collection, is_range};
use crate::py::is_int;
use crate::typed::to_target_unit;
use crate::typed::{Target, as_durations, coerce_scalar, dimensional_bounds, range_bounds};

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
            let stateable = c.dtype.as_deref().is_some_and(frame::stateable);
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

    /// Whether they are those of a spool that has no patches and can get
    /// none, as a folder can: it knows no name, so none is misspelt.
    fn of_none(&self, spool: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.meta.attrs.is_empty()
            && self.meta.coords.is_empty()
            && !matches!(state(spool)?.get().source, Source::Directory(_))
            && spool.is_empty()?)
    }

    /// The names, those a call asks about among them where the spool can
    /// have no patches.
    pub(super) fn taking(
        mut self,
        spool: &Bound<'_, PyAny>,
        (attrs, coords): (Option<&Bound<'_, PyAny>>, Option<&Bound<'_, PyAny>>),
        kwargs: &Bound<'_, PyDict>,
    ) -> PyResult<Names> {
        if self.of_none(spool)? {
            self.coords = requested((attrs, coords), kwargs)?;
            self.attrs.clone_from(&self.coords);
        }
        Ok(self)
    }

    pub(super) fn attr_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        let names: Vec<&str> = self
            .attrs
            .iter()
            .map(String::as_str)
            .chain(["source_path"])
            .collect();
        PySet::new(py, names)
    }

    pub(super) fn coord_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        PySet::new(py, &self.coords)
    }

    /// The coordinates some patch holds as text, which labels select.
    fn texts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PySet>> {
        let text = self.meta.coords.iter().filter(|c| &*c.kind == "str");
        PySet::new(py, text.map(|c| &*c.name))
    }

    /// A text coordinate's selector as `select` reads it, a list of two
    /// numbers as a range; refused where `select` refuses it.
    pub(super) fn coord_query<'py>(
        name: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = name.py();
        let (one, asked) = (PyDict::new(py), PyDict::new(py));
        one.set_item(name, value)?;
        asked.set_item("_coords", one)?;
        let labels = PyCFunction::new_closure(py, None, None, |_, _| true)?;
        let known = (PySet::empty(py)?, PySet::new(py, [name])?, labels);
        python!(py, "dasrust._borrowed", "resolve_query")?
            .call(known, Some(&asked))?
            .getattr("coords")?
            .get_item(name)
    }

    /// Whether a name is that of a coordinate alone whose labels no
    /// selection takes, booleans.
    fn flags(&self, name: &str) -> bool {
        let known = self.attrs.iter().chain(&self.coords).any(|x| x == name);
        !known && self.meta.coords.iter().any(|c| &*c.name == name)
    }

    /// Whether every patch that holds a coordinate holds it as text.
    pub(super) fn is_text(&self, name: &str) -> bool {
        let mut held = (self.meta.coords.iter())
            .filter(|c| &*c.name == name)
            .peekable();
        held.peek().is_some() && held.all(|c| &*c.kind == "str")
    }

    /// Whether a coordinate is held as durations alone; None where text or
    /// both kinds are held, or nothing.
    fn durations(&self, name: &str) -> Option<bool> {
        let mut held = self.meta.coords.iter().filter(|c| &*c.name == name);
        let is = |c: &CoordMeta| {
            (&*c.kind != "str").then(|| &*c.kind == "time" && c.relative == Some(true))
        };
        let first = is(held.next()?)?;
        held.all(|c| is(c) == Some(first)).then_some(first)
    }

    /// The kind of label every patch that holds a coordinate holds it as.
    fn one_kind(&self, name: &str) -> Option<&str> {
        let mut held = self.meta.coords.iter().filter(|c| &*c.name == name);
        let first = &*held.next()?.kind;
        held.all(|c| &*c.kind == first).then_some(first)
    }

    /// The names, with the attrs an inventory could state besides.
    pub(super) fn widened(&self, selectable: &Bound<'_, PyAny>) -> PyResult<Names> {
        let mut attrs = self.attrs.clone();
        for name in selectable.try_iter()? {
            let name: String = name?.extract()?;
            if !attrs.contains(&name) {
                attrs.push(name);
            }
        }
        Ok(Names {
            attrs,
            coords: self.coords.clone(),
            meta: self.meta.clone(),
        })
    }
}

/// The names a call asks about (`requested_selector_names`).
fn requested(
    (attrs, coords): (Option<&Bound<'_, PyAny>>, Option<&Bound<'_, PyAny>>),
    kwargs: &Bound<'_, PyDict>,
) -> PyResult<Vec<String>> {
    let names = python!(
        kwargs.py(),
        "dascore.extensions",
        "requested_selector_names"
    )?;
    let names = names.call1((attrs, coords, kwargs))?;
    names.try_iter()?.map(|x| x?.extract()).collect()
}

/// Any names asked of a spool without patches leave it as it is; a malformed
/// query is refused.
fn of_no_patches<'py>(
    spool: &Bound<'py, PyAny>,
    (attrs, coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    whole: bool,
    kwargs: &Bound<'py, PyDict>,
    names: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let names = PySet::new(py, names)?;
    let call = PyDict::new(py);
    call.set_item("_attrs", attrs)?;
    call.set_item("_coords", coords)?;
    call.set_item("kwargs", kwargs)?;
    let split = python!(py, "dascore.extensions", "resolve_selector_namespaces")?
        .call((&names, &names), Some(&call))?;
    let looks = python!(py, "dasrust._borrowed", "looks_explicit")?;
    let mut explicit = false;
    for side in split.try_iter()? {
        for value in side?.call_method0("values")?.try_iter()? {
            explicit |= looks.call1((value?,))?.is_truthy()?;
        }
    }
    if explicit && !whole {
        let msg = "Explicit ranges require samples=False and relative=False.";
        return Err(dascore(py, "ParameterError", msg));
    }
    if explicit {
        super::windows::parsed(&split.get_item(1)?.cast_into()?)?;
    }
    Ok(spool.clone())
}

/// The refusal of an operation text has no values for (`_reject_string_coords`).
fn no_offsets(py: Python<'_>, name: &str, operation: &str) -> PyErr {
    let msg = format!(
        "String coordinate '{name}' does not support {operation} selection. Pass a label, a \
         pattern such as 'HH*', or an array of labels; samples=True selects by position."
    );
    dascore(py, "InvalidSpoolQueryError", msg)
}

/// Whether a selector is a range of anything but text (`number_ranges`).
pub(super) fn number_range(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !is_range(value)? {
        return Ok(false);
    }
    let mut ends = value.try_iter()?;
    Ok(!ends.any(|x| x.is_ok_and(|x| x.is_instance_of::<PyString>())))
}

fn value_of(v: Coerced) -> Value {
    match v {
        Coerced::Num(x) => Value::Num(x),
        Coerced::Str(s) => Value::Str(Arc::from(s)),
        Coerced::Bool(b) => Value::Bool(b),
        Coerced::Ticks(t) => Value::Ticks(t),
    }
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
    let rows: Vec<_> = names
        .meta
        .attrs
        .iter()
        .filter(|a| &*a.name == name)
        .collect();
    let mut kinds: Vec<Kind> = vec![];
    // the unit each kind's values compare in: its first row's
    let mut units: Vec<(Kind, Option<String>)> = vec![];
    if name == "source_path" {
        kinds.push(Kind::Str);
    } else if rows.is_empty() {
        let msg = format!("'{name}' is not an attribute of any patch in this spool.");
        return Err(dascore(py, "InvalidSpoolQueryError", msg));
    } else {
        for a in &rows {
            let Some(kind) = Kind::parse(&a.kind) else {
                continue;
            };
            if !kinds.contains(&kind) {
                kinds.push(kind);
                units.push((kind, stated(py, a.units.as_deref())?));
            }
        }
    }
    let unit_of = |kind: Kind| -> Option<&str> {
        let found = units.iter().find(|(k, _)| *k == kind);
        found.and_then(|(_, u)| u.as_deref())
    };
    let glob = |v: &Bound<'_, PyAny>| {
        v.cast::<PyString>()
            .is_ok_and(|v| v.to_str().is_ok_and(|t| t.contains(['*', '?', '['])))
    };
    let as_glob = |v: &Bound<'_, PyAny>| -> PyResult<AttrTest> {
        let pattern: String = v.extract()?;
        let glob = Glob::parse(&pattern);
        Ok(AttrTest::Glob(pattern.into(), glob))
    };
    let test = if value.is_instance(python!(py, "re", "Pattern")?)? {
        AttrTest::Pattern(super::labels::attr_pattern(s, name, value)?)
    } else if is_range(value)? {
        // the bounds compare in the stored unit of the first one's kind
        let mut probe = None;
        for item in value.try_iter()? {
            let item = item?;
            if !item.is_none() && !item.is(py.Ellipsis()) {
                probe = Some(item);
                break;
            }
        }
        let target = match probe {
            Some(p) => unit_of(coerce_scalar(&p, &kinds)?.kind),
            None => None,
        };
        let bounds = range_bounds(value, &kinds, Target::Column(target, name))?;
        match kinds.contains(&bounds.kind) {
            true => AttrTest::Range {
                kind: bounds.kind,
                lo: bounds.lo.map(value_of),
                hi: bounds.hi.map(value_of),
            },
            false => AttrTest::Nothing,
        }
    } else if glob(value) {
        match kinds.contains(&Kind::Str) {
            true => as_glob(value)?,
            false => AttrTest::Nothing,
        }
    } else {
        let listed = is_collection(value)?;
        let values = match listed {
            true => value.try_iter()?.collect::<PyResult<Vec<_>>>()?,
            false => vec![value.clone()],
        };
        let (mut items, mut globs) = (vec![], vec![]);
        for v in &values {
            if listed && glob(v) && kinds.contains(&Kind::Str) {
                globs.push(as_glob(v)?);
            }
            let typed = coerce_scalar(v, &kinds)?;
            if kinds.contains(&typed.kind) {
                let v = to_target_unit(py, &typed, unit_of(typed.kind), name)?;
                items.push(Typed {
                    kind: typed.kind,
                    value: value_of(v),
                });
            }
        }
        match (listed, items.is_empty()) {
            (_, true) => AttrTest::Nothing,
            (false, false) => AttrTest::Eq(items.remove(0)),
            (true, false) if globs.is_empty() => AttrTest::In(items),
            (true, false) => {
                globs.push(AttrTest::In(items));
                AttrTest::Any(globs)
            }
        }
    };
    Ok(AttrPred {
        name: Arc::from(name),
        test,
    })
}

/// Which of a range's two ends are whole numbers, numpy's too.
fn whole(range: &Bound<'_, PyAny>) -> PyResult<[bool; 2]> {
    let (lo, hi): (Bound<'_, PyAny>, Bound<'_, PyAny>) = range.extract()?;
    Ok([is_int(&lo)?, is_int(&hi)?])
}

/// A coerced bound as a coordinate's envelope compares it.
fn end_of(v: &Coerced) -> End {
    match v {
        Coerced::Num(x) => End::Num(*x),
        Coerced::Ticks(t) => End::Ticks(*t),
        Coerced::Str(s) => End::Str(Arc::from(s.as_str())),
        Coerced::Bool(_) => unreachable!("a boolean range is refused before its ends"),
    }
}

/// A bare number range's bounds on a coordinate held as times, in
/// nanoseconds (`_numbers_on_times`): `Patch.select` reads a number on a
/// datetime as seconds since 1970 and on a duration as seconds, the same
/// count. A bound past what nanoseconds hold, or an infinite one, opens its
/// side, or leaves no time inside the range (None), as its sign says.
fn numbers_on_times(py: Python<'_>, lo: Option<f64>, hi: Option<f64>) -> PyResult<Option<Span>> {
    let np = crate::convert::numpy(py)?;
    let to_timedelta = python!(py, "dascore.utils.time", "to_timedelta64")?;
    let mut ends = [None, None];
    for (k, (bound, side)) in [(lo, -1.0), (hi, 1.0)].into_iter().enumerate() {
        let Some(given) = bound else {
            continue;
        };
        let bound = PyFloat::new(py, given);
        let duration = match to_timedelta.call1((&bound,)) {
            Ok(d) if !given.is_infinite() => d,
            Err(e) if !e.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) => return Err(e),
            _ if given.signum() == side => continue,
            _ => return Ok(None),
        };
        if np.call_method1("isnat", (&duration,))?.is_truthy()? {
            continue;
        }
        let ns = duration.call_method1("astype", ("m8[ns]",))?;
        let ticks: i64 = ns.call_method1("astype", ("int64",))?.extract()?;
        ends[k] = Some(End::Ticks(ticks));
    }
    let [lo, hi] = ends;
    Ok(Some(Span {
        lo,
        hi,
        ..Span::default()
    }))
}

/// A stored unit as dascore normalizes one, None where it states none.
fn stated(py: Python<'_>, units: Option<&str>) -> PyResult<Option<String>> {
    match units {
        Some(u) => python!(py, "dasrust._borrowed", "stated_units")?
            .call1((u,))?
            .extract(),
        None => Ok(None),
    }
}

/// The units a coordinate is stored under in any but these families, as the
/// index states them.
fn stored_units(
    py: Python<'_>,
    names: &Names,
    name: &str,
    without: &[Family],
) -> PyResult<Vec<Option<String>>> {
    let mut out = vec![];
    let other = |c: &&CoordMeta| &*c.name == name && !without.iter().any(|x| x.kind() == &*c.kind);
    for c in names.meta.coords.iter().filter(other) {
        let u = stated(py, c.units.as_deref())?;
        if !out.contains(&u) {
            out.push(u);
        }
    }
    Ok(out)
}

/// A bound that must be readable as a date (`to_datetime64`).
fn dated(bound: &Bound<'_, PyAny>) -> PyResult<()> {
    python!(bound.py(), "dascore", "to_datetime64")?.call1((bound,))?;
    Ok(())
}

/// The text among a range's bounds must tell dates.
fn dated_texts(range: &Bound<'_, PyAny>) -> PyResult<()> {
    for bound in range.try_iter()? {
        let bound = bound?;
        if bound.is_instance_of::<PyString>() {
            dated(&bound)?;
        }
    }
    Ok(())
}

/// A selector as the coordinate's kinds read it: on durations alone,
/// numbers, text and time quantities are durations; on dates and numbers
/// alone, text that tells no date is refused, and a duration where they are
/// all of one kind. Python's durations are numpy's.
fn as_held<'py>(
    names: &Names,
    name: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if !is_range(value)? {
        return Ok(value.clone());
    }
    let value = match names.durations(name) {
        Some(true) => as_durations(value)?,
        Some(false) => {
            dated_texts(value)?;
            if let Some(kind) = names.one_kind(name) {
                no_durations(value, kind == "time")?;
            }
            value.clone()
        }
        None => value.clone(),
    };
    let py = value.py();
    let timedelta = python!(py, "datetime", "timedelta")?;
    let ends = value.try_iter()?.map(|end| {
        let end = end?;
        match end.is_instance(timedelta)? {
            true => python!(py, "dascore", "to_timedelta64")?.call1((end,)),
            false => Ok(end),
        }
    });
    Ok(PyTuple::new(py, ends.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// Refuse the bounds of a range on `time` that tell no date.
pub(super) fn dates_told(range: &Bound<'_, PyAny>) -> PyResult<()> {
    for bound in range.try_iter()? {
        let bound = bound?;
        if !bound.hasattr("units")? {
            dated(&bound)?;
        }
    }
    Ok(())
}

/// A selector as a range, and in canonical units where its bounds carry some,
/// else None; `read` is `value` as `as_held` gives it.
fn coord_range<'py>(
    py: Python<'py>,
    names: &Names,
    name: &str,
    (value, read): (&Bound<'py, PyAny>, &Bound<'py, PyAny>),
) -> PyResult<(CoordRange, Bound<'py, PyAny>)> {
    let held = || names.meta.coords.iter().filter(|c| &*c.name == name);
    let mut kinds: Vec<Kind> = vec![];
    for kind in held().filter_map(|c| Kind::parse(&c.kind)) {
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    if kinds.is_empty() {
        kinds = vec![Kind::Time, Kind::Num, Kind::Str];
    }
    // times take numbers too, as seconds (`_numbers_on_times`)
    let timed = kinds.contains(&Kind::Time);
    if timed && !kinds.contains(&Kind::Num) {
        kinds.push(Kind::Num);
    }
    let bounds = range_bounds(read, &kinds, Target::Own)?;
    // each row's units take the bounds as they were given
    let canonical = python!(py, "dasrust._borrowed", "_canonical_range")?.call1((value,))?;
    let family = match bounds.kind {
        // dascore's clause builder has no column for booleans
        Kind::Bool => return Err(pyo3::exceptions::PyKeyError::new_err("bool")),
        Kind::Num => Family::Num,
        Kind::Time => Family::Time,
        Kind::Dur => Family::Dur,
        Kind::Str => Family::Str,
    };
    let native = Span {
        lo: bounds.lo.as_ref().map(end_of),
        hi: bounds.hi.as_ref().map(end_of),
        whole: whole(read)?,
    };
    // the units of the bounds that carry some
    let mut query_units: Vec<String> = vec![];
    for u in bounds.typed.iter().filter_map(|t| t.units.as_ref()) {
        if !query_units.contains(u) {
            query_units.push(u.clone());
        }
    }
    if query_units.is_empty() {
        let number = |v: &Option<Coerced>| match v {
            Some(Coerced::Num(x)) => Some(*x),
            _ => None,
        };
        let times = match family == Family::Num && timed {
            true => numbers_on_times(py, number(&bounds.lo), number(&bounds.hi))?,
            false => None,
        };
        let range = CoordRange {
            family,
            native,
            by_unit: None,
            times,
        };
        return Ok((range.ordered(), canonical));
    }
    let first = query_units[0].clone();
    for other in &query_units[1..] {
        convert(py, &1.0f64.into_pyobject(py)?.into_any(), &first, other)?;
    }
    let stored = stored_units(py, names, name, &[])?;
    let mut compatible: Vec<String> = vec![];
    for u in stored.iter().flatten() {
        if convertible(py, u, &first)? && !compatible.contains(u) {
            compatible.push(u.clone());
        }
    }
    compatible.sort();
    if compatible.is_empty() && !stored.contains(&None) {
        let msg = format!("Coordinate '{name}' has no units compatible with '{first}'.");
        return Err(dascore(py, "UnitError", msg));
    }
    // a quantity is no date, which dascore says of dates alone
    let alone = timed && names.durations(name) != Some(true);
    if name == "time" && alone && !held().any(|c| &*c.kind == "num") {
        for bound in value.try_iter()? {
            let bound = bound?;
            if bound.hasattr("units")? {
                dated(&bound)?;
            }
        }
    }
    let numbers = |ends: Bound<'_, PyAny>| -> PyResult<Span> {
        let (lo, hi): (Option<f64>, Option<f64>) = ends.extract()?;
        Ok(Span {
            lo: lo.map(End::Num),
            hi: hi.map(End::Num),
            whole: whole(&ends)?,
        })
    };
    let mut by_unit = vec![];
    for unit in &compatible {
        let ends = canonical.call_method1("magnitudes_in", (unit,))?;
        by_unit.push((Arc::from(unit.as_str()), numbers(ends)?));
    }
    let range = CoordRange {
        family,
        native: numbers(canonical.getattr("magnitudes")?)?,
        by_unit: Some(by_unit),
        times: None,
    };
    Ok((range.ordered(), canonical))
}

/// Sub-select parts of the spool, by its index and any inventory it
/// carries.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#select>.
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
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    // the riders it bounds read first, so the rows judged are the ones kept
    let known = super::riders::resolving(spool, _coords, &kwargs)?;
    let spool = known.as_ref().unwrap_or(spool);
    if spool.getattr(pyo3::intern!(py, "_inventory"))?.is_none() {
        return plain(spool, _attrs, _coords, samples, relative, Some(&kwargs));
    }
    let selectors = (_attrs, _coords);
    let (out, count) = super::answers::counted(spool, selectors, (samples, relative), &kwargs)?;
    super::resolution::unjudged(py, count)?;
    Ok(out)
}

/// Select as dascore's `Spool.select` does, without an inventory.
pub fn plain<'py>(
    spool: &Bound<'py, PyAny>,
    _attrs: Option<&Bound<'py, PyAny>>,
    _coords: Option<&Bound<'py, PyAny>>,
    samples: bool,
    relative: bool,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    selected(spool, (_attrs, _coords), (samples, relative), kwargs, true)
}

/// The spool trimming patches on load to these coordinate ranges, a patch
/// lacking one whole, without narrowing which it holds (dascore's
/// `PatchCatalog.trim`).
pub fn trimmed<'py>(
    spool: &Bound<'py, PyAny>,
    coords: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    selected(
        spool,
        (None, Some(coords.as_any())),
        (false, false),
        None,
        false,
    )
}

/// A selection; `filter` false trims rows without choosing among them.
fn selected<'py>(
    spool: &Bound<'py, PyAny>,
    (_attrs, _coords): (Option<&Bound<'py, PyAny>>, Option<&Bound<'py, PyAny>>),
    (samples, relative): (bool, bool),
    kwargs: Option<&Bound<'py, PyDict>>,
    filter: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let py = spool.py();
    let s = state(spool)?;
    let s = s.get();
    let names = Names::of(py, s)?;
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    if names.of_none(spool)? {
        let asked = requested((_attrs, _coords), &kwargs)?;
        if asked.iter().any(|x| x != "source_path") {
            let whole = !(samples || relative);
            return of_no_patches(spool, (_attrs, _coords), whole, &kwargs, asked);
        }
    }
    if let Some(found) = super::windows::of(py, &names, (_attrs, _coords), &kwargs)? {
        return super::windows::select(
            spool,
            (_attrs, _coords),
            (samples, relative),
            &kwargs,
            found,
        );
    }
    if names.meta.coords.iter().any(|c| names.flags(&c.name)) {
        let mut flags = requested((_attrs, _coords), &kwargs)?;
        flags.retain(|x| x != "source_path" && names.flags(x));
        if !flags.is_empty() {
            flags.sort();
            let msg = flags_refused(&py_list(&flags));
            return Err(dascore(py, "InvalidSpoolQueryError", msg));
        }
    }
    let (texts, asked) = (names.texts(py)?.unbind(), spool.clone().unbind());
    // an empty spool states no kind, so any coordinate takes labels
    let takes_labels = PyCFunction::new_closure(py, None, None, move |args, _| {
        let name = args.get_item(0)?;
        let py = args.py();
        PyResult::Ok(texts.bind(py).contains(name)? || asked.bind(py).is_empty()?)
    })?;
    let selectors = kwargs.copy()?;
    selectors.set_item("_attrs", _attrs)?;
    selectors.set_item("_coords", _coords)?;
    let known = (names.attr_set(py)?, names.coord_set(py)?, takes_labels);
    let q = python!(py, "dasrust._borrowed", "resolve_query")?.call(known, Some(&selectors))?;
    let attrs = q.getattr("attrs")?.cast_into::<PyDict>()?;
    let coords = q.getattr("coords")?.cast_into::<PyDict>()?;
    if samples || relative {
        let mut labelled: Vec<String> = vec![];
        for (k, v) in coords.iter() {
            if names_labels(&v)? {
                labelled.push(k.extract()?);
            }
        }
        if !labelled.is_empty() {
            let shown = py_list(&labelled);
            let msg = format!("samples=True and relative=True can't select {shown} by label.");
            return Err(dascore(py, "InvalidSpoolQueryError", msg));
        }
    }
    if !(samples || relative) {
        for (k, v) in coords.iter() {
            let name: String = k.extract()?;
            if names.is_text(&name) && is_range(&v)? {
                return Err(match number_range(&v)? {
                    true => no_offsets(py, &name, "range"),
                    // as on a patch
                    false => crate::string::no_range(py),
                });
            }
        }
    }
    let mut spec = s.view.spec.clone();
    if samples {
        if !attrs.is_empty() {
            let mut keys: Vec<String> = attrs.keys().extract()?;
            keys.sort();
            let shown: Vec<String> = keys.iter().map(|k| format!("'{k}'")).collect();
            let msg = format!(
                "samples=True selections are coordinate-only; got attrs [{}].",
                shown.join(", ")
            );
            return Err(dascore(py, "InvalidSpoolQueryError", msg));
        }
        // the envelopes follow a sample range as the hints read it
        let (sel, given) = residual(py, &coords, true, relative)?;
        spec.log.push(sel.clone());
        let residuals = s.given.then(&Residuals::new(vec![(sel, given)]));
        let out = s.narrowed(py, spec, residuals);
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
        let (mut sel, mut flags) = (vec![], vec![]);
        for (k, v) in coords.iter() {
            let name: String = k.extract()?;
            let kinds: Vec<&str> = names
                .meta
                .coords
                .iter()
                .filter(|c| *c.name == *name)
                .map(|c| &*c.kind)
                .collect();
            if names.is_text(&name) {
                return Err(no_offsets(py, &name, "relative"));
            }
            let mut without = vec![];
            if kinds.contains(&"str") {
                without.push(Family::Str);
            }
            let numbers: &[Family] = match by_duration(&v)? {
                true => &[Family::Num],
                false => &[],
            };
            if !numbers.is_empty() && names.one_kind(&name) == Some("num") {
                no_durations(&v, false)?;
            }
            without.extend(numbers);
            // text states no units, and so refuses none
            let units = relative_units(py, &names, &name, &v, numbers)?;
            spec.preds.push(Pred::Coord(CoordPred {
                name: Arc::from(name.as_str()),
                test: CoordTest::Exists { without, units },
            }));
            sel.push((
                Arc::from(name.as_str()),
                relative_sel(py, &names, &name, &v)?,
            ));
            flags.push(bare(&v)?);
        }
        spec.log.push(Selection {
            coords: sel,
            samples: false,
            relative: true,
            bare: flags,
        });
        let added = residual(py, &coords, false, true)?;
        let residuals = s.given.then(&Residuals::new(vec![added]));
        let mut out = s.narrowed(py, spec, residuals);
        if let Some(e) = failed {
            out.failed
                .get_or_insert_with(|| e.value(py).clone().into_any().unbind());
        }
        return spool_of(spool, out);
    }
    let (mut residuals, mut times) = (s.given.clone(), None);
    if !coords.is_empty() {
        let stated = PyDict::new(py);
        let (mut sel, mut flags) = (vec![], vec![]);
        for (k, v) in coords.iter() {
            let name: String = k.extract()?;
            if names_labels(&v)? {
                if filter {
                    let test = CoordTest::Labels(super::labels::labels(s, &name, &v)?);
                    let name = Arc::from(name.as_str());
                    spec.preds.push(Pred::Coord(CoordPred { name, test }));
                }
                sel.push((Arc::from(name.as_str()), Sel::Labels));
                flags.push(false);
                stated.set_item(&k, v)?;
                continue;
            }
            let read = as_held(&names, &name, &v)?;
            let (range, canonical) = match coord_range(py, &names, &name, (&v, &read)) {
                Ok(r) => r,
                Err(e) => {
                    failed.get_or_insert(e);
                    continue;
                }
            };
            let texts = matches!(range.family, Family::Str);
            if filter && texts && name == "time" && names.durations(&name) != Some(true) {
                times = Some(v.clone());
            }
            if filter {
                spec.preds.push(Pred::Coord(CoordPred {
                    name: Arc::from(name.as_str()),
                    test: CoordTest::Overlap(range.clone()),
                }));
            }
            sel.push((Arc::from(name.as_str()), Sel::Range(range)));
            let numeric = names
                .meta
                .coords
                .iter()
                .any(|c| *c.name == *name && &*c.kind == "num");
            let value = if numeric && !canonical.is_none() {
                canonical
            } else {
                v
            };
            flags.push(bare(&value)?);
            stated.set_item(&k, value)?;
        }
        spec.log.push(Selection {
            coords: sel,
            samples: false,
            relative: false,
            bare: flags,
        });
        let added = residual(py, &stated, false, false)?;
        residuals = residuals.then(&Residuals::new(vec![added]));
    }
    let mut out = s.narrowed(py, spec, residuals);
    out.undated.extend(times.map(Bound::unbind));
    if let Some(e) = failed {
        out.failed
            .get_or_insert_with(|| e.value(py).clone().into_any().unbind());
    }
    spool_of(spool, out)
}

/// Whether a bound of a range is a duration, which is no offset along numbers.
fn by_duration(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !is_range(value)? {
        return Ok(false);
    }
    for bound in value.try_iter()? {
        if is_duration(&bound?)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The units a relative range's bounds constrain its coordinate to: None
/// for none, else the stored units compatible (empty: only unitless rows).
fn relative_units(
    py: Python<'_>,
    names: &Names,
    name: &str,
    value: &Bound<'_, PyAny>,
    without: &[Family],
) -> PyResult<Option<Vec<Arc<str>>>> {
    if !is_range(value)? {
        return Ok(None);
    }
    let bounds = dimensional_bounds(value)?;
    let stored = stored_units(py, names, name, without)?;
    if bounds.is_empty() || stored.is_empty() {
        return Ok(None);
    }
    let first = &bounds[0];
    for u in &bounds[1..] {
        convert(py, &1.0f64.into_pyobject(py)?.into_any(), first, u)?;
    }
    let mut compatible = vec![];
    for u in stored.iter().flatten() {
        if convertible(py, u, first)? {
            compatible.push(Arc::from(u.as_str()));
        }
    }
    if compatible.is_empty() && !stored.contains(&None) {
        let msg = format!("Coordinate '{name}' has no units compatible with '{first}'.");
        return Err(dascore(py, "UnitError", msg));
    }
    compatible.sort();
    Ok(Some(compatible))
}

/// A sample selector as the envelopes follow it.
pub(super) fn sample_sel(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Sel> {
    if !is_range(value)? {
        return Ok(Sel::Opaque);
    }
    let mut ends = vec![];
    for x in value.try_iter()? {
        let x = x?;
        if x.is_none() || x.is(py.Ellipsis()) {
            ends.push(None);
        } else if x.is_instance(&python!(py, "numbers", "Integral")?.clone())? {
            ends.push(Some(crate::py::held_index(&x)?));
        } else {
            return Ok(Sel::Opaque);
        }
    }
    if ends.len() != 2 {
        return Ok(Sel::Opaque);
    }
    Ok(Sel::Samples(ends[0], ends[1]))
}

/// Return the spool without the patches a selection would keep.
///
/// See <https://dascore.org/api/dascore/core/spool/Spool.html#unselect>.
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
        return Err(dascore(py, "ParameterError", msg));
    }
    let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
    super::answers::unselect(spool, (_attrs, _coords), &kwargs)
}

/// A relative range as the envelopes resolve it, a quantity's magnitude
/// converted once per stored unit of the coordinate.
fn relative_sel(
    py: Python<'_>,
    names: &Names,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Sel> {
    if !is_range(value)? {
        return Ok(Sel::Opaque);
    }
    let ends: Vec<Bound<'_, PyAny>> = value.try_iter()?.collect::<PyResult<_>>()?;
    if ends.len() != 2 {
        return Ok(Sel::Opaque);
    }
    let stored = stored_units(py, names, name, &[])?;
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

/// Whether a duration is in years or months.
fn calendar(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !x.is_instance(python!(py, "numpy", "timedelta64")?)? {
        return Ok(false);
    }
    let unit = python!(py, "numpy", "datetime_data")?.call1((x.getattr("dtype")?,))?;
    Ok(matches!(
        unit.get_item(0)?.extract::<String>()?.as_str(),
        "Y" | "M"
    ))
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
            .and_then(|s| seconds_ticks(py, &s));
        let mut by_unit = vec![];
        for u in stored.iter().flatten() {
            if let Ok(m) = convert(py, &mag, u, &units).and_then(|m| m.extract::<f64>()) {
                by_unit.push((Arc::from(u.as_str()), m));
            }
        }
        return Ok(Rel::Offset(Offset {
            given: magnitude,
            amount: Amount::Quantity { ticks, by_unit },
        }));
    }
    let given = x;
    let read = match x.is_instance_of::<PyString>() {
        true => python!(py, "dascore", "to_timedelta64")?.call1((x,)),
        false => Ok(x.clone()),
    };
    let Ok(x) = &read else {
        return Ok(Rel::Unresolved);
    };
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
    // years and months have no fixed length: each member reads them
    if duration && calendar(py, x)? {
        return Ok(Rel::Unresolved);
    }
    let numpys = given.is_instance(python!(py, "numpy", "timedelta64")?)?;
    let amount = if duration {
        let numpy = numpys.then(|| crate::convert::num_in(x)).transpose()?;
        match (seconds_ticks(py, x), numpy) {
            (Some(_), Some(Num::Time(t, ty))) => Amount::Duration(t, ty),
            // text and Python's durations are offsets on times alone, as a
            // quantity of no unit that a coordinate of numbers has: a patch
            // of those refuses them as it loads
            (Some(t), _) => Amount::Quantity {
                ticks: Some(t),
                by_unit: vec![],
            },
            (None, _) => return Ok(Rel::Unresolved),
        }
    } else if x.is_instance(&python!(py, "numbers", "Real")?.clone())? {
        Amount::Number {
            num,
            ticks: seconds_ticks(py, x),
        }
    } else {
        return Ok(Rel::Unresolved);
    };
    Ok(Rel::Offset(Offset { given: num, amount }))
}

/// Whether a residual value is a tuple of bounds without units, which a
/// reader may be told (`_is_reader_hintable`).
pub fn bare(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !value.is_instance_of::<PyTuple>() {
        return Ok(false);
    }
    for bound in value.try_iter()? {
        if bound?.hasattr("units")? {
            return Ok(false);
        }
    }
    Ok(true)
}
