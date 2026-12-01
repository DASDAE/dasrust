//! A memory spool's base: the relation of its patches, built from daso3's
//! coordinates and the attrs each patch holds, and the registry that holds
//! the patches by instance.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use arrow_array::types::UInt8Type;
use arrow_array::{BooleanArray, Float64Array, Int64Array, PrimitiveArray};
use daso3_core::catalog::names::{RESERVED, SKIPPED, sanitize};
use daso3_core::catalog::view::{Deferred, Memory};
use daso3_core::coords::Coord;
use daso3_core::index::ingest;
use daso3_core::index::records::{Attr, Value};
use daso3_core::relation::defs::{Def, Defs};
use daso3_core::relation::side::Side;
use daso3_core::relation::{
    AttrCol, AttrValues, CoordCol, Family, Kind, Relation, Resolver, Rows, ints, strings,
};
use pyo3::PyTraverseError;
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

use crate::errors::Raised;
use crate::manager::Manager;

/// Live patches by path.
pub type Patches = HashMap<Arc<str>, Py<PyAny>, rustc_hash::FxBuildHasher>;

/// The patches a memory spool holds, by `memorypatch://` path, and, for
/// one built from patches, their paths in the order given and its base,
/// built on first use.
#[pyclass(frozen, module = "daso3._engine")]
pub struct Live {
    pub patches: Patches,
    pub given: Vec<Arc<str>>,
    pub deferred: Option<Arc<Deferred>>,
}

#[pymethods]
impl Live {
    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.patches.values().try_for_each(|p| visit.call(p))
    }
}

impl Live {
    /// The registry of patches whose base is built elsewhere.
    pub fn held(patches: Patches) -> Live {
        Live {
            patches,
            given: vec![],
            deferred: None,
        }
    }

    /// The patches as given, while the base is not built (`_cold_live_values`).
    pub fn cold(&self) -> Option<&[Arc<str>]> {
        let deferred = self.deferred.as_ref()?;
        (!deferred.is_built()).then_some(&self.given[..])
    }

    /// The base built, where it is deferred.
    pub fn build(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(deferred) = &self.deferred {
            deferred.get_or_build(|| relation(py, self))?;
        }
        Ok(())
    }
}

/// An attr value, typed as the index types it.
enum Typed {
    Num(f64, Option<String>),
    Str(String),
    Bool(bool),
    Ticks(i64, Kind),
}

impl Typed {
    fn kind(&self) -> Kind {
        match self {
            Typed::Num(..) => Kind::Num,
            Typed::Str(_) => Kind::Str,
            Typed::Bool(_) => Kind::Bool,
            Typed::Ticks(_, k) => *k,
        }
    }
}

/// One attr value typed, None where the index leaves it out.
fn typed(py: Python<'_>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<Option<Typed>> {
    if let Ok(s) = value.cast::<PyString>() {
        let s = s.to_str()?;
        return Ok((name == "data_id" || !s.is_empty()).then(|| Typed::Str(s.to_string())));
    }
    if value.is_none() {
        return Ok(None);
    }
    if value.is_exact_instance_of::<PyBool>() {
        return Ok(Some(Typed::Bool(value.extract()?)));
    }
    if value.is_exact_instance_of::<PyFloat>() {
        let x: f64 = value.extract()?;
        return Ok((!x.is_nan()).then_some(Typed::Num(x, None)));
    }
    if value.is_exact_instance_of::<PyInt>() {
        return Ok(Some(Typed::Num(
            value.call_method0("__float__")?.extract()?,
            None,
        )));
    }
    let out = python!(py, "dascore.io.index.ingest", "typed_value")?.call1((value,))?;
    if out.is_none() {
        return Ok(None);
    }
    let kind: String = out.getattr("kind")?.extract()?;
    let v = out.getattr("value")?;
    Ok(Some(match kind.as_str() {
        "num" => Typed::Num(v.extract()?, out.getattr("units")?.extract()?),
        "str" => Typed::Str(v.extract()?),
        "bool" => Typed::Bool(v.extract()?),
        "time" => Typed::Ticks(v.extract()?, Kind::Time),
        _ => Typed::Ticks(v.extract()?, Kind::Dur),
    }))
}

/// Each patch's attrs dumped (`model_dump`), a class's at a time.
fn dumps<'py>(patches: &[&Bound<'py, PyAny>]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let attrs: Vec<Bound<'py, PyAny>> = patches
        .iter()
        .map(|p| p.getattr("attrs"))
        .collect::<PyResult<_>>()?;
    let mut out: Vec<Option<Bound<'py, PyDict>>> = vec![None; attrs.len()];
    let mut classes: Vec<(Bound<'py, PyAny>, Vec<usize>)> = vec![];
    for (i, a) in attrs.iter().enumerate() {
        let cls = a.get_type().into_any();
        match classes.iter_mut().find(|(c, _)| c.is(&cls)) {
            Some((_, at)) => at.push(i),
            None => classes.push((cls, vec![i])),
        }
    }
    for (cls, at) in classes {
        let items: Vec<_> = at.iter().map(|&i| attrs[i].clone()).collect();
        for (i, d) in at.iter().zip(crate::io::attrs::dumps(&cls, &items)?) {
            out[*i] = Some(d);
        }
    }
    Ok(out.into_iter().map(|d| d.expect("dumped")).collect())
}

/// A patch's indexable attrs, in the order its attrs hold them, warning
/// for a name a structural column owns.
fn attrs_of(py: Python<'_>, dump: &Bound<'_, PyDict>) -> PyResult<Vec<(String, Typed)>> {
    let mut out = vec![];
    for (key, value) in dump.iter() {
        let name: String = key.extract()?;
        if SKIPPED.contains(&name.as_str()) || name.starts_with('_') {
            continue;
        }
        if RESERVED.contains(&sanitize(&name).as_str()) {
            let msg = format!(
                "Skipping reserved attr name '{name}'; it collides with a structural index \
                 column. The attr stays on the patch but is not queryable through the spool."
            );
            let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
            PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 2)?;
            continue;
        }
        if let Some(t) = typed(py, &name, &value)? {
            out.push((name, t));
        }
    }
    Ok(out)
}

/// A coordinate column being filled.
struct Fill {
    def: Vec<Option<u32>>,
    dims: Vec<Option<Arc<str>>>,
    dtype: Vec<Option<Arc<str>>>,
}

/// The scheme of a live patch's path (`_patch_path`).
const PATCH_SCHEME: &str = "memorypatch://";

/// The registry of a memory spool's patches, each distinct instance once,
/// in the order given, its base built on first use; None where an item is
/// no patch. One pass over the patches, which at a spool's sizes are mostly
/// out of cache.
pub fn registry<'py>(py: Python<'py>, patches: &Bound<'py, PyAny>) -> PyResult<Option<Live>> {
    let daso3_patch = python!(py, "daso3.core.patch", "Patch")?;
    let dascore_patch = python!(py, "dascore", "Patch")?;
    let size = patches.len()?;
    let mut live = Patches::with_capacity_and_hasher(size, Default::default());
    let mut given: Vec<Arc<str>> = Vec::with_capacity(size);
    let mut path = String::new();
    // each instance once, a dascore patch converted once however often given
    let mut converted: HashMap<String, Bound<'_, PyAny>> = HashMap::new();
    let instance = pyo3::intern!(py, "_instance_id");
    let mut checked = false;
    for i in 0..size {
        let p = patches.get_item(i)?;
        let p = if p.get_type().is(daso3_patch) {
            p
        } else {
            // every item is known to be a patch before any is converted
            if !checked {
                for k in i..size {
                    if !patches
                        .get_item(k)?
                        .is_instance(dascore_patch)
                        .unwrap_or(false)
                    {
                        return Ok(None);
                    }
                }
                checked = true;
            }
            if p.is_instance(daso3_patch)? {
                p
            } else {
                let own: String = p.getattr(instance)?.extract()?;
                match converted.get(&own) {
                    Some(done) => done.clone(),
                    None => {
                        let out = crate::patch::from_dascore(&p)?;
                        converted.insert(own, out.clone());
                        out
                    }
                }
            }
        };
        let id = p.getattr(instance)?.cast_into::<PyString>()?;
        let id = id.to_str()?;
        path.clear();
        path.push_str(PATCH_SCHEME);
        path.push_str(id);
        match live.entry(Arc::from(&*path)) {
            Entry::Vacant(slot) => {
                given.push(slot.key().clone());
                slot.insert(p.unbind());
            }
            // a later copy of an instance stands for it, in its first place
            Entry::Occupied(mut slot) => {
                slot.insert(p.unbind());
            }
        }
    }
    Ok(Some(Live {
        patches: live,
        given,
        deferred: Some(Arc::new(Deferred::default())),
    }))
}

/// The base of a memory spool's patches: a row for each, in the order given.
/// A patch's samples as its row states them: refused past an i64, as
/// dascore's index refuses to store more.
fn data_size(shape: &[usize]) -> PyResult<i64> {
    let size = match shape.contains(&0) {
        true => Some(0),
        false => shape.iter().try_fold(1usize, |a, &n| a.checked_mul(n)),
    };
    size.and_then(|n| i64::try_from(n).ok()).ok_or_else(|| {
        pyo3::exceptions::PyOverflowError::new_err(
            "Python int too large to convert to SQLite INTEGER",
        )
    })
}

fn relation(py: Python<'_>, live: &Live) -> PyResult<Memory> {
    let order: Vec<(&Arc<str>, Bound<'_, PyAny>)> = live
        .given
        .iter()
        .map(|path| (path, live.patches[path].bind(py).clone()))
        .collect();
    let n = order.len();
    let limit = crate::py::max_index_runs(py)?;
    let mut defs = Defs::default();
    let mut coords: HashMap<(Arc<str>, Family), Fill> = HashMap::new();
    let mut attr_order: Vec<(String, Kind)> = vec![];
    let mut attr_values: HashMap<(String, Kind), Vec<Option<Typed>>> = HashMap::new();
    let mut planned: Vec<Attr> = vec![];
    let mut fill = (vec![], vec![], vec![], vec![], vec![]);
    // patches mostly share a few dtype objects, each named once
    let mut dtype_names: Vec<(Bound<'_, PyAny>, String)> = vec![];
    let dumped = dumps(&order.iter().map(|(_, p)| p).collect::<Vec<_>>())?;
    for (row, ((path, p), dump)) in order.iter().zip(&dumped).enumerate() {
        let source = p.getattr("_source")?;
        let key: String = if source.is_none() {
            String::new()
        } else {
            let key = source.getattr("key")?;
            match key.cast::<PyString>() {
                Ok(text) => text.to_string(),
                Err(_) => python!(py, "dascore.core.summary", "normalize_source_patch_key")?
                    .call1((key,))?
                    .extract()?,
            }
        };
        let manager = p.getattr("coords")?;
        let manager = manager.cast::<Manager>()?;
        let inner = &manager.get().inner;
        let dims = &inner.dims;
        let shape = inner.shape().raised(py)?;
        let given = p.getattr("dtype")?;
        let dtype = match dtype_names.iter().find(|(d, _)| d.is(&given)) {
            Some((_, name)) => name.clone(),
            None => {
                let name: String = python!(py, "builtins", "str")?
                    .call1((python!(py, "dascore.utils.array_api", "_as_numpy_dtype")?
                        .call1((&given,))?,))?
                    .extract()?;
                dtype_names.push((given, name.clone()));
                name
            }
        };
        fill.0.push(Some(path.to_string()));
        fill.1.push(Some(key));
        fill.2.push(Some(dims.join(",")));
        fill.3.push(Some(dtype));
        fill.4.push(Some(data_size(&shape)?));
        for entry in &inner.entries {
            let (def, family) = match &entry.coord {
                Coord::Numeric(c) if c.num_dtype().kind() == 'O' => {
                    let coord = manager.call_method1("get_coord", (&entry.name,))?;
                    let summary = coord.call_method0("to_summary")?;
                    let record = python!(py, "dascore.io.index.ingest", "_coord_record")?
                        .call1((&entry.name, summary))?;
                    let def = super::host::coord(&record)?.def;
                    let family = def.family;
                    (def, family)
                }
                Coord::Numeric(c) => {
                    let def = Def::of_numeric(c, limit).raised(py)?;
                    let family = def.family;
                    (def, family)
                }
                Coord::Text(t) => {
                    let dtype = t.store.descr();
                    (Def::of_text(t, &dtype), Family::Str)
                }
            };
            let dtype = def.dtype.clone();
            let code = defs.code(def);
            let col = coords
                .entry((Arc::from(entry.name.as_str()), family))
                .or_insert_with(|| Fill {
                    def: vec![None; n],
                    dims: vec![None; n],
                    dtype: vec![None; n],
                });
            col.def[row] = Some(code);
            col.dims[row] = Some(Arc::from(entry.dims.join(",")));
            col.dtype[row] = dtype;
        }
        for (name, t) in attrs_of(py, dump)? {
            let k = (name, t.kind());
            if !attr_values.contains_key(&k) {
                attr_order.push(k.clone());
                attr_values.insert(k.clone(), (0..n).map(|_| None).collect());
            }
            if let Typed::Num(x, u) = &t {
                planned.push(Attr {
                    name: k.0.clone(),
                    kind: Kind::Num,
                    value: Value::Num(*x),
                    units: u.clone(),
                });
            }
            attr_values.get_mut(&k).expect("made above")[row] = Some(t);
        }
    }
    // values whose units do not convert to their column's stay out of it
    let mut host = super::host::PyHost::new(py, 0.0);
    let plan = ingest::plan_units(&planned, &HashMap::new(), &mut host).raised(py)?;
    for (k, values) in attr_values.iter_mut() {
        for v in values.iter_mut() {
            if let Some(Typed::Num(_, Some(u))) = v
                && plan.skip.contains(&(k.0.clone(), k.1, u.clone()))
            {
                *v = None;
            }
        }
    }
    let units = |k: &(String, Kind)| plan.canonical.get(k).cloned().flatten();
    let mut keys: Vec<(Arc<str>, Family)> = coords.keys().cloned().collect();
    keys.sort();
    let coord_cols: Vec<CoordCol> = keys
        .iter()
        .map(|k| {
            let f = coords.remove(k).expect("filled");
            CoordCol::of_defs(k.0.clone(), k.1, f.def, f.dims, f.dtype, &defs)
        })
        .collect();
    let attr_cols = attr_order
        .into_iter()
        .map(|k| {
            let values = attr_values.remove(&k).expect("filled");
            let values = match k.1 {
                Kind::Num => {
                    AttrValues::Num(Float64Array::from_iter(values.iter().map(|v| match v {
                        Some(Typed::Num(x, _)) => Some(*x),
                        _ => None,
                    })))
                }
                Kind::Str => AttrValues::Str(strings(values.iter().map(|v| match v {
                    Some(Typed::Str(s)) => Some(s.as_str()),
                    _ => None,
                }))),
                Kind::Bool => {
                    AttrValues::Bool(BooleanArray::from_iter(values.iter().map(|v| match v {
                        Some(Typed::Bool(b)) => Some(*b),
                        _ => None,
                    })))
                }
                Kind::Time | Kind::Dur => {
                    AttrValues::Ticks(Int64Array::from_iter(values.iter().map(|v| match v {
                        Some(Typed::Ticks(t, _)) => Some(*t),
                        _ => None,
                    })))
                }
            };
            AttrCol {
                units: units(&k).map(Arc::from),
                name: Arc::from(k.0.as_str()),
                kind: k.1,
                values,
            }
        })
        .collect();
    let rows = Rows {
        patch_row: Int64Array::from_iter_values(1..=n as i64),
        resolver: PrimitiveArray::<UInt8Type>::from(vec![Resolver::Live as u8; n]),
        ordinal: Int64Array::from_iter_values(0..n as i64),
        source_path: strings(fill.0),
        source_format: strings(vec![Some("memory"); n]),
        source_version: strings(vec![Some(""); n]),
        source_patch_key: strings(fill.1),
        mtime_ns: ints(vec![None; n]),
        size_bytes: ints(vec![None; n]),
        dims: strings(fill.2),
        dtype: strings(fill.3),
        data_size: ints(fill.4),
        modified: BooleanArray::from(vec![false; n]),
        forgot: BooleanArray::from(vec![false; n]),
        emptied: BooleanArray::from(vec![false; n]),
        attrs_complete: BooleanArray::from(vec![true; n]),
    };
    let relation = Relation {
        rows,
        coords: coord_cols,
        attrs: attr_cols,
        defs: Arc::new(defs),
        side: Arc::new(Side::default()),
    };
    Ok(Memory::of(relation))
}
