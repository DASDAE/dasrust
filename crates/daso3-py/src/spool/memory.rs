//! A memory spool's base: the relation of its patches, built from daso3's
//! coordinates and the attrs each patch holds, and the registry that holds
//! the patches by instance.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::Array;
use arrow_array::types::UInt8Type;
use arrow_array::{BooleanArray, Float64Array, Int64Array, PrimitiveArray};
use daso3_core::catalog::order::Variants;
use daso3_core::catalog::view::{Memory, Meta};
use daso3_core::index::meta::{AttrMeta, CoordMeta};
use daso3_core::manager::Coord;
use daso3_core::relation::defs::{Def, Defs};
use daso3_core::relation::side::Side;
use daso3_core::relation::{
    AttrCol, AttrValues, CoordCol, Family, Kind, Relation, Resolver, Rows, ints, strings,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

use crate::manager::Manager;

/// The patches a memory spool holds, by `memorypatch://` path.
pub struct Live {
    pub patches: HashMap<String, Py<PyAny>>,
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

/// Names the index never holds: lineage carried apart, and structure.
const SKIPPED: &[&str] = &["history", "segy_text_header", "dims", "coords"];

/// Names a structural index column owns.
const RESERVED: &[&str] = &[
    "source_row",
    "patch_row",
    "source_patch_key",
    "source_path",
    "source_format",
    "format_version",
    "base_uri",
    "mtime_ns",
    "size_bytes",
    "path_attrs",
    "dims",
    "dtype",
    "data_size",
    "attrs_complete",
    "attr_dtypes",
    "attr_defaults",
    "data_offsets",
    "data_chunk_rows",
    "n_dims",
    "shape",
    "sample_count_total",
    "coord_row",
    "def_key",
    "time_min",
    "time_max",
    "time_step",
    "distance_min",
    "distance_max",
    "distance_step",
    "source_version",
    "path",
    "file_format",
    "file_version",
    "current_index",
    "source_index",
    "output_id",
    "patch",
];

/// An attr name as an index column: lowercase `[a-z0-9_]`.
fn sanitize(name: &str) -> String {
    let lower = name.to_lowercase();
    let mut out = String::new();
    let mut run = false;
    for c in lower.chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' {
            out.push(c);
            run = false;
        } else if !run {
            out.push('_');
            run = true;
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() || out.starts_with(|c: char| c.is_ascii_digit()) {
        format!("a_{out}")
    } else {
        out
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

/// A patch's indexable attrs, in the order its attrs hold them, warning
/// for a name a structural column owns.
fn attrs_of(py: Python<'_>, patch: &Bound<'_, PyAny>) -> PyResult<Vec<(String, Typed)>> {
    let dump = patch.getattr("attrs")?.call_method0("model_dump")?;
    let dump = dump.cast::<PyDict>()?;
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

/// The relation and registry of a memory spool's patches, each distinct
/// instance once, in the order given.
pub fn build(py: Python<'_>, patches: Vec<Bound<'_, PyAny>>) -> PyResult<(Live, Memory)> {
    let daso3_patch = python!(py, "daso3.core.patch", "Patch")?;
    let mut live: HashMap<String, Py<PyAny>> = HashMap::new();
    let mut order: Vec<(String, Bound<'_, PyAny>)> = vec![];
    // each instance once, a dascore patch converted once however often given
    let mut converted: HashMap<String, Bound<'_, PyAny>> = HashMap::new();
    for p in patches {
        let given: String = p.getattr("_instance_id")?.extract()?;
        let p = if p.is_instance(daso3_patch)? {
            p
        } else if let Some(done) = converted.get(&given) {
            done.clone()
        } else {
            let out = crate::patch::from_dascore(&p)?;
            converted.insert(given, out.clone());
            out
        };
        let id: String = p.getattr("_instance_id")?.extract()?;
        let path = format!("memorypatch://{id}");
        if live.insert(path.clone(), p.clone().unbind()).is_none() {
            order.push((path, p));
        }
    }
    let n = order.len();
    let limit = crate::py::max_index_runs(py)?;
    let mut defs = Defs::default();
    let mut coords: HashMap<(Arc<str>, Family), Fill> = HashMap::new();
    let mut attr_order: Vec<(String, Kind)> = vec![];
    let mut attr_values: HashMap<(String, Kind), Vec<Option<Typed>>> = HashMap::new();
    let mut units: HashMap<(String, Kind), Option<String>> = HashMap::new();
    let mut fill = (vec![], vec![], vec![], vec![], vec![]);
    for (row, (path, p)) in order.iter().enumerate() {
        let source = p.getattr("_source")?;
        let key: String = if source.is_none() {
            String::new()
        } else {
            python!(py, "dascore.core.summary", "normalize_source_patch_key")?
                .call1((source.getattr("key")?,))?
                .extract()?
        };
        let dims: Vec<String> = p.getattr("dims")?.extract()?;
        let shape: Vec<i64> = p.getattr("shape")?.extract()?;
        let dtype: String = python!(py, "builtins", "str")?
            .call1((python!(py, "dascore.utils.array_api", "_as_numpy_dtype")?
                .call1((p.getattr("dtype")?,))?,))?
            .extract()?;
        fill.0.push(Some(path.clone()));
        fill.1.push(Some(key));
        fill.2.push(Some(dims.join(",")));
        fill.3.push(Some(dtype));
        fill.4.push(Some(shape.iter().product::<i64>()));
        let manager = p.getattr("coords")?;
        let manager = manager.cast::<Manager>()?;
        for entry in &manager.get().inner.entries {
            let (def, family) = match &entry.coord {
                Coord::Numeric(c) => {
                    let def =
                        Def::of_numeric(c, limit).map_err(|e| crate::errors::to_py(py, e, None))?;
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
        for (name, t) in attrs_of(py, p)? {
            let k = (name, t.kind());
            if !attr_values.contains_key(&k) {
                attr_order.push(k.clone());
                attr_values.insert(k.clone(), (0..n).map(|_| None).collect());
            }
            if let Typed::Num(_, Some(u)) = &t {
                units.entry(k.clone()).or_insert_with(|| Some(u.clone()));
            }
            attr_values.get_mut(&k).expect("made above")[row] = Some(t);
        }
    }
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
                units: units.get(&k).cloned().flatten().map(Arc::from),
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
        attrs_complete: BooleanArray::from(vec![true; n]),
    };
    let relation = Relation {
        rows,
        coords: coord_cols,
        attrs: attr_cols,
        defs: Arc::new(defs),
        side: Arc::new(Side::default()),
    };
    let variants = variants_of(&relation);
    let meta = meta_of(&relation);
    Ok((
        Live { patches: live },
        Memory {
            relation,
            variants,
            meta,
        },
    ))
}

/// What a sort needs to know of a relation's coordinates.
fn variants_of(rel: &Relation) -> Variants {
    let mut kinds: Vec<(Arc<str>, Vec<&'static str>)> = vec![];
    let mut time_elsewhere = false;
    for c in &rel.coords {
        let kind: &'static str = match c.family {
            Family::Num => "num",
            Family::Str => "str",
            Family::Time | Family::Dur => "time",
        };
        if &*c.name == "time" && c.family != Family::Time {
            time_elsewhere = true;
        }
        match kinds.iter_mut().find(|(n, _)| *n == c.name) {
            Some((_, k)) => {
                if !k.contains(&kind) {
                    k.push(kind);
                    k.sort();
                }
            }
            None => kinds.push((c.name.clone(), vec![kind])),
        }
    }
    Variants {
        kinds,
        time_elsewhere,
    }
}

/// The attrs and coordinate variants a relation holds, as an index of it
/// would list them.
fn meta_of(rel: &Relation) -> Meta {
    let attrs = rel
        .attrs
        .iter()
        .map(|a| AttrMeta {
            name: a.name.clone(),
            kind: Arc::from(a.kind.name()),
            column: Arc::from(format!("{}__{}", sanitize(&a.name), a.kind.name())),
            units: a.units.clone(),
        })
        .collect();
    let mut coords: Vec<CoordMeta> = vec![];
    for c in &rel.coords {
        let relative = match c.family {
            Family::Time => Some(false),
            Family::Dur => Some(true),
            _ => None,
        };
        for i in 0..rel.len() {
            if !c.held(i) {
                continue;
            }
            let units = c.units.is_valid(i).then(|| Arc::from(c.units.value(i)));
            let dtype = c.dtype.is_valid(i).then(|| Arc::from(c.dtype.value(i)));
            let one = CoordMeta {
                name: c.name.clone(),
                kind: Arc::from(c.family.kind()),
                units,
                relative,
                dtype,
            };
            if !coords.contains(&one) {
                coords.push(one);
            }
        }
    }
    coords.sort_by(|a, b| {
        (&a.name, &a.kind, &a.units, a.relative).cmp(&(&b.name, &b.kind, &b.units, b.relative))
    });
    Meta { attrs, coords }
}
