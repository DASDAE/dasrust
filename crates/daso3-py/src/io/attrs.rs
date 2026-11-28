//! Attrs payloads validated by their reader's attrs class in batches, one
//! pydantic call per class rather than one per patch, and validated attrs
//! typed as the index types them (`_extract_attrs`).

use std::collections::HashSet;

use daso3_core::ids::Json;
use daso3_core::ids::read::Ids;
use daso3_core::index::names::{Status, status};
use daso3_core::index::records::{Attr, Value};
use daso3_core::io::kernels::found::Make;
use daso3_core::relation::Kind;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

/// The warnings a Python call gave, held: each one's category and message.
pub type Warnings = Vec<(Py<PyAny>, Py<PyAny>)>;

/// `f()`'s result and the warnings it gave, held rather than shown. The
/// caller's filters apply as `f` warns, so a warning they ignore is not
/// held and one they make an error is raised. `catch_warnings` swaps the
/// process's warning state, so one thread holds at a time (two at once
/// would each restore the other's state); while another thread holds, `f`
/// runs unheld, its warnings shown as they are issued, rather than wait
/// for a thread that may be waiting for this one.
pub fn holding<'py, T>(
    py: Python<'py>,
    f: impl FnOnce() -> PyResult<T>,
) -> PyResult<(T, Warnings)> {
    static ONE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let one = ONE.get_or_try_init(py, || {
        python!(py, "threading", "RLock")?
            .call0()
            .map(Bound::unbind)
    })?;
    let one = one.bind(py);
    if !one.call_method1("acquire", (false,))?.extract::<bool>()? {
        return Ok((f()?, vec![]));
    }
    let warnings = py.import("warnings")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("record", true)?;
    // the result is held through the exit, so the warnings are read either way
    let caught = (warnings.call_method("catch_warnings", (), Some(&kwargs)))
        .and_then(|catcher| crate::py::within(&catcher, |caught| Ok((f(), caught.clone()))));
    one.call_method0("release")?;
    let (out, caught) = caught?;
    let held = caught
        .try_iter()?
        .map(|w| {
            let w = w?;
            Ok((
                w.getattr("category")?.unbind(),
                w.getattr("message")?.unbind(),
            ))
        })
        .collect::<PyResult<_>>()?;
    Ok((out?, held))
}

/// What a validation gave, or None where it raised: dascore's reader
/// raises there too, its error its own. An interrupt or an exit is no
/// failure to validate, and is raised.
pub fn passed<T>(py: Python<'_>, made: PyResult<T>) -> PyResult<Option<T>> {
    match made {
        Ok(x) => Ok(Some(x)),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyException>(py) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Give held warnings, in order.
pub fn give(py: Python<'_>, held: &Warnings) -> PyResult<()> {
    let warn = python!(py, "warnings", "warn")?;
    for (category, message) in held {
        warn.call1((message.bind(py), category.bind(py)))?;
    }
    Ok(())
}

/// A payload's validated dump, and the warnings validating it gave.
pub type Validated<'py> = (Bound<'py, PyDict>, Warnings);

/// `TypeAdapter(list[cls])`, the validator and serializer of lists of an
/// attrs class, made once per class for the process.
pub fn adapter<'py>(cls: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    static MADE: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    let py = cls.py();
    let made = MADE.get_or_init(py, || PyDict::new(py).unbind()).bind(py);
    if let Some(found) = made.get_item(cls)? {
        return Ok(found);
    }
    let listed = python!(py, "builtins", "list")?.get_item(cls)?;
    let adapter = python!(py, "pydantic", "TypeAdapter")?.call1((listed,))?;
    made.set_item(cls, &adapter)?;
    Ok(adapter)
}

/// An attrs class: its validator of lists, and the defaults it declares
/// beyond `PatchAttrs`'.
struct Class {
    cls: Py<PyAny>,
    /// `TypeAdapter(list[cls])`.
    adapter: Py<PyAny>,
    defaults: Vec<(String, Py<PyAny>)>,
    /// Whether JSON restates every default.
    exact: bool,
    /// The defaults as JSON, where there are any and JSON restates them.
    restated: Option<String>,
}

/// The attrs classes met so far, and `PatchAttrs`' own fields.
pub struct Classes {
    known: Vec<Class>,
    base: HashSet<String>,
}

/// A patch's typed attrs, whether they are all it holds, and their dtypes
/// and defaults as JSON.
pub type Typed = (Vec<Attr>, bool, Option<String>, Option<String>);

impl Classes {
    pub fn new(py: Python<'_>) -> PyResult<Classes> {
        let fields = python!(py, "dascore.core.attrs", "PatchAttrs")?.getattr("model_fields")?;
        let base = fields
            .try_iter()?
            .map(|x| x?.extract())
            .collect::<PyResult<_>>()?;
        Ok(Classes {
            known: vec![],
            base,
        })
    }

    fn class(&mut self, cls: &Bound<'_, PyAny>) -> PyResult<&Class> {
        if let Some(at) = self.known.iter().position(|c| c.cls.is(cls)) {
            return Ok(&self.known[at]);
        }
        let py = cls.py();
        let adapter = adapter(cls)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("call_default_factory", true)?;
        let mut defaults = vec![];
        for (name, field) in cls.getattr("model_fields")?.cast::<PyDict>()?.iter() {
            let name: String = name.extract()?;
            if !self.base.contains(&name) {
                let default = field.call_method("get_default", (), Some(&kwargs))?;
                defaults.push((name, default.unbind()));
            }
        }
        let mut exact = true;
        for (_, value) in &defaults {
            exact &= json_exact(value.bind(py))?;
        }
        let restated = if exact && !defaults.is_empty() {
            let dict = PyDict::new(py);
            for (name, value) in &defaults {
                dict.set_item(name, value.bind(py))?;
            }
            let kwargs = PyDict::new(py);
            kwargs.set_item("sort_keys", true)?;
            Some(
                python!(py, "json", "dumps")?
                    .call((dict,), Some(&kwargs))?
                    .extract()?,
            )
        } else {
            None
        };
        self.known.push(Class {
            cls: cls.clone().unbind(),
            adapter: adapter.unbind(),
            defaults,
            exact,
            restated,
        });
        Ok(self.known.last().expect("just pushed"))
    }

    /// Payloads of one class validated as the reader validates each (`make`)
    /// and dumped: in one call where the class makes and dumps itself as
    /// pydantic's models do and all of them validate, else one by one. Each
    /// one's dump, or None where it does not validate, and the warnings
    /// validating it gave.
    pub fn validate<'py>(
        &mut self,
        cls: &Bound<'py, PyAny>,
        make: Make,
        payloads: &[Bound<'py, PyDict>],
    ) -> PyResult<Vec<Option<Validated<'py>>>> {
        let py = cls.py();
        let adapter = self.class(cls)?.adapter.bind(py).clone();
        if plain(cls, make)? && plain_dump(cls)? {
            let validated = || -> PyResult<Vec<Bound<'py, PyDict>>> {
                let models = adapter.call_method1("validate_python", (payloads,))?;
                dumped(&adapter.call_method1("dump_python", (models,))?)
            };
            if let Some((dumps, held)) = passed(py, holding(py, validated))? {
                let mut out: Vec<_> = dumps.into_iter().map(|d| Some((d, vec![]))).collect();
                // the warnings all of them gave, held with the first
                if let Some(Some((_, first))) = out.first_mut() {
                    *first = held;
                }
                return Ok(out);
            }
        }
        payloads
            .iter()
            .map(|p| {
                let one = || -> PyResult<Bound<'py, PyDict>> {
                    let made = super::meta::made(cls, make, p)?;
                    Ok(made.call_method0("model_dump")?.cast_into::<PyDict>()?)
                };
                passed(py, holding(py, one))
            })
            .collect()
    }

    /// Validated attrs typed as `_extract_attrs` types them, with the ids a
    /// read stamped in place of those the payload stated.
    pub fn typed(
        &mut self,
        cls: &Bound<'_, PyAny>,
        dump: &Bound<'_, PyDict>,
        ids: Option<&Ids>,
    ) -> PyResult<Typed> {
        let py = cls.py();
        self.class(cls)?;
        let class = self.known.iter().find(|c| c.cls.is(cls)).expect("just met");
        let mut out = vec![];
        let mut complete = class.exact;
        let mut dtypes: Vec<(String, String)> = vec![];
        for (key, value) in dump.iter() {
            let name: String = key.extract()?;
            let standing = status(&name);
            if standing == Status::Reserved {
                let msg = format!(
                    "Skipping reserved attr name {}; it collides with a structural index \
                     column. The attr stays on the patch but is not queryable through the spool.",
                    PyString::new(py, &name).repr()?
                );
                let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
                PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 2)?;
                complete = false;
            }
            if standing != Status::Ok {
                if !self.base.contains(&name) && !name.starts_with('_') {
                    complete = false;
                }
                continue;
            }
            let stamped = ids.and_then(|ids| match name.as_str() {
                "origin_id" => Some(ids.origin_id.as_str()),
                "data_id" => Some(ids.data_id.as_str()),
                _ => None,
            });
            let typed = match stamped {
                Some(id) => Some(Typed1::text(id)),
                None if name == "data_id" => Some(Typed1::text(&value.str()?.to_string())),
                None => typed_value(&value)?,
            };
            match typed {
                Some(t) => {
                    if t.units.is_some() {
                        complete = false;
                    } else if t.kind == Kind::Num && number(&value)? {
                        let (dtype, kept) = precision(&value, &t.value)?;
                        complete &= kept;
                        dtypes.push((name.clone(), dtype));
                    }
                    out.push(Attr {
                        name,
                        kind: t.kind,
                        value: t.value,
                        units: t.units,
                    });
                }
                None => match class.defaults.iter().find(|(n, _)| *n == name) {
                    Some((_, default)) => {
                        let default = default.bind(py);
                        complete = complete
                            && value.get_type().is(default.get_type())
                            && value.eq(default)?;
                    }
                    None => {
                        if !self.base.contains(&name) || !missing(&value)? {
                            complete = false;
                        }
                    }
                },
            }
        }
        let dtypes = (!dtypes.is_empty()).then(|| {
            let items: Vec<String> = dtypes
                .iter()
                .map(|(n, d)| format!("{}: {}", Json::str(n).compact(), Json::str(d).compact()))
                .collect();
            format!("{{{}}}", items.join(", "))
        });
        let defaults = class.restated.clone().filter(|_| complete);
        Ok((out, complete, dtypes, defaults))
    }
}

/// A list of dumps as dicts.
fn dumped<'py>(dumps: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    dumps
        .try_iter()?
        .map(|d| Ok(d?.cast_into::<PyDict>()?))
        .collect()
}

/// Whether a class makes itself the `make` way as `PatchAttrs` does, so
/// validating its payloads as a list runs the same validators.
fn plain(cls: &Bound<'_, PyAny>, make: Make) -> PyResult<bool> {
    let py = cls.py();
    let base = python!(py, "dascore.core.attrs", "PatchAttrs")?;
    let same =
        |name: &str| -> PyResult<bool> { Ok(function(cls, name)?.is(function(base, name)?)) };
    Ok(same("__init__")?
        && match make {
            Make::Call | Make::Dict => true,
            Make::FromDict => same("from_dict")?,
            Make::Validate => same("model_validate")?,
        })
}

/// The function a class's method of a name runs.
fn function<'py>(cls: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let attr = cls.getattr(name)?;
    Ok(attr.getattr_opt("__func__")?.unwrap_or(attr))
}

/// Whether a class dumps itself as `PatchAttrs` does, so dumping a list of
/// them gives each one's `model_dump()`.
fn plain_dump(cls: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = cls.py();
    let base = python!(py, "dascore.core.attrs", "PatchAttrs")?;
    Ok(cls.getattr("model_dump")?.is(base.getattr("model_dump")?))
}

/// Instances' dumps (`model_dump()` each), in one call for a class which
/// dumps itself as `PatchAttrs` does.
pub fn dumps<'py>(
    cls: &Bound<'py, PyAny>,
    items: &[Bound<'py, PyAny>],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if plain_dump(cls)? {
        return dumped(&adapter(cls)?.call_method1("dump_python", (items,))?);
    }
    items
        .iter()
        .map(|x| Ok(x.call_method0("model_dump")?.cast_into::<PyDict>()?))
        .collect()
}

/// `_json_exact`: whether JSON hands back the same value of the same type.
fn json_exact(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_exact_instance_of::<PyFloat>() {
        return Ok(value.extract::<f64>()?.is_finite());
    }
    Ok(value.is_none()
        || value.is_exact_instance_of::<PyString>()
        || value.is_exact_instance_of::<PyBool>()
        || value.is_exact_instance_of::<PyInt>())
}

/// One typed attr value (dascore's `TypedValue`).
struct Typed1 {
    kind: Kind,
    value: Value,
    units: Option<String>,
}

impl Typed1 {
    fn text(text: &str) -> Typed1 {
        Typed1 {
            kind: Kind::Str,
            value: Value::Str(text.to_string()),
            units: None,
        }
    }

    fn number(x: f64) -> Typed1 {
        Typed1 {
            kind: Kind::Num,
            value: Value::Num(x),
            units: None,
        }
    }
}

/// `typed_value`: the plain Python values attrs mostly hold typed here,
/// any other by dascore's own function.
fn typed_value(value: &Bound<'_, PyAny>) -> PyResult<Option<Typed1>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_exact_instance_of::<PyString>() {
        let text = value.cast::<PyString>()?.to_str()?;
        return Ok((!text.is_empty()).then(|| Typed1::text(text)));
    }
    if value.is_exact_instance_of::<PyBool>() {
        return Ok(Some(Typed1 {
            kind: Kind::Bool,
            value: Value::Bool(value.is_truthy()?),
            units: None,
        }));
    }
    if value.is_exact_instance_of::<PyFloat>() {
        let x: f64 = value.extract()?;
        return Ok((!x.is_nan()).then(|| Typed1::number(x)));
    }
    if value.is_exact_instance_of::<PyInt>()
        && let Ok(x) = value.extract::<i64>()
    {
        return Ok(Some(Typed1::number(x as f64)));
    }
    let py = value.py();
    let out = python!(py, "dascore.io.index.ingest", "typed_value")?.call1((value,))?;
    if out.is_none() {
        return Ok(None);
    }
    let kind: String = out.getattr("kind")?.extract()?;
    let kind = Kind::parse(&kind)
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("an attr kind: {kind}")))?;
    let v = out.getattr("value")?;
    let value = match kind {
        Kind::Num => Value::Num(v.extract()?),
        Kind::Str => Value::Str(v.extract()?),
        Kind::Bool => Value::Bool(v.is_truthy()?),
        Kind::Time | Kind::Dur => Value::Ticks(v.extract()?),
    };
    Ok(Some(Typed1 {
        kind,
        value,
        units: out.getattr("units")?.extract()?,
    }))
}

/// Whether a value is a Python or numpy number (`int | float | np.number`).
fn number(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_exact_instance_of::<PyFloat>() || value.is_exact_instance_of::<PyInt>() {
        return Ok(true);
    }
    let py = value.py();
    Ok(value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyFloat>()
        || value.is_instance(&crate::convert::numpy(py)?.getattr("number")?)?)
}

/// A number's dtype (`np.asarray(value).dtype.str`), and whether its typed
/// float holds it exactly, as the index needs to restate it.
fn precision(value: &Bound<'_, PyAny>, typed: &Value) -> PyResult<(String, bool)> {
    let Value::Num(x) = typed else {
        unreachable!("a number types as a number")
    };
    if value.is_exact_instance_of::<PyFloat>() {
        return Ok(("<f8".to_string(), true));
    }
    if value.is_exact_instance_of::<PyInt>()
        && let Ok(v) = value.extract::<i64>()
    {
        return Ok(("<i8".to_string(), *x as i128 == v as i128));
    }
    let py = value.py();
    let dtype = crate::convert::numpy(py)?
        .getattr("asarray")?
        .call1((value,))?
        .getattr("dtype")?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    let kept = match kind.as_str() {
        "i" | "u" => {
            let int = python!(py, "builtins", "int")?;
            int.call1((*x,))?.eq(int.call1((value,))?)?
        }
        "f" => value.eq(*x)?,
        _ => true,
    };
    Ok((dtype.getattr("str")?.extract()?, kept))
}

/// `_is_missing`: None, NaN or NaT, or an empty string.
fn missing(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    if value.is_none() {
        return Ok(true);
    }
    if let Ok(text) = value.cast::<PyString>() {
        return Ok(text.to_str()?.is_empty());
    }
    let py = value.py();
    python!(py, "dascore.utils.attrs", "_is_missing")?
        .call1((value,))?
        .is_truthy()
}
