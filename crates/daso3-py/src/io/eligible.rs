//! Whether a dascore reader is the engine's to stand in for: its class one
//! of dascore's built-ins, and every method and function behind it
//! dascore's own definition with the source hash the engine was written
//! against. The hash is `scripts/pin_diff.py`'s, of the installed source.
//! A built-in that fails goes through dascore, with one warning per format
//! per process.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use daso3_core::io::detect::Detector;
use daso3_core::io::detect::steps::Step;
use daso3_core::io::readers::{self, GET_FORMAT, Mirror, Role};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

/// Each class judged so far, by its address and the extra mirrors it was
/// judged with (detection judges a class with none, a kernel with its own):
/// the identities of what was judged and the verdict.
static JUDGED: Mutex<Vec<(Key, Vec<usize>, Verdict)>> = Mutex::new(Vec::new());
type Key = (usize, usize, usize);
/// The formats warned of.
static WARNED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
/// Each module's definitions: qualified name -> (hash, first line, def line).
static DEFINITIONS: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
/// Each module's code as its installed source compiles: qualified name -> code.
static CODES: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
/// A qualified name as a module and the path inside it.
type Split = Option<(String, String)>;
/// Where each qualified name splits.
static SPLITS: Mutex<Option<HashMap<String, Split>>> = Mutex::new(None);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Detect(Detector),
    RuledOut,
    /// A built-in that is not dascore's own: the name that differs.
    Changed(&'static str),
    Other,
}

/// The engine's step for one reader of detection's order.
pub fn step(io: &Bound<'_, PyAny>, extra: &[Mirror]) -> PyResult<Step> {
    let py = io.py();
    let cls = io.get_type();
    let mut verdict = judged(&cls, extra)?;
    // a method set on the instance is the one dascore calls
    if matches!(verdict, Verdict::Detect(_) | Verdict::RuledOut) {
        if let Some(name) = shadowed(io, extra)? {
            verdict = Verdict::Changed(name);
        }
    }
    Ok(match verdict {
        Verdict::Detect(detector) => Step::Native {
            name: io.getattr("name")?.extract()?,
            version: io.getattr("version")?.extract()?,
            detector,
        },
        Verdict::RuledOut => Step::RuledOut,
        Verdict::Changed(name) => {
            warn_once(py, io, name)?;
            Step::Python
        }
        Verdict::Other => Step::Python,
    })
}

/// The first mirrored method the reader instance itself holds, if any.
fn shadowed(io: &Bound<'_, PyAny>, extra: &[Mirror]) -> PyResult<Option<&'static str>> {
    let Ok(own) = io.getattr("__dict__") else {
        return Ok(None);
    };
    let cls = io.get_type();
    let qualified = format!(
        "{}.{}",
        cls.getattr("__module__")?.extract::<String>()?,
        cls.getattr("__qualname__")?.extract::<String>()?
    );
    let listed = readers::builtin(&qualified).map_or(&[][..], |b| b.mirrors);
    for mirror in std::iter::once(&GET_FORMAT).chain(listed).chain(extra) {
        if let Some(attr) = mirror.attr() {
            if own.contains(attr)? {
                return Ok(Some(mirror.name()));
            }
        }
    }
    Ok(None)
}

fn warn_once(py: Python<'_>, io: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    let format: String = io.getattr("name")?.extract()?;
    let first = WARNED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(format.to_uppercase());
    if !first {
        return Ok(());
    }
    let msg = format!(
        "daso3 reads {format} files through dascore's reader: {name} is not the \
         definition daso3 stands in for."
    );
    let category = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(py, &category, &std::ffi::CString::new(msg)?, 1)
}

/// The class's verdict, judged again where anything judged changed.
fn judged(cls: &Bound<'_, pyo3::types::PyType>, extra: &[Mirror]) -> PyResult<Verdict> {
    let py = cls.py();
    let qualified = format!(
        "{}.{}",
        cls.getattr("__module__")?.extract::<String>()?,
        cls.getattr("__qualname__")?.extract::<String>()?
    );
    let Some(builtin) = readers::builtin(&qualified) else {
        return Ok(Verdict::Other);
    };
    let mirrors: Vec<Mirror> = std::iter::once(GET_FORMAT)
        .chain(builtin.mirrors.iter().copied())
        .chain(extra.iter().copied())
        .collect();
    let found = mirrors
        .iter()
        .map(|m| resolve(cls, m))
        .collect::<PyResult<Vec<_>>>()?;
    // each object, and the code it runs, so code replaced in place is seen
    let mut ids: Vec<usize> = vec![];
    for obj in &found {
        let Some(obj) = obj else {
            ids.extend([0, 0]);
            continue;
        };
        let func = if is_caster(obj)? {
            obj.getattr("func")?
        } else {
            obj.clone()
        };
        let code = func.getattr("__code__").map_or(0, |c| c.as_ptr() as usize);
        ids.extend([obj.as_ptr() as usize, code]);
    }
    // and the class bound at its name, so a rebinding is judged again
    let bound = lookup(py, &qualified)?;
    ids.push(bound.map_or(0, |b| b.as_ptr() as usize));
    let key = (cls.as_ptr() as usize, extra.as_ptr() as usize, extra.len());
    if let Some(seen) = cached(key, &ids) {
        return Ok(seen);
    }
    let mut verdict = match builtin.role {
        Role::Detect(d) => Verdict::Detect(d),
        Role::RuledOut => Verdict::RuledOut,
    };
    if !is_dascores(cls, &qualified)? {
        verdict = Verdict::Other;
    } else {
        for (mirror, obj) in mirrors.iter().zip(&found) {
            let ok = match obj {
                Some(obj) => unchanged(py, obj, mirror)?,
                None => false,
            };
            if !ok {
                verdict = Verdict::Changed(mirror.name());
                break;
            }
        }
    }
    let mut judged = JUDGED.lock().unwrap_or_else(|e| e.into_inner());
    judged.retain(|(k, _, _)| *k != key);
    judged.push((key, ids, verdict));
    Ok(verdict)
}

fn cached(key: Key, ids: &[usize]) -> Option<Verdict> {
    let judged = JUDGED.lock().unwrap_or_else(|e| e.into_inner());
    judged
        .iter()
        .find(|(k, seen, _)| *k == key && seen == ids)
        .map(|(_, _, v)| *v)
}

/// Whether the class is the one dascore's module defines.
fn is_dascores(cls: &Bound<'_, pyo3::types::PyType>, qualified: &str) -> PyResult<bool> {
    Ok(match lookup(cls.py(), qualified)? {
        Some(found) => found.is(cls),
        None => false,
    })
}

/// What a mirror names: the class's attribute, or the object at a
/// qualified name; None where there is none.
fn resolve<'py>(
    cls: &Bound<'py, pyo3::types::PyType>,
    mirror: &Mirror,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    match mirror.attr() {
        Some(attr) => Ok(cls.getattr(attr).ok()),
        None => lookup(cls.py(), mirror.name()),
    }
}

/// The object at a qualified name: a module, then attributes of it.
fn lookup<'py>(py: Python<'py>, name: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some((module, path)) = split(py, name)? else {
        return Ok(None);
    };
    // the module as imported, without the import machinery's own cost
    let loaded = python!(py, "sys", "modules")?.get_item(&module).ok();
    let mut obj = match loaded {
        Some(found) => found,
        None => py.import(&module)?.into_any(),
    };
    for part in path.split('.') {
        match obj.getattr(part) {
            Ok(next) => obj = next,
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(obj))
}

/// Whether an object is the definition a mirror names, unchanged: dascore's
/// type caster seen through, nothing else wrapping it, its code compiled
/// from that definition, whose source hash is the pin's.
fn unchanged(py: Python<'_>, obj: &Bound<'_, PyAny>, mirror: &Mirror) -> PyResult<bool> {
    let mut func = obj.clone();
    if is_caster(&func)? {
        func = func.getattr("func")?;
    }
    if func.hasattr("__wrapped__")? || !func.hasattr("__code__")? {
        return Ok(false);
    }
    let code = func.getattr("__code__")?;
    let Some((module, qualname)) = split(py, mirror.name())? else {
        return Ok(false);
    };
    if code.getattr("co_qualname")?.extract::<String>()? != qualname {
        return Ok(false);
    }
    let file = python!(py, "inspect", "getsourcefile")?.call1((py.import(&module)?,));
    let Ok(file) = file else { return Ok(false) };
    if !code.getattr("co_filename")?.eq(&file)? {
        return Ok(false);
    }
    let Some(found) = definition(py, &module, &qualname)? else {
        return Ok(false);
    };
    let (digest, first, def): (String, u32, u32) = found.extract()?;
    let line: u32 = code.getattr("co_firstlineno")?.extract()?;
    let expected = readers::hash(mirror.name()).unwrap_or("");
    if digest != expected || line < first || line > def {
        return Ok(false);
    }
    // the running code is the code that source compiles to
    match compiled(py, &module, &qualname)? {
        Some(own) => code.eq(own),
        None => Ok(false),
    }
}

/// Whether a function is dascore's type caster's wrapper.
fn is_caster(func: &Bound<'_, PyAny>) -> PyResult<bool> {
    let Ok(code) = func.getattr("__code__") else {
        return Ok(false);
    };
    let caster = pyo3::intern!(func.py(), "_type_caster.<locals>._wrapper");
    if !code.getattr("co_qualname")?.eq(caster)? {
        return Ok(false);
    }
    let file: String = code.getattr("co_filename")?.extract()?;
    Ok(std::path::Path::new(&file).ends_with("dascore/io/core.py"))
}

/// A qualified name as (module, qualified name inside it).
fn split(py: Python<'_>, name: &str) -> PyResult<Split> {
    if let Some(found) = SPLITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .get(name)
    {
        return Ok(found.clone());
    }
    let parts: Vec<&str> = name.split('.').collect();
    let mut out = None;
    for cut in (1..parts.len()).rev() {
        let module = parts[..cut].join(".");
        if py.import(&module).is_ok() {
            out = Some((module, parts[cut..].join(".")));
            break;
        }
    }
    let mut splits = SPLITS.lock().unwrap_or_else(|e| e.into_inner());
    splits
        .get_or_insert_with(HashMap::new)
        .insert(name.to_string(), out.clone());
    Ok(out)
}

/// A definition's (hash, first line, def line) in a module's installed
/// source, hashed as `scripts/pin_diff.py` hashes it; each module parsed once.
fn definition<'py>(
    py: Python<'py>,
    module: &str,
    qualname: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let all = DEFINITIONS
        .get_or_init(py, || PyDict::new(py).unbind())
        .bind(py);
    if !all.contains(module)? {
        all.set_item(module, definitions(py, module)?)?;
    }
    let table = all.get_item(module)?.expect("parsed above");
    table.cast_into::<PyDict>()?.get_item(qualname)
}

/// Every definition of a module, by qualified name.
fn definitions<'py>(py: Python<'py>, module: &str) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let source = python!(py, "inspect", "getsource")?.call1((py.import(module)?,));
    let Ok(source) = source else { return Ok(out) };
    let tree = python!(py, "ast", "parse")?.call1((source,))?;
    let mut todo: Vec<(String, Bound<'py, PyAny>)> = vec![(String::new(), tree.getattr("body")?)];
    let kinds = PyTuple::new(
        py,
        [
            python!(py, "ast", "FunctionDef")?,
            python!(py, "ast", "AsyncFunctionDef")?,
            python!(py, "ast", "ClassDef")?,
        ],
    )?;
    while let Some((prefix, body)) = todo.pop() {
        for node in body.cast_into::<PyList>()?.iter() {
            if !node.is_instance(&kinds)? {
                continue;
            }
            let name: String = node.getattr("name")?.extract()?;
            let qualified = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}.{name}")
            };
            let def: u32 = node.getattr("lineno")?.extract()?;
            let first = node
                .getattr("decorator_list")?
                .try_iter()?
                .map(|d| d?.getattr("lineno")?.extract::<u32>())
                .collect::<PyResult<Vec<u32>>>()?
                .into_iter()
                .min()
                .unwrap_or(def)
                .min(def);
            out.set_item(&qualified, (digest(py, &node)?, first, def))?;
            todo.push((qualified, node.getattr("body")?));
        }
    }
    Ok(out)
}

/// The code a module's installed source compiles to for a qualified name;
/// each module compiled once.
fn compiled<'py>(
    py: Python<'py>,
    module: &str,
    qualname: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let all = CODES.get_or_init(py, || PyDict::new(py).unbind()).bind(py);
    if !all.contains(module)? {
        let codes = PyDict::new(py);
        let found = py.import(module)?;
        let source = python!(py, "inspect", "getsource")?.call1((&found,));
        let file = python!(py, "inspect", "getsourcefile")?.call1((&found,));
        if let (Ok(source), Ok(file)) = (source, file) {
            // compiled with no flags of the calling frame: a caller under
            // `from __future__ import annotations` would make other code
            let top = python!(py, "builtins", "compile")?.call1((source, file, "exec", 0, true))?;
            let code_type = python!(py, "types", "CodeType")?;
            let mut todo = vec![top];
            while let Some(code) = todo.pop() {
                for c in code.getattr("co_consts")?.try_iter()? {
                    let c = c?;
                    if c.is_instance(code_type)? {
                        codes.set_item(c.getattr("co_qualname")?, &c)?;
                        todo.push(c);
                    }
                }
            }
        }
        all.set_item(module, codes)?;
    }
    let table = all.get_item(module)?.expect("compiled above");
    table.cast_into::<PyDict>()?.get_item(qualname)
}

/// pin_diff's digest of a definition: its syntax tree, its own name left out.
fn digest(py: Python<'_>, node: &Bound<'_, PyAny>) -> PyResult<String> {
    let unnamed = python!(py, "copy", "copy")?.call1((node,))?;
    unnamed.setattr("name", "")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("include_attributes", false)?;
    let text = python!(py, "ast", "dump")?.call((unnamed,), Some(&kwargs))?;
    let text = text.cast_into::<PyString>()?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("digest_size", 16)?;
    let blake = python!(py, "hashlib", "blake2b")?
        .call((text.call_method1("encode", ())?,), Some(&kwargs))?;
    blake.call_method0("hexdigest")?.extract()
}

/// For the tests: each name a reader mirrors, its hash at the pin as the
/// engine holds it, and as installed (None where it is missing).
#[pyfunction]
pub fn mirror_hashes(py: Python<'_>) -> PyResult<HashMap<String, (String, Option<String>)>> {
    let builtins = readers::BUILTINS.iter().flat_map(|b| b.mirrors);
    let kernels = daso3_core::io::kernels::KERNELS
        .iter()
        .flat_map(|k| k.mirrors());
    let mut out = HashMap::new();
    for mirror in std::iter::once(&GET_FORMAT).chain(builtins).chain(kernels) {
        let name = mirror.name();
        let found = match split(py, name)? {
            Some((module, qualname)) => definition(py, &module, &qualname)?
                .map(|d| d.get_item(0)?.extract::<String>())
                .transpose()?,
            None => None,
        };
        let expected = readers::hash(name).unwrap_or_default().to_string();
        out.insert(name.to_string(), (expected, found));
    }
    Ok(out)
}
