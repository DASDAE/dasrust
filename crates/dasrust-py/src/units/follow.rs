//! Whether dascore's unit registry is still the one the core's table holds.
//!
//! dascore's registry is a public, mutable pint registry, and pint's
//! `define` neither rebuilds its caches nor marks the change. So the core
//! compares the registry itself: once, where it first asks for it, against
//! the table's digest (`core::REGISTRY`) of its definitions and of the
//! functions that read and sort units, with its settings as dascore makes
//! them; then on each answer the settings again, the units pint has added
//! since (each must be a prefixed unit it made as it parsed), and every
//! entry the answer read (`Reads`), each the definition found there at
//! first.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use dasrust_core::units::registry::{self, Read, Reads, Table};
use dasrust_core::units::{self as core};
use dasrust_core::values::ids::digest;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::MutexExt;
use pyo3::types::{PyDict, PyList, PyString};
use rustc_hash::FxHashMap;

/// dascore's registry as the core found it: None until it looks, then
/// None within where it is not the table's and the core leaves it to pint.
static LIVE: Mutex<Option<Option<Live>>> = Mutex::new(None);
/// Whether the core found dascore's registry the table's, as it first
/// looked: the unit strings it read since were read as the table reads them.
static FOUND: AtomicBool = AtomicBool::new(false);

/// Whether the core found dascore's registry the table's (`FOUND`).
pub fn found() -> bool {
    FOUND.load(Ordering::Relaxed)
}

/// A registry found to be the table's, and what it held then.
struct Live {
    ureg: Py<PyAny>,
    /// The layers of its units, which a context's redefinitions add to.
    layers: Py<PyList>,
    formatter: Py<PyAny>,
    sort: Py<PyAny>,
    steps: Py<PyAny>,
    each: Vec<Py<PyAny>>,
    /// `_units`, `_prefixes`, `_dimensions` and `_suffixes`, and their sizes.
    tables: [Py<PyDict>; 4],
    sizes: [usize; 4],
    /// Each prefix's converter, which the prefixed units pint makes share,
    /// and the prefix's name.
    converters: FxHashMap<usize, String>,
    /// The default system's base units, each root unit's mapping, and its
    /// items as found.
    system: System,
    /// Each entry the table has, its key as a Python string, and what it held.
    held: FxHashMap<Read, (Py<PyAny>, Py<PyAny>)>,
    /// The prefixed units found as pint makes them, to look at once each.
    made: FxHashMap<(u8, u16), Py<PyAny>>,
}

/// The default system's base units as found: pint's mapping of each root
/// unit to the units `_get_base_units` gives for it.
struct System {
    systems: Py<PyDict>,
    system: Py<PyAny>,
    base: Py<PyDict>,
    /// Each root unit's key, its mapping, and the mapping's items.
    each: Vec<Mapping>,
}

/// A root unit's key, pint's mapping of it, and the mapping's items.
type Mapping = (Py<PyAny>, Py<PyAny>, Vec<(Py<PyAny>, Py<PyAny>)>);

impl System {
    fn found(ureg: &Bound<'_, PyAny>) -> PyResult<System> {
        let systems = ureg.getattr("_systems")?.cast_into::<PyDict>()?;
        let system = ureg.call_method1("get_system", (core::SYSTEM,))?;
        let base = system.getattr("base_units")?.cast_into::<PyDict>()?;
        let mut each = vec![];
        for (key, mapping) in base.iter() {
            let items = mapping.cast::<PyDict>()?.iter();
            let items = items.map(|(k, v)| (k.unbind(), v.unbind())).collect();
            each.push((key.unbind(), mapping.unbind(), items));
        }
        Ok(System {
            systems: systems.unbind(),
            system: system.unbind(),
            base: base.unbind(),
            each,
        })
    }

    /// Whether the base units are still as found: the same system, mapping
    /// and items, each the object found.
    fn holds(&self, py: Python<'_>) -> PyResult<bool> {
        let systems = self.systems.bind(py);
        let system = self.system.bind(py);
        let base = self.base.bind(py);
        if !(systems
            .get_item(core::SYSTEM)?
            .is_some_and(|s| s.is(system))
            && system.getattr(intern!(py, "base_units"))?.is(base)
            && base.len() == self.each.len())
        {
            return Ok(false);
        }
        for (key, mapping, items) in &self.each {
            let mapping = mapping.bind(py);
            if !base.get_item(key)?.is_some_and(|m| m.is(mapping)) {
                return Ok(false);
            }
            let mapping = mapping.cast::<PyDict>()?;
            if mapping.len() != items.len() {
                return Ok(false);
            }
            for (k, v) in items {
                if !mapping.get_item(k)?.is_some_and(|x| x.is(v.bind(py))) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

/// Whether the answer that made these reads is pint's for the registry
/// dascore holds; false too where looking raises.
pub fn follows(py: Python<'_>, reads: &Reads) -> bool {
    look(py, reads).unwrap_or(false)
}

fn look(py: Python<'_>, reads: &Reads) -> PyResult<bool> {
    let mut live = LIVE
        .lock_py_attached(py)
        .unwrap_or_else(PoisonError::into_inner);
    if live.is_none() {
        let ureg = python!(py, "dascore.units", "get_registry")?.call0()?;
        let found = Live::found(&ureg).unwrap_or(None);
        FOUND.store(found.is_some(), Ordering::Relaxed);
        *live = Some(found);
    }
    let Some(Some(found)) = live.as_mut() else {
        return Ok(false);
    };
    let ureg = found.ureg.clone_ref(py).into_bound(py);
    if !found.settled(&ureg)? {
        return Ok(false);
    }
    if !found.grown(py)? {
        *live = Some(None);
        return Ok(false);
    }
    if reads.based() && !found.system.holds(py)? {
        return Ok(false);
    }
    for read in reads.iter() {
        if !found.holds(py, read)? {
            return Ok(false);
        }
    }
    Ok(true)
}

impl Live {
    /// What a registry holds where it is the table's; None where not.
    fn found(ureg: &Bound<'_, PyAny>) -> PyResult<Option<Live>> {
        let py = ureg.py();
        let formatter = ureg.getattr("formatter")?;
        let sort = formatter.getattr("default_sort_func")?;
        let steps = ureg.getattr("preprocessors")?;
        let each = steps.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let table = |name: &str| -> PyResult<Py<PyDict>> {
            Ok(ureg.getattr(name)?.cast_into::<PyDict>()?.unbind())
        };
        // pint's contexts layer units over the registry's own: a chain
        // of the one dict, but where a context redefines units
        let layers = ureg
            .getattr("_units")?
            .getattr("maps")?
            .cast_into::<PyList>()?;
        let units = layers.get_item(layers.len() - 1)?.cast_into::<PyDict>()?;
        let tables = [
            units.unbind(),
            table("_prefixes")?,
            table("_dimensions")?,
            table("_suffixes")?,
        ];
        let sizes = tables.each_ref().map(|t| t.bind(py).len());
        let mut converters = FxHashMap::default();
        for prefix in tables[1].bind(py).values() {
            let name: String = prefix.getattr("name")?.extract()?;
            if !name.is_empty() {
                converters.insert(prefix.getattr("converter")?.as_ptr() as usize, name);
            }
        }
        let system = System::found(ureg)?;
        let mut live = Live {
            ureg: ureg.clone().unbind(),
            layers: layers.unbind(),
            formatter: formatter.unbind(),
            sort: sort.clone().unbind(),
            steps: steps.unbind(),
            each: each.iter().map(|s| s.clone().unbind()).collect(),
            tables,
            sizes,
            converters,
            system,
            held: FxHashMap::default(),
            made: FxHashMap::default(),
        };
        if !live.settled(ureg)? || live.fingerprint(ureg)? != core::REGISTRY {
            return Ok(None);
        }
        for read in Read::every() {
            let (table, key) = read.place();
            let Some((key, value)) = live.entry(py, table, &key)? else {
                return Ok(None);
            };
            live.held.insert(read, (key.unbind(), value.unbind()));
        }
        Ok(Some(live))
    }

    fn table<'py>(&self, py: Python<'py>, table: Table) -> &Bound<'py, PyDict> {
        self.tables[match table {
            Table::Units => 0,
            Table::Prefixes => 1,
            Table::Dimensions => 2,
        }]
        .bind(py)
    }

    /// An entry, with the key object the table holds it by.
    fn entry<'py>(
        &self,
        py: Python<'py>,
        table: Table,
        key: &str,
    ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
        let key = PyString::new(py, key).into_any();
        let found = self.table(py, table).get_item(&key)?;
        Ok(found.map(|value| (key, value)))
    }

    /// Whether the registry's settings are dascore's still: the format
    /// `~` by unit names and in no locale, the default system the table's,
    /// no reducing of dimensions, no converting to preferred units, plain
    /// numbers for magnitudes, names read case for case, the same
    /// preprocessors, and no context redefining units.
    fn settled(&self, ureg: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = ureg.py();
        let formatter = ureg.getattr(intern!(py, "formatter"))?;
        let format = formatter.getattr(intern!(py, "default_format"))?;
        let sort = formatter.getattr(intern!(py, "default_sort_func"))?;
        let system = ureg.getattr(intern!(py, "default_system"))?;
        let steps = ureg.getattr(intern!(py, "preprocessors"))?;
        let off = |name: &Bound<'_, PyString>| -> PyResult<bool> {
            Ok(!ureg.getattr(name)?.is_truthy()?)
        };
        let ok = formatter.is(self.formatter.bind(py))
            && format.cast::<PyString>().is_ok_and(|f| f == "~")
            && sort.is(self.sort.bind(py))
            && formatter.getattr(intern!(py, "locale"))?.is_none()
            && system.cast::<PyString>().is_ok_and(|s| s == core::SYSTEM)
            && off(intern!(py, "auto_reduce_dimensions"))?
            && off(intern!(py, "autoconvert_to_preferred"))?
            && off(intern!(py, "force_ndarray"))?
            && off(intern!(py, "force_ndarray_like"))?
            && ureg.getattr(intern!(py, "case_sensitive"))?.is_truthy()?
            && steps.is(self.steps.bind(py))
            && steps.len()? == self.each.len()
            && self.layers.bind(py).len() == 1;
        if !ok {
            return Ok(false);
        }
        for (i, step) in self.each.iter().enumerate() {
            if !steps.get_item(i)?.is(step.bind(py)) {
                return Ok(false);
            }
        }
        let sizes = &self.sizes;
        Ok((1..4).all(|t| self.tables[t].bind(py).len() == sizes[t]))
    }

    /// Whether the units pint holds are the ones found, but for prefixed
    /// units it has made since as it parsed; the sizes then grow to them.
    fn grown(&mut self, py: Python<'_>) -> PyResult<bool> {
        let units = self.tables[0].bind(py);
        let size = units.len();
        if size != self.sizes[0] {
            if size < self.sizes[0] {
                return Ok(false);
            }
            for (key, unit) in units.iter().skip(self.sizes[0]) {
                if !self.is_made(&key, &unit)? {
                    return Ok(false);
                }
            }
            self.sizes[0] = size;
        }
        Ok(true)
    }

    /// Whether pint made an entry as it parsed (`get_name`): under its own
    /// name, a prefix's name then a unit's, with that prefix's converter,
    /// no aliases, and one of the unit as its reference. An alias pint
    /// adds of such a unit holds it under another key, so is not one.
    fn is_made(&self, key: &Bound<'_, PyAny>, unit: &Bound<'_, PyAny>) -> PyResult<bool> {
        let py = unit.py();
        let converter = unit.getattr(intern!(py, "converter"))?;
        let Some(prefix) = self.converters.get(&(converter.as_ptr() as usize)) else {
            return Ok(false);
        };
        let Ok(key) = key.cast::<PyString>() else {
            return Ok(false);
        };
        let Some(rest) = key.to_str()?.strip_prefix(prefix.as_str()) else {
            return Ok(false);
        };
        let reference = unit.getattr(intern!(py, "reference"))?;
        Ok(unit.getattr(intern!(py, "name"))?.eq(key)?
            && unit.getattr(intern!(py, "aliases"))?.len()? == 0
            && reference.len()? == 1
            && reference
                .get_item(rest)
                .is_ok_and(|e| e.eq(1).unwrap_or(false)))
    }

    /// Whether an entry an answer read holds what it held at first; a
    /// prefixed unit pint makes, that it is none yet or the one pint makes.
    fn holds(&mut self, py: Python<'_>, read: Read) -> PyResult<bool> {
        let Read::Made(p, u) = read else {
            let (key, value) = &self.held[&read];
            let table = self.table(py, read.place().0);
            return Ok(table.get_item(key)?.is_some_and(|v| v.is(value.bind(py))));
        };
        let Some(made) = self.table(py, Table::Units).get_item(&*read.place().1)? else {
            return Ok(true);
        };
        if self.made.get(&(p, u)).is_some_and(|m| m.bind(py).is(&made)) {
            return Ok(true);
        }
        // as `get_name` makes it: the prefix's converter, one of the unit
        let (name, unit, symbol) = registry::made(p, u);
        let prefix = self.held[&Read::Prefix(p)].1.bind(py);
        let reference = made.getattr("reference")?;
        let ok = made.getattr("name")?.eq(&name)?
            && made.getattr("converter")?.is(&prefix.getattr("converter")?)
            && made.getattr("aliases")?.len()? == 0
            && reference.len()? == 1
            && reference.get_item(unit)?.eq(1)?
            && match symbol {
                Some(symbol) => made.getattr("defined_symbol")?.eq(symbol)?,
                None => true,
            };
        if ok {
            self.made.insert((p, u), made.unbind());
        }
        Ok(ok)
    }

    /// The digest the generator's `fingerprint` takes, of this registry.
    fn fingerprint(&self, ureg: &Bound<'_, PyAny>) -> PyResult<String> {
        let py = ureg.py();
        let replaced = registry::replaced_names();
        let mut units = vec![];
        for (key, unit) in self.tables[0].bind(py).iter() {
            let made = self.is_made(&key, &unit)?;
            let key: String = key.extract()?;
            if !made && !replaced.contains(&key.as_str()) {
                units.push(format!("{key}\0{}\n", unit.repr()?));
            }
        }
        units.sort();
        let mut parts = units;
        for table in &self.tables[1..] {
            let mut rows = vec![];
            for (key, value) in table.bind(py).iter() {
                rows.push(format!("{}\0{}\n", key.extract::<String>()?, value.repr()?));
            }
            rows.sort();
            parts.extend(rows);
        }
        let system = ureg.call_method1("get_system", (core::SYSTEM,))?;
        parts.push(format!("{}\n", system.getattr("base_units")?.repr()?));
        let sort = self.sort.bind(py);
        for function in self.each.iter().map(|f| f.bind(py)).chain([sort]) {
            let module = function.getattr("__module__")?;
            parts.push(format!("{module}.{}\n", function.getattr("__qualname__")?));
        }
        Ok(digest(
            &parts.iter().map(|p| p.as_bytes()).collect::<Vec<_>>(),
        ))
    }
}
