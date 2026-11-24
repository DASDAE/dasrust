//! A lazy array made straight from columns, one member per row, as
//! dascore's `Recipe.from_columns` describes it, with nothing made per
//! member: a column of one value stays one value, and texts are held in
//! one buffer each.

use daso3_core::lazy::chunk::{Kept, Stores};
use daso3_core::lazy::columns::{Coded, Ints, Texts};
use daso3_core::lazy::laid::Laid;
use daso3_core::lazy::recipe::Recipe;
use daso3_core::lazy::source::OnChange;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use super::sample_dtype;
use crate::convert::{numpy, positions_in};

/// The keywords `Recipe.from_columns` takes.
const KEYWORDS: [&str; 11] = [
    "format",
    "version",
    "source_dtype",
    "key",
    "origin_id",
    "start",
    "extent",
    "axis",
    "base_uri",
    "dtype",
    "cast_via",
];

/// The array dascore's `Recipe.from_columns` describes: made from the
/// columns where they are what callers give in practice (texts, integers,
/// no casts, every member whole along the axis it is laid on), else from
/// dascore's recipe.
pub(super) fn from_columns(
    path: &Bound<'_, PyAny>,
    shape: &Bound<'_, PyAny>,
    kwargs: &Bound<'_, PyDict>,
) -> PyResult<Recipe> {
    // anything the columns cannot be read as, dascore reads, and refuses
    // in its own words
    let native = Columns::read(path, shape, kwargs).ok().flatten();
    if let Some(recipe) = native.and_then(Columns::recipe) {
        return Ok(recipe);
    }
    let py = path.py();
    let recipe = python!(py, "dascore.lazy.recipe", "Recipe")?.call_method(
        "from_columns",
        (path, shape),
        Some(kwargs),
    )?;
    super::dascore::recipe_of(&recipe)
}

/// A text column: one text for every member, or one each.
enum Text<'py> {
    One(Bound<'py, PyString>),
    Each(Vec<Bound<'py, PyString>>),
}

impl<'py> Text<'py> {
    /// A text, or a list, tuple or 1-d array of texts; None for anything
    /// else.
    fn read(value: Option<Bound<'py, PyAny>>) -> PyResult<Option<Text<'py>>> {
        let Some(value) = value else {
            return Ok(None);
        };
        if let Ok(text) = value.cast::<PyString>() {
            return Ok(Some(Text::One(text.clone())));
        }
        let listed = if value.is_instance(&numpy(value.py())?.getattr("ndarray")?)? {
            if value.getattr("ndim")?.extract::<usize>()? != 1 {
                return Ok(None);
            }
            value.call_method0("tolist")?
        } else if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
            value
        } else {
            return Ok(None);
        };
        let mut items = vec![];
        for item in listed.try_iter()? {
            match item?.cast_into::<PyString>() {
                Ok(text) => items.push(text),
                Err(_) => return Ok(None),
            }
        }
        Ok(Some(Text::Each(items)))
    }

    fn count(&self) -> Option<usize> {
        match self {
            Text::One(_) => None,
            Text::Each(items) => Some(items.len()),
        }
    }

    /// Each member's text, or the one text.
    fn texts(&self) -> PyResult<Vec<&str>> {
        match self {
            Text::One(text) => Ok(vec![text.to_str()?]),
            Text::Each(items) => items.iter().map(|t| t.to_str()).collect(),
        }
    }
}

/// Integers on each axis: one row every member shares, or a row each.
struct Table {
    values: Vec<i64>,
    ndim: usize,
    each: bool,
}

impl Table {
    /// A `(ndim,)` or `(n, ndim)` array of integers; None for any other.
    fn read(value: &Bound<'_, PyAny>) -> PyResult<Option<Table>> {
        let array = numpy(value.py())?
            .getattr("asarray")?
            .call1((value, "int64"))?;
        let dims: Vec<usize> = array.getattr("shape")?.extract()?;
        let values = positions_in(&array)?;
        Ok(match dims[..] {
            [ndim] => Some(Table {
                values,
                ndim,
                each: false,
            }),
            [_, ndim] => Some(Table {
                values,
                ndim,
                each: true,
            }),
            _ => None,
        })
    }

    fn count(&self) -> Option<usize> {
        self.each.then(|| self.values.len() / self.ndim.max(1))
    }

    fn get(&self, m: usize, a: usize) -> i64 {
        match self.each {
            true => self.values[m * self.ndim + a],
            false => self.values[a],
        }
    }

    /// Axis `a` of every member as a column.
    fn column(&self, count: usize, a: usize) -> Ints {
        match self.each {
            true => Ints::of(&(0..count).map(|m| self.get(m, a)).collect::<Vec<_>>()),
            false => Ints::same(self.values[a]),
        }
    }
}

/// The columns of a `from_columns` call, read.
struct Columns<'py> {
    texts: [Text<'py>; 5],
    lengths: Table,
    start: Option<Table>,
    extent: Option<Table>,
    axis: usize,
    stored: Bound<'py, PyAny>,
    dtype: Option<Bound<'py, PyAny>>,
}

impl<'py> Columns<'py> {
    /// The columns, where every one is of a kind read natively.
    fn read(
        path: &Bound<'py, PyAny>,
        shape: &Bound<'py, PyAny>,
        kwargs: &Bound<'py, PyDict>,
    ) -> PyResult<Option<Columns<'py>>> {
        let py = path.py();
        let arg = |name: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
            Ok(kwargs.get_item(name)?.filter(|x| !x.is_none()))
        };
        for (name, value) in kwargs.iter() {
            let name = name.extract::<String>()?;
            // None is the default of these alone; of any other it is a value
            let omitted = ["start", "extent", "dtype", "cast_via"].contains(&name.as_str());
            if !KEYWORDS.contains(&name.as_str()) || (value.is_none() && !omitted) {
                return Ok(None);
            }
        }
        let blank = || Some(PyString::new(py, "").into_any());
        let texts = [
            Text::read(Some(path.clone()))?,
            Text::read(arg("format")?)?,
            Text::read(arg("version")?)?,
            Text::read(arg("key")?.or_else(blank))?,
            Text::read(arg("origin_id")?.or_else(blank))?,
        ];
        let [
            Some(paths),
            Some(format),
            Some(version),
            Some(key),
            Some(origin),
        ] = texts
        else {
            return Ok(None);
        };
        let stored = arg("source_dtype")?;
        let ndarray = numpy(py)?.getattr("ndarray")?;
        let listed = |x: &Bound<'_, PyAny>| -> PyResult<bool> {
            Ok(x.is_instance_of::<PyList>()
                || x.is_instance_of::<PyTuple>()
                || x.is_instance(&ndarray)?)
        };
        let Some(stored) = stored else {
            return Ok(None);
        };
        let base_uri = arg("base_uri")?;
        if listed(&stored)?
            || arg("cast_via")?.is_some()
            || base_uri.is_some_and(|b| !b.is_instance_of::<PyString>())
        {
            return Ok(None);
        }
        let Some(lengths) = Table::read(shape)? else {
            return Ok(None);
        };
        let ndim = lengths.ndim;
        let table = |name: &str| -> PyResult<Option<Option<Table>>> {
            Ok(match arg(name)? {
                Some(value) => Some(Table::read(&value)?.filter(|t| t.ndim == ndim)),
                None => None,
            })
        };
        let (start, extent) = (table("start")?, table("extent")?);
        if matches!(start, Some(None)) || matches!(extent, Some(None)) {
            return Ok(None);
        }
        let axis: i64 = match arg("axis")? {
            Some(a) if !a.is_instance_of::<pyo3::types::PyBool>() => match a.extract() {
                Ok(a) => a,
                Err(_) => return Ok(None),
            },
            Some(_) => return Ok(None),
            None => 0,
        };
        let axis = if axis < 0 { axis + ndim as i64 } else { axis };
        if ndim == 0 || ndim > 64 || !(0..ndim as i64).contains(&axis) {
            return Ok(None);
        }
        Ok(Some(Columns {
            texts: [paths, format, version, key, origin],
            lengths,
            start: start.flatten(),
            extent: extent.flatten(),
            axis: axis as usize,
            stored,
            dtype: arg("dtype")?,
        }))
    }

    /// The members' count: that of every column given per member, else 1.
    fn count(&self) -> Option<usize> {
        let tables = [
            Some(&self.lengths),
            self.start.as_ref(),
            self.extent.as_ref(),
        ];
        let counts: Vec<usize> = self
            .texts
            .iter()
            .filter_map(Text::count)
            .chain(tables.into_iter().flatten().filter_map(Table::count))
            .collect();
        let count = counts.first().copied().unwrap_or(1);
        (count > 0 && counts.iter().all(|&c| c == count)).then_some(count)
    }

    /// The array, where each member is a whole slab along the axis, inside
    /// the array it reads, and no text a member needs is blank.
    fn recipe(self) -> Option<Recipe> {
        self.made().ok().flatten()
    }

    fn made(self) -> PyResult<Option<Recipe>> {
        let Some(count) = self.count() else {
            return Ok(None);
        };
        let (ndim, axis, lengths) = (self.lengths.ndim, self.axis, &self.lengths);
        for m in 0..count {
            for a in 0..ndim {
                let n = lengths.get(m, a);
                let s = self.start.as_ref().map_or(0, |t| t.get(m, a));
                let e = self.extent.as_ref().map_or(n, |t| t.get(m, a));
                let inside = s >= 0 && s.checked_add(n).is_some_and(|end| end <= e);
                if n <= 0 || !inside || (a != axis && n != lengths.get(0, a)) {
                    return Ok(None);
                }
            }
        }
        let texts: Vec<Vec<&str>> = self
            .texts
            .iter()
            .map(Text::texts)
            .collect::<PyResult<_>>()?;
        fn at<'a>(column: &[&'a str], m: usize) -> &'a str {
            column[if column.len() == 1 { 0 } else { m }]
        }
        if [&texts[0], &texts[1]]
            .iter()
            .any(|c| c.iter().any(|t| t.is_empty()))
        {
            return Ok(None);
        }
        // a member reading what the one before reads shares its source
        let mut rows: Vec<usize> = Vec::with_capacity(count);
        let mut codes: Vec<i64> = Vec::with_capacity(count);
        for m in 0..count {
            let same = m > 0 && texts.iter().all(|c| at(c, m) == at(c, m - 1));
            if !same {
                rows.push(m);
            }
            codes.push(rows.len() as i64 - 1);
        }
        let column = |c: &[&str]| match c.len() {
            1 => Texts::same(c[0]),
            _ => Texts::of(rows.iter().map(|&r| c[r])),
        };
        let py = self.stored.py();
        let np = numpy(py)?;
        let stored = np.getattr("dtype")?.call1((&self.stored,))?;
        let dtype = match &self.dtype {
            Some(d) => np.getattr("dtype")?.call1((d,))?,
            None => np.getattr("result_type")?.call1((&stored,))?,
        };
        // the dtype numpy allocates, which gives a zero-width text dtype a width
        let dtype = np.getattr("empty")?.call1((0, dtype))?.getattr("dtype")?;
        let stores = Stores {
            len: rows.len(),
            path: column(&texts[0]),
            format: column(&texts[1]),
            version: column(&texts[2]),
            key: column(&texts[3]),
            origin_id: column(&texts[4]),
            dtype: Coded::same(sample_dtype(&stored)?),
            layouts: None,
            stats: None,
            on_change: Coded::same(OnChange::Refuse),
            plain: vec![],
        };
        let laid = Laid {
            axis,
            widths: (0..ndim).map(|a| lengths.get(0, a)).collect(),
            lengths: (0..count).map(|m| lengths.get(m, axis)).collect(),
            start: (0..ndim)
                .map(|a| {
                    self.start
                        .as_ref()
                        .map_or(Ints::same(0), |t| t.column(count, a))
                })
                .collect(),
            extent: (0..ndim)
                .map(|a| self.extent.as_ref().unwrap_or(lengths).column(count, a))
                .collect(),
            source: Ints::of(&codes),
            cast: Coded::same(None),
            kept: Kept::Columns(Box::new(stores)),
            dtype: sample_dtype(&dtype)?,
        };
        Ok(Some(laid.recipe()))
    }
}
