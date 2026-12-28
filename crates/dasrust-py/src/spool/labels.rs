//! Selection by label at the edge (dascore's `_text_labels`): which
//! selectors name labels of a text coordinate, what the rows can tell of
//! them, and a spool with what they cut read, for a plan to state.

use std::sync::Arc;

use arrow_array::StringArray;
use dasrust_core::catalog::pred::{
    AttrPred, AttrTest, CoordPred, CoordTest, Labels, Matches, Pred,
};
use dasrust_core::catalog::replay::labels::cuts;
use dasrust_core::catalog::residual::Residuals;
use dasrust_core::relation::AttrValues;
use pyo3::prelude::*;
use pyo3::types::{PyFrozenSet, PyList, PySet, PyString};

use super::{Source, State, state};
use crate::errors::Raised;

/// Whether a selector names labels (`as_labels`): text, a list, set or array
/// of nothing else, or a compiled pattern.
pub fn names_labels(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    let text = |x: &Bound<'_, PyAny>| x.is_instance_of::<PyString>();
    if text(value) || value.is_instance(python!(py, "re", "Pattern")?)? {
        return Ok(true);
    }
    let array = value.is_instance(python!(py, "numpy", "ndarray")?)?
        && value.getattr("ndim")?.extract::<usize>()? == 1;
    let items = match array {
        true => value.call_method0("tolist")?,
        false => value.clone(),
    };
    if let Ok(list) = items.cast::<PyList>() {
        return Ok(list.iter().all(|item| text(&item)));
    }
    let set = items.is_instance_of::<PySet>() || items.is_instance_of::<PyFrozenSet>();
    Ok(set && items.try_iter()?.all(|item| item.is_ok_and(|x| text(&x))))
}

/// The texts a regex searches out.
fn matches(texts: Vec<String>, regex: &Bound<'_, PyAny>) -> PyResult<Matches> {
    let mut found = std::collections::HashSet::new();
    for t in texts {
        if regex.call_method1("search", (&t,))?.is_truthy()? {
            found.insert(Arc::from(t));
        }
    }
    Ok(Matches {
        texts: found,
        finder: super::residuals::erased(regex),
    })
}

/// The pattern `regex` over the texts of the attr `name`.
pub fn attr_pattern(s: &State, name: &str, regex: &Bound<'_, PyAny>) -> PyResult<Arc<Matches>> {
    let texts = s.distinct_texts(regex.py(), name)?;
    matches(texts, regex).map(Arc::new)
}

/// The labels `value`, as `names_labels` tells them apart, selects of the
/// coordinate `name`.
pub fn labels(s: &State, name: &str, value: &Bound<'_, PyAny>) -> PyResult<Labels> {
    if let Ok(text) = value.extract::<String>() {
        return Ok(Labels::of(&text));
    }
    match value.extract::<Vec<String>>() {
        Ok(texts) => Ok(Labels::among(&texts)),
        Err(_) => {
            let texts = s.lone_labels(value.py(), name)?;
            matches(texts, value).map(|m| Labels::Pattern(Arc::new(m)))
        }
    }
}

/// Search the patterns of these predicates again, over what the base of `s`
/// holds now.
pub fn searched_again(py: Python<'_>, s: &State, preds: &mut [Pred]) -> PyResult<()> {
    let regex = |m: &Matches| {
        let held = m.finder.downcast_ref::<Py<PyAny>>();
        held.expect("a regex").bind(py).clone()
    };
    for pred in preds {
        match pred {
            Pred::Attr(AttrPred { name, test }) => {
                if let AttrTest::Pattern(m) = test {
                    *m = attr_pattern(s, name, &regex(m))?;
                }
            }
            Pred::Coord(CoordPred { name, test }) => {
                if let CoordTest::Labels(held) = test
                    && let Labels::Pattern(m) = held
                {
                    *held = labels(s, name, &regex(m))?;
                }
            }
        }
    }
    Ok(())
}

/// The spool, what selections by label may cut read, as a plan of its rows
/// must state what is left (`_with_labels_cut`).
pub fn cut<'py>(spool: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    match state(spool)?.get().residuals(spool.py())?.by_label() {
        true => spool.call_method0("load_coords"),
        false => Ok(spool.clone()),
    }
}

/// Whether some row of a state loads through a plan (`plan_entries`): a
/// plan's, or a union's where a part is one or enters as one.
pub fn planned(py: Python<'_>, s: &State) -> PyResult<bool> {
    let Source::Union(u) = &s.source else {
        return Ok(matches!(s.source, Source::Plan(_)));
    };
    for (part, _) in &u.parts {
        let part = part.get();
        if u.restated || part.trims(py)? || planned(py, part)? {
            return Ok(true);
        }
    }
    Ok(false)
}

impl State {
    /// The selections the rows do not state in full
    /// (`PatchCatalog.residuals`): those by label only where one may cut
    /// some row.
    pub fn residuals(&self, py: Python<'_>) -> PyResult<&Residuals> {
        if !self.given.by_label() {
            return Ok(&self.given);
        }
        if self.unlabelled.get().is_none() {
            let rel = self.engine(py, |v| v.realized())?;
            let whole = cuts(&rel, self.given.log()).is_empty();
            let _ = self.unlabelled.set(whole.then(|| self.given.unlabelled()));
        }
        let stated = self.unlabelled.get().expect("set above");
        Ok(stated.as_ref().unwrap_or(&self.given))
    }

    /// Whether its selections trim what it loads, which its rows do not say.
    pub fn trims(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(!self.residuals(py)?.is_empty())
    }

    /// The distinct texts an attr holds, for a pattern to search.
    fn distinct_texts(&self, py: Python<'_>, name: &str) -> PyResult<Vec<String>> {
        self.ensure(py)?;
        if let Source::Directory(dir) = &self.source {
            return py.detach(|| dir.distinct_texts(name)).raised(py);
        }
        let rel = self.engine(py, |v| v.base.candidates(&[], None))?;
        let paths = (name == "source_path").then_some(&rel.rows.source_path);
        let attrs = rel.attrs_named(name).filter_map(|a| match &a.values {
            AttrValues::Str(v) => Some(v),
            _ => None,
        });
        let texts = |a: &StringArray| -> Vec<String> {
            let held = a.iter().flatten();
            held.map(String::from).collect()
        };
        Ok(once(paths.into_iter().chain(attrs).flat_map(texts)))
    }

    /// The labels patches hold alone on a coordinate, for a pattern to
    /// search.
    fn lone_labels(&self, py: Python<'_>, name: &str) -> PyResult<Vec<String>> {
        self.ensure(py)?;
        if let Source::Directory(dir) = &self.source {
            return py.detach(|| dir.lone_labels(name)).raised(py);
        }
        let rel = self.engine(py, |v| v.base.candidates(&[], None))?;
        let alone = rel.coords_named(name).flat_map(|c| {
            let ends = (0..rel.len()).map(|i| (c.lo.text(i), c.hi.text(i)));
            ends.filter(|(lo, hi)| lo == hi).filter_map(|(lo, _)| lo)
        });
        Ok(once(alone.map(String::from)))
    }
}

/// Each text once, where it is first seen.
fn once(texts: impl Iterator<Item = String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    texts.filter(|x| seen.insert(x.clone())).collect()
}
