//! What a chunk's output carries and loads as, judged by its own members
//! rather than its partition's (`_carried_columns` given the outputs,
//! `_unit_converted_dtypes`).

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::Array;

use super::cells::{self, Key};
use super::chunk::Host;
use super::output::Conflict;
use super::police;
use crate::error::Result;
use crate::relation::Relation;
use crate::values::DType;

/// A dtype, and the units its data convert from and to.
type Conversion = (Arc<str>, Arc<str>, Arc<str>);

pub(super) struct Attributes {
    /// Under `drop`, the values of each attr a partition drops, which an
    /// output keeps where its own members agree on it; a coordinate's
    /// envelope keeps its partition's verdict.
    dropped: Vec<Option<Vec<Key>>>,
    /// Each row's data units, which loading converts members to unless
    /// the policy raises.
    units: Option<Vec<Key>>,
    converted: HashMap<Conversion, Option<Arc<str>>>,
}

impl Attributes {
    /// The policed `columns` along `dim`, `keeps` each column's verdict per
    /// partition.
    pub fn new(
        rel: &Relation,
        dim: &str,
        columns: &[String],
        keeps: &[Vec<bool>],
        conflict: Conflict,
    ) -> Self {
        let coordinate = |column: &str| {
            ["_min", "_max", "_step", "_units"].iter().any(|suffix| {
                column
                    .strip_suffix(suffix)
                    .is_some_and(|name| rel.coords_named(name).next().is_some())
            })
        };
        let dropped = columns
            .iter()
            .zip(keeps)
            .map(|(column, kept)| {
                let settled = conflict == Conflict::Drop && kept.contains(&false);
                (settled && !coordinate(column))
                    .then(|| police::column_values(rel, column, dim, false))
            })
            .collect();
        Self {
            dropped,
            units: (conflict != Conflict::Raise).then(|| cells::values(rel, "data_units", false)),
            converted: HashMap::new(),
        }
    }

    /// Which columns an output of `members` (relation rows) carries, given
    /// its partition's verdict on each.
    pub fn carried(&self, partition: impl Iterator<Item = bool>, members: &[usize]) -> Vec<bool> {
        partition
            .zip(&self.dropped)
            .map(|(kept, dropped)| match dropped {
                Some(values) if !kept => members
                    .first()
                    .is_some_and(|&first| members.iter().all(|&i| values[i] == values[first])),
                _ => kept,
            })
            .collect()
    }

    /// The dtype an output of `members` loads as, its members converted to
    /// the first data units any states and promoted in the order they load,
    /// the top one first when descending. A member of unknown dtype, or in
    /// units which cannot convert, leaves `original` for loading to settle.
    pub fn dtype(
        &mut self,
        rel: &Relation,
        members: &[usize],
        descending: bool,
        original: Arc<str>,
        host: &mut dyn Host,
    ) -> Result<Arc<str>> {
        let Some(units) = &self.units else {
            return Ok(original);
        };
        let stated = |i: usize| match &units[i] {
            Key::Str(unit) => Some(unit.clone()),
            _ => None,
        };
        let Some(target) = members.iter().find_map(|&i| stated(i)) else {
            return Ok(original);
        };
        if members
            .iter()
            .all(|&i| stated(i).is_none_or(|u| u == target))
        {
            return Ok(original);
        }
        let mut types = Vec::with_capacity(members.len());
        for &i in members {
            let dtypes = &rel.rows.dtype;
            if !dtypes.is_valid(i) || dtypes.value(i).is_empty() {
                return Ok(original);
            }
            let mut dtype: Arc<str> = Arc::from(dtypes.value(i));
            if let Some(unit) = stated(i).filter(|u| *u != target) {
                let key = (dtype, unit, target.clone());
                if !self.converted.contains_key(&key) {
                    let found = host.converted_dtype(&key.0, &key.1, &key.2)?;
                    self.converted.insert(key.clone(), found);
                }
                let Some(found) = &self.converted[&key] else {
                    return Ok(original);
                };
                dtype = found.clone();
            }
            let Some(dtype) = DType::named(&dtype) else {
                return Ok(original);
            };
            types.push(dtype);
        }
        if descending {
            types.reverse();
        }
        let mut loaded = types.into_iter();
        let Some(mut dtype) = loaded.next() else {
            return Ok(original);
        };
        for next in loaded {
            let Some(promoted) = DType::promote(&dtype, &next) else {
                return Ok(original);
            };
            dtype = promoted;
        }
        Ok(Arc::from(dtype.to_string()))
    }
}
