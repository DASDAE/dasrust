//! Records into the index's attr columns: the canonical units each attr
//! column holds, and the values whose units cannot join it.
//!
//! One attr name occasionally carries units of another dimension from one
//! source to the next (a resolution in metres here, seconds there). One
//! column describes one canonical unit, so values whose units do not
//! convert to it are left out of the index, with a warning, rather than
//! failing the write. The canonical unit is the column's stored one, else
//! the first in sorted order of the units the write brings. The plan is
//! made before the write, since asking whether units convert is the
//! caller's; the write checks the stored units it was made from.

use std::collections::{HashMap, HashSet};

use crate::error::Category;
use crate::error::Result;
use crate::index::host::Host;
use crate::index::records::Attr;
use crate::relation::Kind;
use crate::values::text::py_repr;

/// An attr column's key.
pub type Key = (String, Kind);

/// What a write does about units, per attr column.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnitPlan {
    /// The stored units the plan was made from: absent where the column
    /// did not exist.
    pub stored: HashMap<Key, Option<String>>,
    /// The canonical units each column the write touches holds.
    pub canonical: HashMap<Key, Option<String>>,
    /// The (name, kind, units) whose values stay out.
    pub skip: HashSet<(String, Kind, String)>,
}

impl UnitPlan {
    /// Whether an attr's value goes into its column.
    pub fn keeps(&self, attr: &Attr) -> bool {
        match &attr.units {
            Some(u) => !self
                .skip
                .contains(&(attr.name.clone(), attr.kind, u.clone())),
            None => true,
        }
    }
}

/// Plan the units of some attrs against the columns' stored units
/// (`stored`, by key, where a column exists).
pub fn plan_units<'a>(
    attrs: impl IntoIterator<Item = &'a Attr>,
    stored: &HashMap<Key, Option<String>>,
    host: &mut dyn Host,
) -> Result<UnitPlan> {
    let units = attrs
        .into_iter()
        .map(|a| ((a.name.clone(), a.kind), a.units.clone()));
    plan_keyed(units, stored, host)
}

/// Plan the units columns are given in (each column's key and units, in
/// order) as `plan_units` plans attrs'.
pub fn plan_keyed(
    units: impl IntoIterator<Item = (Key, Option<String>)>,
    stored: &HashMap<Key, Option<String>>,
    host: &mut dyn Host,
) -> Result<UnitPlan> {
    let mut order: Vec<Key> = vec![];
    let mut seen: HashMap<Key, HashSet<Option<String>>> = HashMap::new();
    for (key, unit) in units {
        seen.entry(key.clone())
            .or_insert_with(|| {
                order.push(key);
                HashSet::new()
            })
            .insert(unit);
    }
    let mut plan = UnitPlan::default();
    for key in order {
        let mut units: Vec<&String> = seen[&key].iter().flatten().collect();
        units.sort();
        let held = stored.get(&key);
        let mut canonical = held.cloned().flatten();
        for unit in units {
            match &canonical {
                None => canonical = Some(unit.clone()),
                Some(c) if !host.units_compatible(c, unit)? => {
                    plan.skip.insert((key.0.clone(), key.1, unit.clone()));
                    let msg = format!(
                        "Attr {} has units {} incompatible with the indexed units {}; \
                         skipping these values in the index.",
                        py_repr(&key.0),
                        py_repr(unit),
                        py_repr(c)
                    );
                    host.warn(Category::User, &msg)?;
                }
                Some(_) => {}
            }
        }
        if let Some(held) = held {
            plan.stored.insert(key.clone(), held.clone());
        }
        plan.canonical.insert(key, canonical);
    }
    Ok(plan)
}
