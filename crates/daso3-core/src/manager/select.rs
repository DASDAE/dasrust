//! Selection across a manager: queries grouped so each dimension is asked
//! once per group, and a group's answers applied to the coordinates riding
//! each dimension (`CoordManager._select`).

use crate::coords::Coord;
use crate::coords::error::{Arg, Error, Kind, Result};
use crate::manager::CoordManager;
use crate::manager::build::{Form, Input, coord_dim_map};
use crate::manager::index::{Key, apply_indexers};

/// `_check_multiple_relative`: relative or sample queries refuse two
/// coordinates of one dimension. The message shows the queries, the call's
/// first input.
pub fn check_relative(cm: &CoordManager, names: &[String]) -> Result<()> {
    let dims: Vec<&Vec<String>> = names
        .iter()
        .filter_map(|n| cm.entry(n).map(|e| &e.dims))
        .collect();
    let distinct = dims.iter().enumerate().all(|(i, d)| !dims[..i].contains(d));
    if distinct {
        return Ok(());
    }
    let template = "Cannot use {} for query; some coords share a dimension.";
    Err(Error::new(Kind::Coord, template, vec![Arg::Input(0)]))
}

/// `_get_single_dim_kwarg_list`: the queried coordinates (sorted by name)
/// in groups that each use a dimension at most once.
pub fn groups(cm: &CoordManager, names: &[String]) -> Vec<Vec<String>> {
    let mut used: Vec<&String> = names.iter().filter(|n| cm.entry(n).is_some()).collect();
    used.sort();
    used.dedup();
    let dims = |n: &String| cm.entry(n).map(|e| e.dims.clone()).unwrap_or_default();
    let mut by_dims: Vec<(Vec<String>, Vec<String>)> = vec![];
    for name in &used {
        let on = dims(name);
        match by_dims.iter_mut().find(|(d, _)| *d == on) {
            Some((_, names)) => names.push((*name).clone()),
            None => by_dims.push((on, vec![(*name).clone()])),
        }
    }
    if by_dims.len() == used.len() {
        return if used.is_empty() {
            vec![]
        } else {
            vec![used.into_iter().cloned().collect()]
        };
    }
    let rounds = by_dims.iter().map(|(_, n)| n.len()).max().unwrap_or(0);
    (0..rounds)
        .map(|i| {
            by_dims
                .iter()
                .filter_map(|(_, names)| names.get(i).cloned())
                .collect()
        })
        .collect()
}

/// One group applied: the coordinates its queries gave, read again as
/// `_get_coord_dim_map` reads them, then each dimension's key applied.
pub fn apply(
    cm: &CoordManager,
    selected: Vec<(String, Coord)>,
    keys: &[(String, Key)],
    drop: bool,
    limit: usize,
) -> Result<CoordManager> {
    let inputs: Vec<Input> = selected
        .into_iter()
        .map(|(name, coord)| {
            let dims = cm.require(&name).map(|e| e.dims.clone())?;
            Ok(Input {
                name,
                form: Form::Nested {
                    dims,
                    shape: coord.shape().to_vec(),
                },
                coord: Some(coord),
            })
        })
        .collect::<Result<_>>()?;
    let (entries, _) = coord_dim_map(&inputs, &cm.dims, limit)?;
    let chosen: Vec<(String, Coord)> = entries.into_iter().map(|e| (e.name, e.coord)).collect();
    apply_indexers(cm, keys, &chosen, drop, limit)
}
