//! Riders of unknown range (dascore's `_forget` and `unknown_riders`). A
//! cut the index can't place on a rider's samples leaves the rider held,
//! with no range, step or identity, until its labels are read.

use std::sync::Arc;

use arrow_array::{Array, BooleanArray, UInt32Array};

use super::{Def, Relation, ints};
use crate::values::ids::digest;

/// The definition of a coordinate held with no range or identity: its kind,
/// dtype and units.
fn unknown_def(def: &Def) -> Def {
    let text = format!(
        "{:?}",
        ("unknown", def.family.kind(), &def.dtype, &def.units)
    );
    Def {
        key: Arc::from(format!("sum:{}", digest(&[text.as_bytes()]))),
        family: def.family,
        dtype: def.dtype.clone(),
        len: None,
        units: def.units.clone(),
        exact: false,
        min: None,
        max: None,
        step: None,
        terms: None,
        float: None,
        run_count: None,
        runs: vec![],
    }
}

impl Relation {
    /// State `name` unknown on these rows: held, with no range, step or
    /// identity.
    pub fn forget(&mut self, name: &str, rows: &[usize]) {
        let n = self.len();
        for c in 0..self.coords.len() {
            let col = &self.coords[c];
            if &*col.name != name {
                continue;
            }
            let mut mask = vec![false; n];
            for &i in rows.iter().filter(|&&i| col.held(i)) {
                mask[i] = true;
            }
            if !mask.contains(&true) {
                continue;
            }
            let defs = Arc::make_mut(&mut self.defs);
            let col = &mut self.coords[c];
            let codes: Vec<Option<u32>> = (0..n)
                .map(|i| {
                    let code = col.def.is_valid(i).then(|| col.def.value(i))?;
                    Some(match mask[i] {
                        true => defs.code(unknown_def(defs.get(code))),
                        false => code,
                    })
                })
                .collect();
            col.def = UInt32Array::from(codes);
            col.lo = col.lo.nulled(&mask);
            col.hi = col.hi.nulled(&mask);
            col.step = col.step.nulled(&mask);
            let kept = |a: &arrow_array::Int64Array| {
                ints((0..n).map(|i| (!mask[i] && a.is_valid(i)).then(|| a.value(i))))
            };
            col.len = kept(&col.len);
            col.num = kept(&col.num);
            col.den = kept(&col.den);
            col.phase = kept(&col.phase);
            col.exact = BooleanArray::from(
                (0..n)
                    .map(|i| {
                        col.exact
                            .is_valid(i)
                            .then(|| col.exact.value(i) && !mask[i])
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }

    /// Whether each row holds the rider `name` with an unknown range: on
    /// another coordinate's dimension, with no range and no value identity
    /// (a rider whose labels are all NaN keeps its identity).
    pub fn unknown(&self, name: &str) -> Vec<bool> {
        (0..self.len())
            .map(|i| {
                self.coords_named(name).any(|c| {
                    c.held(i)
                        && c.dims.is_valid(i)
                        && c.dims.value(i) != name
                        && self.defs.get(c.def.value(i)).data_id().is_none()
                        && c.lo.is_blank(i)
                        && c.hi.is_blank(i)
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::Family;

    #[test]
    fn an_unknown_definition_keeps_kind_and_units_alone() {
        let def = Def {
            key: Arc::from("fp:abc"),
            family: Family::Num,
            dtype: Some(Arc::from("float64")),
            len: Some(4),
            units: Some(Arc::from("m")),
            exact: true,
            min: Some(crate::relation::defs::Bound::Num(1.0)),
            max: Some(crate::relation::defs::Bound::Num(4.0)),
            step: Some(crate::relation::defs::Bound::Num(1.0)),
            terms: None,
            float: None,
            run_count: None,
            runs: vec![],
        };
        let out = unknown_def(&def);
        assert!(out.data_id().is_none());
        assert_eq!(
            (out.min, out.max, out.step, out.len),
            (None, None, None, None)
        );
        assert_eq!(out.units.as_deref(), Some("m"));
        assert!(!out.exact);
    }
}
