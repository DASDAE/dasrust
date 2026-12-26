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
        direction: None,
        runs: vec![],
    }
}

impl Relation {
    /// State the coordinate of a column with no range or step on these
    /// rows, as they hold none of its labels.
    pub fn blank(&mut self, column: usize, rows: &[usize]) {
        let mask = self.mask(rows);
        let col = &mut self.coords[column];
        col.lo = col.lo.nulled(&mask);
        col.hi = col.hi.nulled(&mask);
        col.step = col.step.nulled(&mask);
    }

    /// State the coordinate of a column unknown on these rows, which hold
    /// it: with no range, step or identity.
    pub fn forget(&mut self, column: usize, rows: &[usize]) {
        if rows.is_empty() {
            return;
        }
        self.blank(column, rows);
        let (n, mask) = (self.len(), self.mask(rows));
        let defs = Arc::make_mut(&mut self.defs);
        let col = &mut self.coords[column];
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
        self.unspace(column, rows);
    }

    /// State the coordinate of a column with no step or grid on these rows,
    /// which say no more than between which ends its labels lie.
    pub fn unspace(&mut self, column: usize, rows: &[usize]) {
        let (n, mask) = (self.len(), self.mask(rows));
        let col = &mut self.coords[column];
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

    fn mask(&self, rows: &[usize]) -> Vec<bool> {
        let mut mask = vec![false; self.len()];
        for &i in rows {
            mask[i] = true;
        }
        mask
    }

    /// Whether each row holds the rider `name` with an unknown range: on
    /// another coordinate's dimension, with no range and no value identity
    /// (a rider whose labels are all NaN keeps its identity).
    pub fn unknown(&self, name: &str) -> Vec<bool> {
        (0..self.len()).map(|i| self.unknown_at(name, i)).collect()
    }

    /// Whether row `i` does.
    pub fn unknown_at(&self, name: &str, i: usize) -> bool {
        self.coords_named(name).any(|c| {
            c.held(i)
                && c.dims.is_valid(i)
                && c.dims.value(i) != name
                && self.defs.get(c.def.value(i)).data_id().is_none()
                && c.lo.is_blank(i)
                && c.hi.is_blank(i)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::{CoordCol, Defs, Family};

    #[test]
    fn a_rider_of_no_range_and_no_identity_is_unknown() {
        use crate::relation::codec::tests::numeric;
        let x: &[crate::relation::codec::tests::Held<'_>] = &[];
        let mut rel = numeric(&[(1, 0, x), (2, 0, x), (3, 0, x), (4, 0, x)]);
        let mut defs = Defs::default();
        let mut def = |key: &str, stated: bool| {
            defs.code(Def {
                key: Arc::from(key),
                family: Family::Num,
                dtype: None,
                len: Some(2),
                units: None,
                exact: false,
                min: stated.then_some(crate::relation::defs::Bound::Num(1.0)),
                max: stated.then_some(crate::relation::defs::Bound::Num(2.0)),
                step: None,
                terms: None,
                float: None,
                run_count: None,
                direction: None,
                runs: vec![],
            })
        };
        // unknown; stated; of value identity; on its own dimension
        let codes = vec![
            Some(def("sum:a", false)),
            Some(def("sum:b", true)),
            Some(def("fp:c", false)),
            Some(def("sum:d", false)),
        ];
        let dims = ["time", "time", "time", "label"]
            .map(|d| Some(Arc::from(d)))
            .to_vec();
        let col = CoordCol::of_defs(
            Arc::from("label"),
            Family::Num,
            codes,
            dims,
            vec![None; 4],
            &defs,
        );
        rel.coords.push(col);
        rel.defs = Arc::new(defs);
        assert_eq!(rel.unknown("label"), [true, false, false, false]);
        assert_eq!(rel.unknown("other"), [false; 4]);
    }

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
            direction: None,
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
