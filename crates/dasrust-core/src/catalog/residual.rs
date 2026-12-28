//! The selections a spool's loads apply to each patch (dascore's
//! residuals), in the order given: what the rules read of each, and each
//! coordinate's value as the caller gave it, which only the bindings read.

use std::collections::HashSet;
use std::sync::Arc;

use crate::catalog::replay::{Sel, Selection};
use crate::relation::Relation;
use crate::values::Erased;

/// One coordinate's value as the caller gave it.
#[derive(Clone)]
pub struct Given {
    /// Whether it is one plain value range: a `(start, stop)` tuple
    /// (`is_range`) whose bounds bear no units.
    pub plain: bool,
    /// Whether by samples or relative it keeps every label: `(0, None)`.
    pub all: bool,
    /// The value itself.
    pub value: Erased,
}

/// A spool's selections: each as the hints read it (sample ranges as
/// positions, any other selector opaque, which coordinates a reader may be
/// told of), and its coordinates' values in the same order.
#[derive(Clone, Default)]
pub struct Residuals {
    log: Arc<Vec<Selection>>,
    given: Arc<Vec<Vec<Given>>>,
}

impl Residuals {
    /// The selections and their values, one `Given` per coordinate.
    pub fn new(items: Vec<(Selection, Vec<Given>)>) -> Residuals {
        let (log, given): (Vec<_>, Vec<_>) = items.into_iter().unzip();
        for (s, g) in log.iter().zip(&given) {
            assert_eq!(s.coords.len(), g.len(), "a value per selected coordinate");
        }
        Residuals {
            log: Arc::new(log),
            given: Arc::new(given),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.log.is_empty()
    }

    pub fn len(&self) -> usize {
        self.log.len()
    }

    /// The selections as the hints read them.
    pub fn log(&self) -> &[Selection] {
        &self.log
    }

    /// Each selection with its coordinates' values.
    pub fn iter(&self) -> impl Iterator<Item = (&Selection, &[Given])> {
        self.log.iter().zip(self.given.iter().map(Vec::as_slice))
    }

    /// The values these selections alone hold: none where the selections
    /// are shared with another holder, and of the rest those no other
    /// selections share. A holder that shows the collector these shows it
    /// each reference once, and never one it does not own.
    pub fn sole_values(&self) -> Vec<&Erased> {
        if Arc::strong_count(&self.given) != 1 {
            return vec![];
        }
        let sole = |v: &&Erased| Arc::strong_count(v) == 1;
        self.given
            .iter()
            .flatten()
            .map(|g| &g.value)
            .filter(sole)
            .collect()
    }

    /// These selections, then `more`'s.
    pub fn then(&self, more: &Residuals) -> Residuals {
        let mut items: Vec<(Selection, Vec<Given>)> = vec![];
        for r in [self, more] {
            items.extend(r.log.iter().cloned().zip(r.given.iter().cloned()));
        }
        Residuals::new(items)
    }

    /// Whether a selection is by label.
    pub fn by_label(&self) -> bool {
        let mut selected = self.log.iter().flat_map(|s| &s.coords);
        selected.any(|(_, sel)| matches!(sel, Sel::Labels))
    }

    /// These selections without those by label.
    pub fn unlabelled(&self) -> Residuals {
        let kept = self.iter().filter_map(|(s, given)| {
            let ranges = |k: &usize| !matches!(s.coords[*k].1, Sel::Labels);
            let at: Vec<usize> = (0..s.coords.len()).filter(ranges).collect();
            let given = at.iter().map(|&k| given[k].clone()).collect();
            (!at.is_empty()).then(|| (s.only(&at), given))
        });
        Residuals::new(kept.collect())
    }

    /// Those of the coordinates `keep` names, taken apart as
    /// `Selection::calls` does by the dimensions each lies `along`.
    pub fn apart(
        &self,
        along: impl Fn(&str) -> HashSet<String>,
        keep: impl Fn(&str) -> bool,
    ) -> Residuals {
        let each = self.iter().flat_map(|(s, given)| {
            let one = |at: Vec<usize>| {
                let given = at.iter().map(|&k| given[k].clone()).collect();
                (s.only(&at), given)
            };
            s.calls(&along).into_iter().map(one).collect::<Vec<_>>()
        });
        Residuals::new(each.filter(|(s, _)| keep(&s.coords[0].0)).collect())
    }

    /// Whether a selection is by samples or relative, which resolves
    /// against each whole patch.
    pub fn local(&self) -> bool {
        self.log.iter().any(|s| s.samples || s.relative)
    }

    /// Each coordinate a selection names, in order, once per selection.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.log
            .iter()
            .flat_map(|s| s.coords.iter().map(|(n, _)| &**n))
    }

    /// Whether the selections name no coordinate but `name`.
    pub fn only_on(&self, name: &str) -> bool {
        self.names().all(|n| n == name)
    }

    /// Whether every selection is one plain value range on `name`, which a
    /// row's trim can stand for (`_value_residuals_on`): no sample or
    /// relative selection, none naming another coordinate, and each a
    /// `(start, stop)` tuple whose bounds bear no units. An empty log
    /// satisfies this.
    pub fn value_ranges_on(&self, name: &str) -> bool {
        self.iter().all(|(s, given)| {
            if s.samples || s.relative || s.coords.iter().any(|(n, _)| &**n != name) {
                return false;
            }
            let at = s.coords.iter().position(|(n, _)| &**n == name);
            at.is_some_and(|k| given[k].plain)
        })
    }

    /// The dimensions these selections trim on the rows: each selected
    /// coordinate's dimensions where a row holds it, else its name.
    pub fn trimmed_by(&self, rel: &Relation) -> HashSet<String> {
        trimmed_by(&self.log, rel)
    }
}

/// The dimensions a log's selections trim on the rows, as
/// `Residuals::trimmed_by` reads them.
pub fn trimmed_by(log: &[Selection], rel: &Relation) -> HashSet<String> {
    let mut out = HashSet::new();
    for name in log.iter().flat_map(|s| s.coords.iter().map(|(n, _)| &**n)) {
        let mut found = false;
        for c in rel.coords_named(name) {
            for d in c.dims.iter().flatten() {
                found = true;
                out.extend(d.split(',').map(String::from));
            }
        }
        if !found {
            out.insert(name.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::replay::hints::hintable;

    /// A selection of `coords`, each `(name, plain, bare)`, no value read.
    fn one(
        coords: &[(&str, bool, bool)],
        samples: bool,
        relative: bool,
    ) -> (Selection, Vec<Given>) {
        let sel = Selection {
            coords: coords
                .iter()
                .map(|&(n, ..)| (Arc::from(n), Sel::Opaque))
                .collect(),
            samples,
            relative,
            bare: coords.iter().map(|&(.., bare)| bare).collect(),
        };
        let given = coords
            .iter()
            .map(|&(_, plain, _)| Given {
                plain,
                all: false,
                value: Arc::new(()),
            })
            .collect();
        (sel, given)
    }

    #[test]
    fn plain_value_ranges_on_one_coordinate() {
        let none = Residuals::default();
        assert!(none.value_ranges_on("time") && none.only_on("time") && !none.local());
        let plain = Residuals::new(vec![one(&[("time", true, true)], false, false)]);
        assert!(plain.value_ranges_on("time"));
        assert!(!plain.value_ranges_on("distance"));
        // not plain, another coordinate, samples
        for (coords, samples) in [
            (vec![("time", false, true)], false),
            (vec![("time", true, true), ("distance", true, true)], false),
            (vec![("time", true, true)], true),
        ] {
            let r = Residuals::new(vec![one(&coords, samples, false)]);
            assert!(!r.value_ranges_on("time"));
        }
        let relative = Residuals::new(vec![one(&[("time", true, true)], false, true)]);
        assert!(!relative.value_ranges_on("time") && relative.local());
    }

    #[test]
    fn selections_by_label_are_told_from_the_rest() {
        let (mut both, given) = one(
            &[("time", true, true), ("station", false, false)],
            false,
            false,
        );
        both.coords[1].1 = Sel::Labels;
        let (mut alone, value) = one(&[("station", false, false)], false, false);
        alone.coords[0].1 = Sel::Labels;
        let every = Residuals::new(vec![(both, given), (alone, value)]);
        assert!(every.by_label() && !every.only_on("time"));
        let rest = every.unlabelled();
        assert!(!rest.by_label() && rest.value_ranges_on("time"));
        assert_eq!(rest.names().collect::<Vec<_>>(), ["time"]);
    }

    #[test]
    fn coordinates_taken_apart_keep_their_values() {
        let both = |samples| one(&[("time", true, true), ("x", false, false)], samples, false);
        let every = Residuals::new(vec![both(false), both(true)]);
        let own = |name: &str| HashSet::from([name.to_string()]);
        assert_eq!(every.apart(own, |_| true).len(), 4);
        let times = every.apart(own, |name| name == "time");
        assert_eq!(times.names().collect::<Vec<_>>(), ["time", "time"]);
        assert!(!times.log()[0].samples && times.log()[1].samples);
        let x = every.apart(own, |name| name == "x");
        assert!(!x.iter().next().unwrap().1[0].plain);
        // samples of one dimension stay in the call that is refused
        let shared = every.apart(|_| own("time"), |_| true);
        let sizes: Vec<usize> = shared.iter().map(|(_, given)| given.len()).collect();
        assert_eq!(sizes, [1, 1, 2]);
    }

    #[test]
    fn joined_in_order() {
        let a = Residuals::new(vec![one(&[("time", true, true)], false, false)]);
        let b = Residuals::new(vec![one(&[("distance", true, true)], true, false)]);
        let both = a.then(&b);
        assert_eq!(both.names().collect::<Vec<_>>(), ["time", "distance"]);
        assert_eq!(both.len(), 2);
        assert!(both.local() && !both.only_on("time") && a.only_on("time"));
    }

    #[test]
    fn sole_values_are_those_held_once() {
        let a = Residuals::new(vec![one(&[("time", true, true)], false, false)]);
        assert_eq!(a.sole_values().len(), 1);
        let shared = a.clone();
        assert!(a.sole_values().is_empty() && shared.sole_values().is_empty());
        drop(shared);
        let b = Residuals::new(vec![one(&[("distance", true, true)], false, false)]);
        let both = a.then(&b);
        // `a`'s and `b`'s values are shared with `both`; it owns none alone
        assert!(both.sole_values().is_empty() && a.sole_values().is_empty());
        drop((a, b));
        assert_eq!(both.sole_values().len(), 2);
    }

    #[test]
    fn trimmed_dimensions_or_names() {
        let rel = crate::relation::codec::tests::sample();
        let r = Residuals::new(vec![one(
            &[("distance", true, true), ("station", true, true)],
            false,
            false,
        )]);
        let expected = HashSet::from(["distance".to_string(), "station".to_string()]);
        assert_eq!(r.trimmed_by(&rel), expected);
    }

    #[test]
    fn hintable_names_bar_unit_bearing_ones() {
        let r = Residuals::new(vec![
            one(
                &[("time", true, true), ("distance", false, false)],
                false,
                false,
            ),
            one(&[("time", true, true)], false, false),
        ]);
        let names: HashSet<&str> = hintable(r.log()).into_iter().collect();
        assert_eq!(names, HashSet::from(["time"]));
    }
}
