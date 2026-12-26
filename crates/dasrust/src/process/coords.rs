//! A patch's coordinates added, replaced and dropped
//! (`Patch.update_coords`).

use std::sync::Arc;

use dasrust_core::coords::Coord;
use dasrust_core::error::Kind;
use dasrust_core::manager::build::{Form, Input};
use dasrust_core::manager::reshape::nested;
use dasrust_core::manager::update::{Update, update};
use dasrust_core::values::text::py_repr;

use super::call::{Arg, Call};
use super::dims::Dims;
use super::{recorded, refused};
use crate::coords::{MAX_INDEX_RUNS, undimensioned};
use crate::error::Result;
use crate::patch::Patch;

/// What `Patch::update_coords` makes of a coordinate.
#[derive(Clone, Debug)]
pub enum CoordChange {
    /// The labels of the dimension of its name.
    Own(Coord),
    /// Labels along these dimensions, one for each axis of them.
    Along(Dims, Coord),
    /// Labels of the patch as a whole, along no dimension.
    Whole(Coord),
    Drop,
}

impl CoordChange {
    /// Labels along one dimension, or several.
    ///
    /// ```
    /// use dasrust::{CoordChange, labels};
    ///
    /// let station = CoordChange::along("channel", labels(&["ABC", "DEF"])?);
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn along(dims: impl Into<Dims>, coord: Coord) -> CoordChange {
        CoordChange::Along(dims.into(), coord)
    }

    /// As a Python caller spells it, for a patch of dimensions `held`.
    fn spelled(&self, held: &[String]) -> Result<Arg> {
        Ok(match self {
            CoordChange::Own(coord) => Arg::of_coord(coord)?,
            CoordChange::Along(Dims::All, coord) => {
                let every = Dims::Each(held.to_vec());
                Arg::Tuple(vec![every.arg(), Arg::of_coord(coord)?])
            }
            CoordChange::Along(dims, coord) => Arg::Tuple(vec![dims.arg(), Arg::of_coord(coord)?]),
            CoordChange::Whole(coord) => Arg::Tuple(vec![Arg::Null, Arg::of_coord(coord)?]),
            CoordChange::Drop => Arg::Null,
        })
    }
}

impl Patch {
    /// This patch with each of these coordinates added, or in place of the
    /// one of its name, or dropped (`Patch.update_coords`); the data are
    /// untouched, lazy where they are lazy. A dimension's new labels are as
    /// many as its samples. Its cell edges follow labels that only moved and
    /// are dropped with others. A name given twice is its last change, and
    /// one to drop that the patch does not hold is ignored, as in dascore.
    ///
    /// A dimension's `{dim}_min`, `{dim}_max` and `{dim}_step`, with which
    /// dascore moves its labels, are refused: give the labels themselves.
    ///
    /// ```
    /// use dasrust::{Attrs, CoordChange, Data, Patch, labels, manager, range};
    ///
    /// let coords = manager(&["channel"], vec![("channel", None, range(0, 1, 2, None)?)])?;
    /// let data = Data::from_vec::<f64>(vec![1.0, 2.0], vec![2])?;
    /// let patch = Patch::new(data, coords, Attrs::new())?;
    /// let named = patch.update_coords(&[
    ///     ("station", CoordChange::along("channel", labels(&["ABC", "DEF"])?)),
    ///     ("network", CoordChange::Whole(labels(&["XX"])?)),
    /// ])?;
    /// assert_eq!(named.coordinate("station")?.dims(), ["channel"]);
    /// let fewer = named.update_coords(&[("network", CoordChange::Drop)])?;
    /// assert!(fewer.coordinate("network").is_err());
    /// # Ok::<(), dasrust::Error>(())
    /// ```
    pub fn update_coords(&self, changes: &[(&str, CoordChange)]) -> Result<Patch> {
        let mut last: Vec<(&str, &CoordChange)> = vec![];
        for (name, change) in changes {
            match last.iter_mut().find(|(held, _)| held == name) {
                Some(held) => held.1 = change,
                None => last.push((name, change)),
            }
        }
        let mut call = Call::new("update_coords", "1.0");
        let mut asked = Update::default();
        for (name, change) in last {
            if self.moves_limit(name) {
                let message = format!(
                    "update_coords does not take {}: give the labels of the dimension \
                     themselves.",
                    py_repr(name)
                );
                return Err(refused(Kind::Parameter, message));
            }
            call = call.given(name, change.spelled(self.dims())?);
            match change {
                CoordChange::Own(_) if !self.dims().iter().any(|dim| dim == name) => {
                    return Err(undimensioned(name));
                }
                CoordChange::Own(coord) => asked.adds.push(Input {
                    name: name.into(),
                    form: Form::Simple,
                    coord: Some(coord.clone()),
                }),
                CoordChange::Along(dims, coord) => {
                    let dims = dims.names(self.dims());
                    asked.adds.push(nested(name, dims, coord.clone()));
                }
                CoordChange::Whole(coord) => asked.adds.push(nested(name, vec![], coord.clone())),
                CoordChange::Drop => asked.drops.push(name.into()),
            }
        }
        let held = Arc::new(self.coords().clone());
        let coords = Arc::unwrap_or_clone(update(&held, asked, MAX_INDEX_RUNS)?);
        coords.holds(self.shape())?;
        Ok(self.made(coords, recorded(self.attrs(), &call), self.data().clone()))
    }

    /// Whether a name is a limit of one of the dimensions.
    fn moves_limit(&self, name: &str) -> bool {
        name.rsplit_once('_').is_some_and(|(dim, limit)| {
            ["min", "max", "step"].contains(&limit) && self.dims().iter().any(|held| held == dim)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attrs, Data, labels, manager, range};

    fn patch() -> Patch {
        let coords = vec![("time", None, range(0.0, 1.0, 3, None).unwrap())];
        let coords = manager(&["time"], coords).unwrap();
        let data = Data::from_vec::<f64>(vec![1.0, 2.0, 3.0], vec![3]).unwrap();
        Patch::new(data, coords, Attrs::new()).unwrap()
    }

    #[test]
    fn limits_of_a_dimension_are_refused_by_name() {
        for name in ["time_min", "time_max", "time_step"] {
            for change in [CoordChange::Drop, CoordChange::Own(labels(&["a"]).unwrap())] {
                let said = patch()
                    .update_coords(&[(name, change)])
                    .unwrap_err()
                    .to_string();
                assert!(said.contains(name), "{said}");
            }
        }
        // of no dimension, a name like any other
        let phase = CoordChange::Whole(labels(&["a"]).unwrap());
        let out = patch().update_coords(&[("phase_min", phase)]).unwrap();
        assert!(out.coordinate("phase_min").is_ok());
    }

    #[test]
    fn labels_of_no_dimension_say_along_which_they_lie() {
        let codes = || labels(&["a", "b", "c"]).unwrap();
        let said = "Coord: station is no dimension, so say along which one its labels lie.";
        let change = CoordChange::Own(codes());
        let refused = patch().update_coords(&[("station", change)]).unwrap_err();
        assert_eq!(refused.to_string(), said);
        let refused = manager(&["time"], vec![("station", None, codes())]).unwrap_err();
        assert_eq!(refused.to_string(), said);
    }

    #[test]
    fn the_last_change_of_a_name_counts() {
        let code = |text| CoordChange::Whole(labels(&[text]).unwrap());
        let out = patch().update_coords(&[("code", CoordChange::Drop), ("code", code("a"))]);
        assert!(out.unwrap().coordinate("code").is_ok());
        let out = patch().update_coords(&[("code", code("a")), ("code", CoordChange::Drop)]);
        assert!(out.unwrap().coordinate("code").is_err());
    }
}
