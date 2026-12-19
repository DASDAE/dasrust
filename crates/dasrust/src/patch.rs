//! A patch: data, the coordinates labelling it and its attributes, shared
//! and immutable; every change gives a new patch.

use std::sync::Arc;

use dasrust_core::manager::CoordManager;
use dasrust_core::values::CoordDType;
use ndarray::ArrayViewD;

use crate::attrs::Attrs;
use crate::data::{Data, Element};
use crate::error::{Error, Result};
use crate::select::{Indexer, Range, select_indexers};

#[derive(Clone, Debug)]
pub struct Patch(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    coords: CoordManager,
    attrs: Attrs,
    data: Data,
}

impl Patch {
    /// The patch of this data, refused where its shape is not the
    /// coordinates'.
    pub fn new(data: Data, coords: CoordManager, attrs: Attrs) -> Result<Patch> {
        let expected = coords.shape()?;
        if data.shape() != expected {
            let found = data.shape().to_vec();
            return Err(Error::Shape { expected, found });
        }
        Ok(Patch(Arc::new(Inner {
            coords,
            attrs,
            data,
        })))
    }

    /// This patch with other data of its shape.
    pub fn with_data(&self, data: Data) -> Result<Patch> {
        Patch::new(data, self.0.coords.clone(), self.0.attrs.clone())
    }

    pub fn dims(&self) -> &[String] {
        &self.0.coords.dims
    }

    pub fn shape(&self) -> &[usize] {
        self.0.data.shape()
    }

    pub fn dtype(&self) -> &CoordDType {
        self.0.data.dtype()
    }

    pub fn coords(&self) -> &CoordManager {
        &self.0.coords
    }

    pub fn attrs(&self) -> &Attrs {
        &self.0.attrs
    }

    pub fn data(&self) -> &Data {
        &self.0.data
    }

    /// The data as an array of `T`, read first where it is lazy.
    pub fn view<T: Element>(&self) -> Result<ArrayViewD<'_, T>> {
        self.0.data.view()
    }

    /// This patch, its data read into memory.
    pub fn load(&self) -> Result<Patch> {
        self.0.data.load()?;
        Ok(self.clone())
    }

    pub fn is_loaded(&self) -> bool {
        self.0.data.is_loaded()
    }

    /// The patch within these ranges of values (`Patch.select`): the
    /// coordinates selected, and the data sliced, lazily where it is lazy
    /// and viewed again, not copied, where it is in memory.
    pub fn select(&self, queries: &[(&str, Range)]) -> Result<Patch> {
        let (coords, indexers) = select_indexers(&self.0.coords, queries)?;
        let mut spans = Vec::with_capacity(indexers.len());
        for indexer in indexers {
            let Indexer::Span(span) = indexer else {
                let msg = "This selection keeps samples that are not contiguous, which patches do not take yet; select_indexers gives their positions.";
                return Err(Error::Select(msg.into()));
            };
            spans.push((span.start, span.end));
        }
        let data = self.0.data.sliced(&spans);
        let attrs = self.0.attrs.clone();
        Ok(Patch(Arc::new(Inner {
            coords,
            attrs,
            data,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::{exact_time, manager, range};
    use crate::select::End;
    use dasrust_core::lazy::recipe::Recipe;
    use dasrust_core::lazy::source::{Constant, Source};
    use dasrust_core::values::Num;
    use num_rational::Ratio;

    /// Coordinates of 3 channels and 4 samples 1 s apart from the epoch.
    fn coords() -> CoordManager {
        manager(
            &["channel", "time"],
            vec![
                ("channel", None, range(0i64, 1, 3, None).unwrap()),
                (
                    "time",
                    None,
                    exact_time(0, Ratio::from(1_000_000_000), 4).unwrap(),
                ),
            ],
        )
        .unwrap()
    }

    fn seconds(start: i64, stop: i64) -> Range {
        Range::times(start * 1_000_000_000, stop * 1_000_000_000)
    }

    #[test]
    fn a_patch_is_shared_across_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<Patch>();
    }

    #[test]
    fn data_of_another_shape_is_refused() {
        let data = Data::from_vec(vec![0f32; 12], vec![4, 3]).unwrap();
        let out = Patch::new(data, coords(), Attrs::new());
        let Err(Error::Shape { expected, found }) = out else {
            panic!("a shape refused");
        };
        assert_eq!((expected, found), (vec![3, 4], vec![4, 3]));
    }

    #[test]
    fn a_selection_views_the_patchs_memory() {
        let values: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let data = Data::from_vec(values, vec![3, 4]).unwrap();
        let patch = Patch::new(data, coords(), Attrs::new()).unwrap();
        let channel = Range::new(End::Int(1), End::Open);
        let out = patch
            .select(&[("time", seconds(1, 2)), ("channel", channel)])
            .unwrap();
        assert_eq!(out.shape(), [2, 2]);
        let view = out.view::<f32>().unwrap();
        assert_eq!(
            view.iter().copied().collect::<Vec<_>>(),
            [5.0, 6.0, 9.0, 10.0]
        );
        let whole = patch.view::<f32>().unwrap();
        assert_eq!(view.as_ptr(), &whole[[1, 1]] as *const f32);
        assert_eq!(out.coords().shape().unwrap(), [2, 2]);
    }

    #[test]
    fn a_lazy_patch_selects_without_reading() {
        let constant = Source::Constant(Constant {
            value: Num::PyFloat(1.5),
            dtype: CoordDType::native(f64::dtype()),
        });
        let recipe = Recipe::of_source(constant, vec![3, 4], vec![0, 0], vec![3, 4]);
        let patch = Patch::new(Data::lazy(recipe).unwrap(), coords(), Attrs::new()).unwrap();
        let out = patch.select(&[("time", seconds(2, 9))]).unwrap();
        assert!(!out.is_loaded() && !patch.is_loaded());
        let loaded = out.load().unwrap();
        assert!(loaded.is_loaded() && out.is_loaded());
        assert_eq!(out.view::<f64>().unwrap().sum(), 9.0);
    }

    #[test]
    fn new_data_keeps_the_coordinates_and_attrs() {
        let mut attrs = Attrs::new();
        attrs.insert("tag", "a");
        let data = Data::from_vec(vec![0i32; 12], vec![3, 4]).unwrap();
        let patch = Patch::new(data, coords(), attrs).unwrap();
        let other = patch
            .with_data(Data::from_vec(vec![1i32; 12], vec![3, 4]).unwrap())
            .unwrap();
        assert_eq!(other.attrs(), patch.attrs());
        assert_eq!(other.dims(), ["channel", "time"]);
        assert_eq!(other.view::<i32>().unwrap().sum(), 12);
        let wrong = Data::from_vec(vec![1i32; 3], vec![3]).unwrap();
        assert!(patch.with_data(wrong).is_err());
    }
}
