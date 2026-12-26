//! What dascore warns of is not kept where no one takes it.

use dasrust::{Attrs, Data, MAX_INDEX_RUNS, Patch, Samples, manager, range};
use dasrust_core::error::take_warnings;

#[test]
fn warnings_no_one_takes_are_not_kept() {
    // positions that leave more gaps than labels are held with
    let n = 3 * (MAX_INDEX_RUNS + 1);
    let coord = range(0, 1, n, None).unwrap();
    let coords = manager(&["channel"], vec![("channel", None, coord)]).unwrap();
    let data = Data::from_vec(vec![0f64; n], vec![n]).unwrap();
    let patch = Patch::new(data, coords, Attrs::new()).unwrap();
    let kept: Vec<i64> = (0..n as i64).filter(|k| k % 3 != 2).collect();
    let patch = patch
        .iselect(&[("channel", Samples::Positions(kept))])
        .unwrap();
    assert_eq!(patch.shape(), [2 * (MAX_INDEX_RUNS + 1)]);
    assert!(take_warnings().is_empty());
}
