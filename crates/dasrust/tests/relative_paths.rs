//! A file read by a relative path loads after the working directory
//! changes. A test binary of its own, as it changes the process's.
#![cfg(feature = "readers")]

use std::path::Path;

#[test]
fn a_relative_path_loads_from_where_it_was_read() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data");
    std::env::set_current_dir(&data).unwrap();
    let read = dasrust::read("mseed_small.mseed").unwrap();
    let scanned = dasrust::scan("mseed_small.mseed").unwrap();
    std::env::set_current_dir(env!("CARGO_MANIFEST_DIR")).unwrap();
    assert!(!Path::new("mseed_small.mseed").exists());
    for (read, scanned) in read.iter().zip(&scanned) {
        let loaded = scanned.data().view::<i32>().unwrap();
        assert_eq!(read.data().view::<i32>().unwrap(), loaded);
    }
}
