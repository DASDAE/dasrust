#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| dasrust_fuzz::scan(
    data,
    &["febus", "febus_bsl_h5", "febus_mtx_h5", "febus_t1"]
));
