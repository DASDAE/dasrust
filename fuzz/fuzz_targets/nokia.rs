#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| daso3_fuzz::scan(data, &["nokia_h5"]));
