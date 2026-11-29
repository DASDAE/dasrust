#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| daso3_fuzz::detect(data, &daso3_core::io::detect::Detector::ALL));
