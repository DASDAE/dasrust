#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| dasrust_fuzz::detect(data, dasrust_fuzz::BYTE_DETECTORS));
