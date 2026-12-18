#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| dasrust_fuzz::scan(data, &["neubrex_das", "neubrex_rfs"]));
