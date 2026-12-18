#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| dasrust_fuzz::scan(
    data,
    &["silixa_h5", "silixa_carina", "silixa_idas2"]
));
