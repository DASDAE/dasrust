//! Set `threaded` where the pool runs on threads: the `parallel` feature
//! on, for a target with threads (not wasm).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(threaded)");
    let family = std::env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    let wasm = family.split(',').any(|f| f == "wasm");
    if std::env::var_os("CARGO_FEATURE_PARALLEL").is_some() && !wasm {
        println!("cargo:rustc-cfg=threaded");
    }
}
