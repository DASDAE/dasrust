//! With the `readers` feature, read the dascore release the engine is
//! written against from the package's `[project].dependencies`, failing
//! the build on any requirement on dascore but `dascore==<release>`; and
//! set `threaded` where the pool runs on threads: the `parallel` feature
//! on, for a target with threads (not wasm).

#[path = "src/io/pin.rs"]
mod pin;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_READERS").is_some() {
        pin_dascore();
    }
    println!("cargo:rustc-check-cfg=cfg(threaded)");
    let family = std::env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    let wasm = family.split(',').any(|f| f == "wasm");
    if std::env::var_os("CARGO_FEATURE_PARALLEL").is_some() && !wasm {
        println!("cargo:rustc-cfg=threaded");
    }
}

/// The pin, from the repository's pyproject.toml, which only the readers
/// read: a build without them needs no file outside the crate.
fn pin_dascore() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../pyproject.toml");
    println!("cargo:rerun-if-changed={}", path.display());
    let project = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    match pin::dependency_pin(&project) {
        Ok(release) => println!("cargo:rustc-env=DASRUST_DASCORE_PIN={release}"),
        Err(why) => panic!("{}: {why}", path.display()),
    }
}
