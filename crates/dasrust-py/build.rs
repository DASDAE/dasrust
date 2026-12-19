//! Read the dascore release the engine is written against from the
//! package's `[project].dependencies`, failing the build on any requirement
//! on dascore but `dascore==<release>`. The parser is the core's, where its
//! tests run.

#[path = "../dasrust-core/src/io/pin.rs"]
mod pin;

fn main() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../pyproject.toml");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", path.display());
    let project = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    match pin::dependency_pin(&project) {
        Ok(release) => println!("cargo:rustc-env=DASRUST_DASCORE_PIN={release}"),
        Err(why) => panic!("{}: {why}", path.display()),
    }
}
