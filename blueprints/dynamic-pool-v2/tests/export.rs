//! Files for the Stokenet deployment of DynamicPoolV2: the package and its publish
//! manifest. The registry and the test token of the v1 deployment are reused. Not part of the normal test run:
//!   cargo test --release --test export -- --ignored --nocapture
use scrypto_test::prelude::*;
use std::fs;

const OUT: &str = "target/stokenet";

fn publish(dir: &str, name: &str) {
    let (code, def) = Compile::compile(dir, CompileProfile::Standard);
    fs::write(format!("{OUT}/{name}.wasm"), &code).unwrap();
    let m = ManifestBuilder::new().publish_package(code.clone(), def).build();
    let text = radix_transactions::manifest::decompile(&m, &NetworkDefinition::stokenet()).unwrap();
    fs::write(format!("{OUT}/{name}_publish.rtm"), text).unwrap();
    println!("{name}: {} bytes", code.len());
}

#[test]
#[ignore]
fn package() {
    fs::create_dir_all(OUT).unwrap();
    publish(".", "pool_v2");
}
