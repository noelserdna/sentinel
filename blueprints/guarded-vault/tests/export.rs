//! Files for the Stokenet deployment of GuardedVault: the package code and a
//! publish manifest. Not part of the normal test run:
//!   cargo test --release --test export -- --ignored --nocapture
use scrypto_test::prelude::*;
use std::fs;

const OUT: &str = "target/stokenet";

#[test]
#[ignore]
fn package() {
    fs::create_dir_all(OUT).unwrap();
    let (code, def) = Compile::compile(".", CompileProfile::Standard);
    fs::write(format!("{OUT}/package.wasm"), &code).unwrap();
    // The definition goes inline in the manifest (PUBLISH_PACKAGE takes a value, not a blob); the code as a blob.
    let m = ManifestBuilder::new().publish_package(code.clone(), def).build();
    let text = radix_transactions::manifest::decompile(&m, &NetworkDefinition::stokenet()).unwrap();
    fs::write(format!("{OUT}/publish.rtm"), text).unwrap();
    println!("package {} bytes", code.len());
}

/// Instantiate manifest for Stokenet: GUARD_MODEL (TM01 path), GUARD_THRESHOLD, GUARD_FRAC_LIMIT, GUARD_HOLD (s),
/// OWNER_PK and GUARDIAN_PK (Ed25519 public keys, hex; the rule is a signature by that key). The package address
/// is written as ${PACKAGE} for the deploy script to fill in.
#[test]
#[ignore]
fn instantiate_manifest() {
    let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let model = fs::read(env("GUARD_MODEL")).unwrap();
    let pk = |k: &str| {
        let b: [u8; 32] = hex::decode(env(k)).unwrap().try_into().unwrap();
        rule!(require(NonFungibleGlobalId::from_public_key(Ed25519PublicKey(b))))
    };
    let dummy = PackageAddress::new_or_panic([13u8; 30]);
    let m = ManifestBuilder::new()
        .call_function(dummy, "GuardedVault", "instantiate", manifest_args!(XRD, model.clone(),
            env("GUARD_THRESHOLD").parse::<i32>().unwrap(), env("GUARD_FRAC_LIMIT").parse::<i64>().unwrap(),
            std::env::var("GUARD_DRAIN_LIMIT").ok().and_then(|x| x.parse::<i64>().ok()).unwrap_or(1_000_000),
            env("GUARD_HOLD").parse::<i64>().unwrap(), pk("OWNER_PK"), pk("GUARDIAN_PK")))
        .build();
    let text = radix_transactions::manifest::decompile(&m, &NetworkDefinition::stokenet()).unwrap();
    let dummy_s = AddressBech32Encoder::new(&NetworkDefinition::stokenet()).encode(dummy.as_node_id().as_bytes()).unwrap();
    fs::create_dir_all(OUT).unwrap();
    fs::write(format!("{OUT}/instantiate.rtm"), text.replace(&dummy_s, "${PACKAGE}")).unwrap();
    println!("instantiate.rtm written ({} model bytes)", model.len());
}
