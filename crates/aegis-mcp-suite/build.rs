#![forbid(unsafe_code)]

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    // Both `triad_core_rs` and `darksnail_tracker_rs` export the identical C-ABI helper
    // `compute_spatial_mad_floor_256_c`. Permit merging identical C-ABI symbols at link time.
    if target_os == "windows" && target_env == "msvc" {
        println!("cargo:rustc-link-arg=/FORCE:MULTIPLE");
    } else if target_os == "macos" || target_os == "ios" {
        println!("cargo:rustc-link-arg=-Wl,-multiply_defined,suppress");
    } else {
        println!("cargo:rustc-link-arg=-Wl,--allow-multiple-definition");
    }
}
