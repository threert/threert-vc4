//! `AOT_APP` is a folder with libapp.a, a script that ThreeRT's console/still/app/library.py compiled: `vc4rt still` runs
//! it. Without one the program has every other command.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(app)");
    println!("cargo::rerun-if-env-changed=AOT_APP");
    let Ok(dir) = std::env::var("AOT_APP") else { return };
    println!("cargo::rerun-if-changed={dir}/libapp.a");
    println!("cargo::rustc-link-search=native={dir}");
    println!("cargo::rustc-link-lib=static=app");
    println!("cargo::rustc-link-lib=m");
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "macos") {
        // The runtime asks whether it is there.
        println!("cargo::rustc-link-arg=-Wl,-U,_tsn2_fnsrc_none");
    }
    println!("cargo::rustc-cfg=app");
}
