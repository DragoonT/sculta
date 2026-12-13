fn main() {
    println!("cargo:rustc-check-cfg=cfg(fastlibjpeg)");
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "jpeg")]
    build_jpeg();
}

#[cfg(feature = "jpeg")]
fn build_jpeg() {
    use std::env;
    let os = env::var("CARGO_CFG_TARGET_OS").expect("Cargo target OS");
    let arch = env::var("CARGO_CFG_TARGET_ARCH").expect("Cargo target architecture");
    if !matches!(os.as_str(), "macos" | "linux") || !matches!(arch.as_str(), "aarch64" | "x86_64") {
        println!("cargo:warning=fastlibjpeg unavailable for {arch}-{os}, building PNG only");
        return;
    }
    println!("cargo:rerun-if-changed=vendor/fastlibjpeg");
    println!("cargo:rerun-if-changed=src/render/jpeg.c");
    let mut build = cc::Build::new();
    build.include("vendor/fastlibjpeg/include").opt_level(3).std("c11").flag("-pthread");
    if arch == "aarch64" {
        build.file("vendor/fastlibjpeg/src/fjpeg_neon.c")
            .file("vendor/fastlibjpeg/src/fjpeg_huff_arm64.S");
    } else {
        // Keep ISA-specific flags off the scalar code and runtime CPU detection.
        for (name, flags) in [
            ("avx2", &["-mavx2"][..]),
            ("avx512", &["-mavx512f", "-mavx512bw", "-mavx512vl"][..]),
        ] {
            let objects = build.clone()
                .file(format!("vendor/fastlibjpeg/src/fjpeg_{name}.c"))
                .flags(flags)
                .flags(["-mbmi", "-mbmi2", "-mmovbe", "-mfma"])
                .compile_intermediates();
            build.objects(objects);
        }
        build.file("vendor/fastlibjpeg/src/fjpeg_huff_x64.S");
    }
    build.file("vendor/fastlibjpeg/src/fjpeg_core.c")
        .file("vendor/fastlibjpeg/src/fjpeg_huff.c")
        .file("src/render/jpeg.c")
        .compile("sculta_jpeg");
    println!("cargo:rustc-cfg=fastlibjpeg");
}
