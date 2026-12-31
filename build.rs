use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(target_os = "macos")]
    {
        // ONNX Runtime's CoreML EP uses Objective-C `@available(...)` checks which reference
        // `___isPlatformVersionAtLeast` from Apple's clang_rt runtime archive.
        if let Ok(output) = Command::new("clang").arg("--print-resource-dir").output()
            && output.status.success()
        {
            let resource_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let rt_lib = PathBuf::from(resource_dir).join("lib/darwin/libclang_rt.osx.a");
            if rt_lib.exists() {
                println!("cargo:rustc-link-arg={}", rt_lib.display());
            }
        }
        // CoreML EP also links Accelerate / CoreGraphics / Metal / Foundation.
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Metal");
    }
}
