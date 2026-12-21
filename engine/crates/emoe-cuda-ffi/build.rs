use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=EMOE_CUDA_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let use_cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let use_ref = env::var_os("CARGO_FEATURE_CUDA_REF").is_some();

    if !use_cuda && !use_ref {
        return;
    }

    let build_dir = env::var("EMOE_CUDA_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
            manifest.join("../../cuda/build")
        });

    if !build_dir.exists() {
        panic!(
            "EMOE_CUDA_BUILD_DIR ({}) does not exist; build engine/cuda first",
            build_dir.display()
        );
    }

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    if use_cuda {
        for candidate in [
            env::var("CUDA_PATH").ok().map(|p| format!("{p}/lib64")),
            env::var("CUDA_HOME").ok().map(|p| format!("{p}/lib64")),
            Some("/opt/cuda/lib64".to_string()),
            Some("/usr/local/cuda/lib64".to_string()),
        ]
        .into_iter()
        .flatten()
        {
            if PathBuf::from(&candidate).exists() {
                println!("cargo:rustc-link-search=native={candidate}");
                break;
            }
        }
        println!("cargo:rustc-link-lib=static=emoe_cuda");
        println!("cargo:rustc-link-lib=cudart");
        println!("cargo:rustc-link-lib=stdc++");
    } else if use_ref {
        println!("cargo:rustc-link-lib=static=emoe_cuda_cpu_ref");
    }
}
