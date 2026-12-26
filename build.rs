use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cuda_home = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/opt/cuda".to_string());
    let nvcc = {
        let p = PathBuf::from(&cuda_home).join("bin/nvcc");
        if p.exists() { p } else { PathBuf::from("nvcc") }
    };
    println!("cargo:rerun-if-env-changed=MUSE_CUDA_ARCH");
    let arch = std::env::var("MUSE_CUDA_ARCH").unwrap_or_else(|_| "86".to_string()); // 86 = Ampere (RTX A5000)
    let obj = out.join("kernels.o");
    let st = Command::new(&nvcc)
        // emit native SASS only: the driver may refuse to JIT PTX from a newer toolkit
        .args(["-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-gencode"])
        .arg(format!("arch=compute_{arch},code=sm_{arch}"))
        .args(["-c", "cuda/kernels.cu", "-o"])
        .arg(&obj)
        .status()
        .expect("failed to run nvcc");
    assert!(st.success(), "nvcc failed");
    let lib = out.join("libmusek.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar").arg("crs").arg(&lib).arg(&obj).status().expect("failed to run ar");
    assert!(st.success(), "ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}/lib64", cuda_home);
    println!("cargo:rustc-link-lib=static=musek");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}/lib64", cuda_home);
}
