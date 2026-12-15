use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=BUILD_NUMBER");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=cuda/include/cuda_bridge.h");
    println!("cargo:rerun-if-changed=cuda/kernels/dma_transfer.cu");
    println!("cargo:rerun-if-changed=cuda/kernels/gemm_quant.cu");

    let build_num = fs::read_to_string(Path::new("BUILD_NUMBER"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(1);

    let pkg_version = env!("CARGO_PKG_VERSION");
    let full_version = format!("v{pkg_version} (build {build_num})");

    println!("cargo:rustc-env=SMARTLLM_BUILD_NUMBER={build_num}");
    println!("cargo:rustc-env=SMARTLLM_FULL_VERSION={full_version}");

    let cuda_enabled = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let cpu_mock_enabled = env::var_os("CARGO_FEATURE_CPU_MOCK").is_some();

    if cuda_enabled && !cpu_mock_enabled {
        compile_cuda_bridge();
    }
}

fn detect_cuda_path() -> PathBuf {
    if let Ok(p) = env::var("CUDA_PATH") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return pb;
        }
    }
    if cfg!(target_os = "windows") {
        let root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = fs::read_dir(root) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.join("bin/nvcc.exe").is_file())
                .collect();
            versions.sort();
            if let Some(latest) = versions.pop() {
                return latest;
            }
        }
    }
    PathBuf::from("/usr/local/cuda")
}

fn compile_cuda_bridge() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let cuda_path = detect_cuda_path();

    let nvcc = if cfg!(target_os = "windows") {
        let cand = cuda_path.join("bin/nvcc.exe");
        if cand.is_file() {
            cand
        } else {
            PathBuf::from("nvcc.exe")
        }
    } else {
        let cand = cuda_path.join("bin/nvcc");
        if cand.is_file() {
            cand
        } else {
            PathBuf::from("nvcc")
        }
    };

    let kernels = ["cuda/kernels/dma_transfer.cu", "cuda/kernels/gemm_quant.cu"];
    let mut objs = Vec::new();
    for src in &kernels {
        let stem = Path::new(src).file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(if cfg!(target_os = "windows") {
            format!("{stem}.obj")
        } else {
            format!("{stem}.o")
        });
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-c", "-O3", "-Icuda/include"]);
        if cfg!(target_os = "windows") {
            cmd.args(["-allow-unsupported-compiler", "-Xcompiler", "/MD"]);
        }
        let status = cmd
            .arg(src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to invoke nvcc — ensure NVIDIA CUDA Toolkit is installed");
        assert!(status.success(), "nvcc failed compiling {src}");
        objs.push(obj);
    }

    if cfg!(target_os = "windows") {
        let lib_path = out_dir.join("cuda_bridge.lib");
        let status = Command::new("lib.exe")
            .arg(format!("/OUT:{}", lib_path.display()))
            .args(&objs)
            .status()
            .expect("failed to invoke MSVC lib.exe");
        assert!(status.success(), "lib.exe failed creating cuda_bridge.lib");
        println!(
            "cargo:rustc-link-search=native={}",
            cuda_path.join("lib/x64").display()
        );
    } else {
        let lib_path = out_dir.join("libcuda_bridge.a");
        let status = Command::new("ar")
            .arg("rcs")
            .arg(&lib_path)
            .args(&objs)
            .status()
            .expect("failed to invoke ar");
        assert!(status.success(), "ar failed creating libcuda_bridge.a");
        println!(
            "cargo:rustc-link-search=native={}",
            cuda_path.join("lib64").display()
        );
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cuda_bridge");
    println!("cargo:rustc-link-lib=cudart");
}
