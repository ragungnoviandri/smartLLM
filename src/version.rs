/// Semantic version from `Cargo.toml` (e.g. `0.1.0`).
pub const PKG_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Monotonic build number from `BUILD_NUMBER` (incremented via `scripts/build.ps1`).
pub const BUILD_NUMBER: &str = env!("SMARTLLM_BUILD_NUMBER");

/// Human-readable full version string (e.g. `v0.1.0 (build 1)`).
pub const FULL_VERSION: &str = env!("SMARTLLM_FULL_VERSION");
