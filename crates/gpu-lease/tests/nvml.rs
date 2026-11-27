//! Checks against the real NVIDIA driver. Run on a GPU host with
//! `cargo test -- --ignored`.

use std::process::Command;

use serde_json::Value;

#[test]
#[ignore = "needs NVIDIA GPUs"]
fn status_lists_every_gpu_the_driver_reports() {
    let leases = tempfile::TempDir::new().unwrap();
    let smi = Command::new("nvidia-smi").arg("-L").output().unwrap();
    let uuids: Vec<String> = String::from_utf8(smi.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| {
            Some(
                line.split_once("(UUID: ")?
                    .1
                    .trim_end_matches(')')
                    .to_string(),
            )
        })
        .collect();

    let out = Command::new(env!("CARGO_BIN_EXE_gpu-lease"))
        .args(["status", "--json"])
        .env("GPU_LEASE_DIR", leases.path())
        .env_remove("GPU_LEASE_FAKE_GPUS")
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let listed: Vec<&str> = report["gpus"]
        .as_array()
        .unwrap()
        .iter()
        .map(|gpu| gpu["uuid"].as_str().unwrap())
        .collect();
    assert!(!uuids.is_empty());
    assert_eq!(listed, uuids, "the same GPUs, in nvidia-smi's index order");
}
