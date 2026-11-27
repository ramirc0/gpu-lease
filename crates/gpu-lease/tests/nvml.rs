//! Checks against the real NVIDIA driver. Run on a GPU host with
//! `cargo test -- --ignored`.

use std::process::Command;

#[test]
#[ignore = "needs NVIDIA GPUs"]
fn status_lists_every_gpu_the_driver_reports() {
    let leases = tempfile::TempDir::new().unwrap();
    let smi = Command::new("nvidia-smi").arg("-L").output().unwrap();
    let gpus = String::from_utf8(smi.stdout)
        .unwrap()
        .lines()
        .filter(|l| l.starts_with("GPU "))
        .count();

    let out = Command::new(env!("CARGO_BIN_EXE_gpu-lease"))
        .arg("status")
        .env("GPU_LEASE_DIR", leases.path())
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        text.lines().filter(|l| l.starts_with("GPU ")).count(),
        gpus,
        "{text}"
    );
    assert!(gpus > 0);
}
