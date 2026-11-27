//! The GPUs on this machine, as the NVIDIA driver reports them.

use nvml_wrapper::Nvml;
use nvml_wrapper::error::NvmlError;
use serde::{Deserialize, Serialize};

/// `NVML_DEVICE_MIG_ENABLE`, which `nvml-wrapper` does not re-export.
const NVML_DEVICE_MIG_ENABLE: u32 = 1;

/// One GPU and the compute processes running on it.
#[derive(Clone, Debug, Deserialize)]
pub struct Gpu {
    pub index: u32,
    pub uuid: String,
    #[serde(default)]
    pub name: String,
    /// `None` where the driver does not report memory, as on unified-memory
    /// GPUs.
    #[serde(default)]
    pub memory: Option<Memory>,
    /// Percent of the last sample period in which a kernel ran.
    #[serde(default)]
    pub utilization: Option<u32>,
    pub processes: Vec<u32>,
    /// Why this GPU cannot be leased, such as an error from the driver or
    /// MIG being enabled. Such a GPU is never leased.
    #[serde(default)]
    pub problem: Option<String>,
}

/// A GPU's memory, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct Memory {
    pub used: u64,
    pub total: u64,
}

/// Every GPU, in index order.
///
/// A GPU that the driver reports an error for, or that has MIG enabled, comes
/// back with a `problem`, so the other GPUs stay usable. Debug builds read the
/// list from the JSON file that GPU_LEASE_FAKE_GPUS names, so tests can run
/// without GPUs.
///
/// # Errors
///
/// Fails when NVML cannot be loaded or cannot count the GPUs.
pub fn gpus() -> Result<Vec<Gpu>, String> {
    #[cfg(debug_assertions)]
    if let Some(path) = std::env::var_os("GPU_LEASE_FAKE_GPUS") {
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path:?}: {e}"))?;
        return serde_json::from_str(&text).map_err(|e| format!("{path:?}: {e}"));
    }

    let nvml = Nvml::init().map_err(|e| format!("cannot load NVML: {e}"))?;
    let count = nvml.device_count().map_err(|e| format!("NVML: {e}"))?;
    Ok((0..count).map(|index| gpu(&nvml, index)).collect())
}

/// GPU `index` as NVML reports it.
fn gpu(nvml: &Nvml, index: u32) -> Gpu {
    let broken = |uuid: String, problem: String| Gpu {
        index,
        uuid,
        name: String::new(),
        memory: None,
        utilization: None,
        processes: Vec::new(),
        problem: Some(problem),
    };
    let unknown = format!("unknown-{index}");
    let device = match nvml.device_by_index(index) {
        Ok(device) => device,
        Err(e) => return broken(unknown, format!("NVML: {e}")),
    };
    let uuid = device.uuid().unwrap_or(unknown);
    match device.mig_mode() {
        Ok(mode) if mode.current == NVML_DEVICE_MIG_ENABLE => {
            return broken(
                uuid,
                "MIG is enabled, and gpu-lease leases whole GPUs only".into(),
            );
        }
        Ok(_) | Err(NvmlError::NotSupported) => {}
        Err(e) => return broken(uuid, format!("NVML: {e}")),
    }
    match device.running_compute_processes() {
        Ok(processes) => Gpu {
            index,
            name: device.name().unwrap_or_default(),
            memory: device.memory_info().ok().map(|memory| Memory {
                used: memory.used,
                total: memory.total,
            }),
            utilization: device.utilization_rates().ok().map(|rates| rates.gpu),
            processes: processes.into_iter().map(|p| p.pid).collect(),
            problem: None,
            uuid,
        },
        Err(e) => broken(uuid, format!("NVML: {e}")),
    }
}
