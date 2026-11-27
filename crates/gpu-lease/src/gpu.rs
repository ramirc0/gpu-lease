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
}

/// A GPU's memory, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
pub struct Memory {
    pub used: u64,
    pub total: u64,
}

/// Every GPU, in index order.
///
/// Debug builds read the list from the JSON file that GPU_LEASE_FAKE_GPUS
/// names, so tests can run without GPUs.
///
/// # Errors
///
/// Fails when NVML cannot be loaded or queried, or when a GPU has MIG
/// enabled, since leases cover whole GPUs.
pub fn gpus() -> Result<Vec<Gpu>, String> {
    #[cfg(debug_assertions)]
    if let Some(path) = std::env::var_os("GPU_LEASE_FAKE_GPUS") {
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{path:?}: {e}"))?;
        return serde_json::from_str(&text).map_err(|e| format!("{path:?}: {e}"));
    }

    let nvml = Nvml::init().map_err(|e| format!("cannot load NVML: {e}"))?;
    let count = nvml.device_count().map_err(|e| format!("NVML: {e}"))?;
    (0..count)
        .map(|index| {
            let failed = |e: NvmlError| format!("NVML, GPU {index}: {e}");
            let device = nvml.device_by_index(index).map_err(failed)?;
            match device.mig_mode() {
                Ok(mode) if mode.current == NVML_DEVICE_MIG_ENABLE => {
                    return Err(format!(
                        "MIG is enabled on GPU {index}; gpu-lease leases whole GPUs only"
                    ));
                }
                Ok(_) | Err(NvmlError::NotSupported) => {}
                Err(e) => return Err(failed(e)),
            }
            Ok(Gpu {
                index,
                uuid: device.uuid().map_err(failed)?,
                name: device.name().map_err(failed)?,
                memory: device.memory_info().ok().map(|memory| Memory {
                    used: memory.used,
                    total: memory.total,
                }),
                utilization: device.utilization_rates().ok().map(|rates| rates.gpu),
                processes: device
                    .running_compute_processes()
                    .map_err(failed)?
                    .into_iter()
                    .map(|p| p.pid)
                    .collect(),
            })
        })
        .collect()
}
