//! What `status` shows.

use std::path::Path;

use serde_json::{Value, json};

use crate::Caller;
use crate::gpu::Gpu;
use crate::lease::{self, GpuState, State};
use crate::process;

/// The word for what a GPU is doing.
pub fn name(state: &GpuState) -> &'static str {
    match state {
        GpuState::Leased(_) => "leased",
        GpuState::Reserved => "reserved",
        GpuState::Busy(_) => "busy",
        GpuState::Free => "free",
    }
}

/// Every GPU, its lease and the processes on it, for scripts.
pub fn json(caller: &Caller, dir: &Path, gpus: &[Gpu], state: &State) -> Value {
    let gpus: Vec<Value> = gpus
        .iter()
        .map(|gpu| {
            let doing = &state[&gpu.index];
            let lease = match doing {
                GpuState::Leased(lease) => json!(lease),
                _ => Value::Null,
            };
            let processes: Vec<Value> = gpu
                .processes
                .iter()
                .map(|&pid| {
                    json!({"pid": pid, "user": process::owner(pid),
                        "command": process::command(pid)})
                })
                .collect();
            json!({
                "index": gpu.index,
                "uuid": gpu.uuid,
                "name": gpu.name,
                "memory": gpu.memory,
                "utilization": gpu.utilization,
                "state": name(doing),
                "lease": lease,
                "processes": processes,
            })
        })
        .collect();
    json!({
        "host": caller.host,
        "user": caller.user,
        "dir": dir.display().to_string(),
        "gpus": gpus,
        "free": lease::free(state),
    })
}
