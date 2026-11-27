//! Claim GPUs atomically so concurrent jobs do not collide. See `gpu-lease --help`.

mod lease;

use std::collections::HashSet;
use std::fmt::Display;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{self, Command};

use clap::builder::RangedU64ValueParser;
use clap::{Args, Parser, Subcommand};
use nix::unistd::{Uid, User, gethostname};
use nvml_wrapper::Nvml;
use nvml_wrapper::error::NvmlError;

use lease::{ClaimError, GpuState, Gpus, Leases, Outcome, State, Terms, Want, Which, now};

/// `NVML_DEVICE_MIG_ENABLE`, which `nvml-wrapper` does not re-export.
const NVML_DEVICE_MIG_ENABLE: u32 = 1;

/// Claim GPUs atomically so concurrent jobs do not collide.
///
/// Checking `nvidia-smi` and then launching is a race. Two jobs that check
/// within the same few seconds see the same free GPU and both take it. This
/// tool does the check and the claim inside one lock, so only one caller can
/// win a given GPU.
///
/// A GPU is available when it is not reserved (GPU 0 by default, see
/// GPU_LEASE_RESERVED), no live lease holds it, and the NVIDIA driver reports
/// no compute process on it. The last test respects other users who do not
/// run this tool. Free memory is never the test.
///
/// Leases are files under `~/.gpu-leases/HOSTNAME`. GPU_LEASE_DIR overrides
/// the exact directory. A lease is live while its PID is alive and its expiry
/// has not passed. Every command removes dead and expired leases, so a crashed
/// job does not wedge a GPU. Leases written by another host are never reaped
/// or released here. Leases left in the old shared ~/.gpu-leases move into
/// this machine's directory on the first command.
///
/// `run` has two forms, and mixing them double-remaps the devices. With
/// `{gpus}` in the command, it is replaced by the physical indices and
/// CUDA_VISIBLE_DEVICES is left alone. Without it, CUDA_VISIBLE_DEVICES is set
/// to the leased indices, so torch sees them as cuda:0..N-1. GPU_LEASE_IDS
/// carries the physical indices in both forms. Both set
/// CUDA_DEVICE_ORDER=PCI_BUS_ID, so CUDA numbers GPUs as `nvidia-smi` does.
/// GPUs with MIG enabled are refused, since leases cover whole GPUs.
///
/// This coordinates one user's jobs. It is not a scheduler. Nothing stops a
/// job that ignores the tool, and there is no queue. A caller that finds
/// nothing free waits and retries.
#[derive(Parser)]
#[command(name = "gpu-lease", version)]
struct Cli {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Show per-GPU state.
    Status,

    /// Claim GPUs and print their indices on stdout, e.g. `1,2`.
    ///
    /// All or nothing: with -n, either every requested GPU is claimed or none
    /// is and the exit status is 1. The lease is not tied to a process, so it
    /// expires after --hours unless --pid ties it to one.
    Acquire {
        #[command(flatten)]
        count: Count,

        /// Expire the lease after H hours.
        #[arg(long, default_value_t = 12.0, value_name = "H")]
        hours: f64,

        /// Tie the lease to this PID instead of an expiry.
        #[arg(long, value_parser = RangedU64ValueParser::<u32>::new().range(1..))]
        pid: Option<u32>,
    },

    /// Release leases you hold.
    ///
    /// Naming a GPU frees it whatever holds it. --all frees every lease of
    /// yours on this machine, except one tied to a running process outside
    /// the caller's own process tree.
    Release {
        /// Indices, e.g. `1 2` or `1,2`.
        #[arg(value_delimiter = ',', required_unless_present = "all")]
        gpus: Vec<u32>,

        /// Release all of your leases, except those held by another running process.
        #[arg(long, conflicts_with = "gpus")]
        all: bool,
    },

    /// Hold GPUs for the lifetime of a command.
    ///
    /// Claims, then replaces itself with the command, so the lease lives
    /// exactly as long as the job and is released when it dies.
    Run {
        #[command(flatten)]
        count: Count,

        /// The command, after `--`. `{gpus}` is replaced by the indices.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        cmd: Vec<String>,
    },
}

#[derive(Args)]
struct Count {
    /// Claim exactly N GPUs, or fail.
    #[arg(short = 'n', default_value_t = 1, value_name = "N",
        value_parser = RangedU64ValueParser::<usize>::new().range(1..),
        conflicts_with_all = ["up_to", "all"])]
    n: usize,

    /// Claim as many as are free, at most N.
    #[arg(long, value_name = "N",
        value_parser = RangedU64ValueParser::<usize>::new().range(1..),
        conflicts_with = "all")]
    up_to: Option<usize>,

    /// Claim every free GPU.
    #[arg(long)]
    all: bool,

    /// What the GPUs are for. Shown in status.
    #[arg(long)]
    note: Option<String>,

    /// Also lease reserved GPUs. Only with the user's explicit say-so.
    #[arg(long)]
    allow_reserved: bool,
}

impl Count {
    fn want(&self) -> Want {
        match self.up_to {
            _ if self.all => Want::All,
            Some(n) => Want::UpTo(n),
            None => Want::Exactly(self.n),
        }
    }

    fn reserved(&self) -> HashSet<u32> {
        if self.allow_reserved {
            HashSet::new()
        } else {
            reserved()
        }
    }
}

fn fail(msg: impl Display) -> ! {
    eprintln!("gpu-lease: {msg}");
    process::exit(1)
}

/// GPUs that are never leased without --allow-reserved.
fn reserved() -> HashSet<u32> {
    std::env::var("GPU_LEASE_RESERVED")
        .unwrap_or_else(|_| "0".into())
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse()
                .unwrap_or_else(|_| fail(format!("bad GPU_LEASE_RESERVED entry {x:?}")))
        })
        .collect()
}

/// The user name, looked up the way Python's `getpass.getuser` does.
fn user() -> String {
    ["LOGNAME", "USER", "LNAME", "USERNAME"]
        .iter()
        .filter_map(|var| std::env::var(var).ok())
        .find(|name| !name.is_empty())
        .or_else(|| {
            User::from_uid(Uid::current())
                .ok()
                .flatten()
                .map(|u| u.name)
        })
        .unwrap_or_else(|| fail("cannot find user name"))
}

fn leases() -> Leases {
    let host = gethostname()
        .unwrap_or_else(|e| fail(format!("cannot read hostname: {e}")))
        .to_string_lossy()
        .into_owned();
    let home = std::env::home_dir().unwrap_or_else(|| fail("cannot find home directory"));
    let shared = home.join(".gpu-leases");

    let (dir, old_dir) = match std::env::var("GPU_LEASE_DIR") {
        Ok(dir) => match dir.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => {
                (home.join(rest.trim_start_matches('/')), None)
            }
            _ => (PathBuf::from(dir), None),
        },
        Err(_) => (shared.join(&host), Some(shared)),
    };
    Leases {
        dir,
        old_dir,
        host,
        user: user(),
    }
}

/// Ask the NVIDIA driver for every GPU and the compute processes on it.
fn gpus() -> Gpus {
    let nvml = Nvml::init().unwrap_or_else(|e| fail(format!("cannot load NVML: {e}")));
    let count = nvml
        .device_count()
        .unwrap_or_else(|e| fail(format!("NVML: {e}")));
    (0..count)
        .map(|idx| {
            let device = nvml
                .device_by_index(idx)
                .unwrap_or_else(|e| fail(format!("NVML, GPU {idx}: {e}")));
            match device.mig_mode() {
                Ok(mode) if mode.current == NVML_DEVICE_MIG_ENABLE => fail(format!(
                    "MIG is enabled on GPU {idx}; gpu-lease leases whole GPUs only"
                )),
                Ok(_) | Err(NvmlError::NotSupported) => {}
                Err(e) => fail(format!("NVML, GPU {idx}: {e}")),
            }
            let pids = device
                .running_compute_processes()
                .unwrap_or_else(|e| fail(format!("NVML, GPU {idx}: {e}")));
            (idx, pids.into_iter().map(|p| p.pid).collect())
        })
        .collect()
}

fn join_ids(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// One line per GPU.
fn describe(leases: &Leases, state: &State) -> Vec<String> {
    state
        .iter()
        .map(|(idx, gpu)| match gpu {
            GpuState::Leased(lease) => {
                let host = match &lease.host {
                    Some(host) if leases.is_foreign(lease) => format!(" on {host}"),
                    _ => String::new(),
                };
                let purpose = [&lease.note, &lease.cmd]
                    .into_iter()
                    .flatten()
                    .find(|s| !s.is_empty())
                    .map_or("?", String::as_str);
                let minutes = (now() - lease.acquired_at) / 60.0;
                format!(
                    "GPU {idx}: leased by {}{host}, {purpose} ({minutes:.0} min ago)",
                    lease.user
                )
            }
            GpuState::Busy(pids) => {
                let pids: Vec<String> = pids.iter().map(u32::to_string).collect();
                format!("GPU {idx}: in use by another job (PID {})", pids.join(", "))
            }
            GpuState::Reserved => format!("GPU {idx}: reserved, never leased"),
            GpuState::Free => format!("GPU {idx}: free"),
        })
        .collect()
}

fn report(leases: &Leases, gpus: &Gpus, reserved: &HashSet<u32>) {
    let state = leases.state(gpus, reserved).unwrap_or_else(|e| fail(e));
    for line in describe(leases, &state) {
        eprintln!("{line}");
    }
}

/// Claim GPUs, or exit 1 having claimed none.
fn claim(leases: &Leases, gpus: &Gpus, count: &Count, terms: &Terms) -> Vec<u32> {
    let reserved = count.reserved();
    match leases.claim(gpus, &reserved, count.want(), terms) {
        Ok(chosen) => {
            report(leases, gpus, &reserved);
            chosen
        }
        Err(ClaimError::Shortfall { wanted, state }) => {
            for line in describe(leases, &state) {
                eprintln!("{line}");
            }
            let wanted = wanted.map_or("any".to_string(), |n| n.to_string());
            let free = lease::free(&state).len();
            fail(format!(
                "wanted {wanted} GPU(s), {free} free. Nothing claimed; wait and retry."
            ))
        }
        Err(ClaimError::Io(e)) => fail(e),
    }
}

fn status(leases: &Leases) {
    let state = leases
        .state(&gpus(), &reserved())
        .unwrap_or_else(|e| fail(e));
    for line in describe(leases, &state) {
        println!("{line}");
    }
    let free = lease::free(&state);
    let listed = if free.is_empty() {
        "none".to_string()
    } else {
        join_ids(&free)
    };
    println!("\n{} free: {listed}", free.len());
}

fn acquire(leases: &Leases, count: &Count, hours: f64, pid: Option<u32>) {
    let terms = Terms {
        pid,
        expires_at: pid.is_none().then(|| now() + hours * 3600.0),
        note: count.note.clone(),
        cmd: None,
    };
    let chosen = claim(leases, &gpus(), count, &terms);
    println!("{}", join_ids(&chosen));
}

/// This process and its ancestors, so `release --all` from inside a job still
/// frees the lease that `run` or `acquire --pid` tied to that job.
fn lineage() -> HashSet<u32> {
    let mut pids = HashSet::new();
    let mut pid = process::id();
    while pid > 1 && pids.insert(pid) {
        let parent = fs::read_to_string(format!("/proc/{pid}/stat"))
            .ok()
            .and_then(|stat| {
                stat.rsplit_once(')')?
                    .1
                    .split_whitespace()
                    .nth(1)?
                    .parse()
                    .ok()
            });
        match parent {
            Some(parent) => pid = parent,
            None => break,
        }
    }
    pids
}

fn release(leases: &Leases, which: Which) {
    let outcomes = leases
        .release(which, &lineage())
        .unwrap_or_else(|e| fail(e));
    if outcomes.is_empty() {
        eprintln!("gpu-lease: no leases of yours to release.");
    }
    for (idx, outcome) in outcomes {
        match outcome {
            Outcome::Released => eprintln!("GPU {idx}: released"),
            Outcome::NoLease => eprintln!("GPU {idx}: no lease"),
            Outcome::OtherUser(user) => eprintln!("GPU {idx}: held by {user}, not released"),
            Outcome::OtherHost(host) => eprintln!("GPU {idx}: held on {host}, not released"),
            Outcome::RunningJob { pid, note } => eprintln!(
                "GPU {idx}: held by running PID {pid} (`{}`), not released; \
                 release {idx} by index to take it anyway",
                note.unwrap_or_default()
            ),
        }
    }
}

/// The command `run` execs. `{gpus}` in it becomes `ids`; without one, the
/// job sees only the leased GPUs through CUDA_VISIBLE_DEVICES.
fn job(cmd: &[String], ids: &str) -> Command {
    let placeholder = cmd.iter().any(|part| part.contains("{gpus}"));
    let mut parts = cmd.iter().map(|part| part.replace("{gpus}", ids));
    let mut job = Command::new(parts.next().unwrap_or_default());
    job.args(parts)
        .env("GPU_LEASE_IDS", ids)
        .env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    if !placeholder {
        job.env("CUDA_VISIBLE_DEVICES", ids);
    }
    job
}

fn run(leases: &Leases, count: &Count, cmd: &[String]) {
    let joined = cmd.join(" ");
    let note = count
        .note
        .clone()
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| joined.clone());
    let pid = process::id();
    let terms = Terms {
        pid: Some(pid),
        expires_at: None,
        note: Some(note.clone()),
        cmd: Some(joined),
    };
    let chosen = claim(leases, &gpus(), count, &terms);
    let ids = join_ids(&chosen);
    eprintln!("gpu-lease: holding {ids} for `{note}` (PID {pid})");

    let e = job(cmd, &ids).exec();
    leases.remove(&chosen).unwrap_or_else(|e| fail(e));
    fail(format!("cannot run {}: {e}", cmd[0]));
}

fn main() {
    let cli = Cli::parse();
    let leases = leases();
    match cli.action {
        Action::Status => status(&leases),
        Action::Acquire { count, hours, pid } => acquire(&leases, &count, hours, pid),
        Action::Release { all: true, .. } => release(&leases, Which::All),
        Action::Release { gpus, .. } => release(&leases, Which::Gpus(gpus)),
        Action::Run { count, cmd } => run(&leases, &count, &cmd),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Action, clap::Error> {
        Cli::try_parse_from(["gpu-lease"].iter().chain(args)).map(|cli| cli.action)
    }

    fn count_of(args: &[&str]) -> Want {
        match parse(args).unwrap() {
            Action::Acquire { count, .. } | Action::Run { count, .. } => count.want(),
            _ => panic!("no count in {args:?}"),
        }
    }

    #[test]
    fn count_flags_pick_one_mode() {
        assert_eq!(count_of(&["acquire"]), Want::Exactly(1));
        assert_eq!(count_of(&["acquire", "-n", "3"]), Want::Exactly(3));
        assert_eq!(count_of(&["acquire", "--up-to", "4"]), Want::UpTo(4));
        assert_eq!(count_of(&["acquire", "--all"]), Want::All);
    }

    #[test]
    fn count_flags_reject_zero_and_mixing() {
        for args in [
            &["acquire", "-n", "0"][..],
            &["acquire", "--up-to", "0"],
            &["acquire", "-n", "1", "--up-to", "2"],
            &["acquire", "--up-to", "2", "--all"],
            &["acquire", "-n", "2", "--all"],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
    }

    #[test]
    fn run_takes_the_command_with_or_without_dashes() {
        let Action::Run { cmd, count } =
            parse(&["run", "-n", "2", "--", "python3", "-u", "x.py"]).unwrap()
        else {
            panic!()
        };
        assert_eq!(cmd, ["python3", "-u", "x.py"]);
        assert_eq!(count.want(), Want::Exactly(2));

        let Action::Run { cmd, count } = parse(&["run", "python3", "-n", "5"]).unwrap() else {
            panic!()
        };
        assert_eq!(cmd, ["python3", "-n", "5"]);
        assert_eq!(count.want(), Want::Exactly(1));

        assert!(parse(&["run", "-n", "1"]).is_err());
    }

    #[test]
    fn release_takes_indices_or_all() {
        let Action::Release { gpus, all } = parse(&["release", "1,2", "4"]).unwrap() else {
            panic!()
        };
        assert_eq!((gpus, all), (vec![1, 2, 4], false));
        assert!(parse(&["release"]).is_err());
        assert!(parse(&["release", "x"]).is_err());
        assert!(parse(&["release", "1", "--all"]).is_err());
        assert!(parse(&["release", "--all"]).is_ok());
    }

    fn env_of(job: &Command, key: &str) -> Option<String> {
        job.get_envs()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| v.map(|v| v.to_string_lossy().into_owned()))
    }

    #[test]
    fn job_without_placeholder_sees_only_its_gpus() {
        let job = job(&["python3".into(), "train.py".into()], "2,3");
        assert_eq!(job.get_program(), "python3");
        assert_eq!(job.get_args().collect::<Vec<_>>(), ["train.py"]);
        assert_eq!(env_of(&job, "CUDA_VISIBLE_DEVICES").as_deref(), Some("2,3"));
        assert_eq!(
            env_of(&job, "CUDA_DEVICE_ORDER").as_deref(),
            Some("PCI_BUS_ID")
        );
        assert_eq!(env_of(&job, "GPU_LEASE_IDS").as_deref(), Some("2,3"));
    }

    #[test]
    fn job_with_placeholder_gets_physical_indices() {
        let job = job(&["launch".into(), "--gpus={gpus}".into()], "2,3");
        assert_eq!(job.get_args().collect::<Vec<_>>(), ["--gpus=2,3"]);
        assert_eq!(env_of(&job, "CUDA_VISIBLE_DEVICES"), None);
        assert_eq!(
            env_of(&job, "CUDA_DEVICE_ORDER").as_deref(),
            Some("PCI_BUS_ID")
        );
        assert_eq!(env_of(&job, "GPU_LEASE_IDS").as_deref(), Some("2,3"));
    }

    #[test]
    fn lineage_holds_this_process_and_its_parent() {
        let pids = lineage();
        assert!(pids.contains(&process::id()));
        assert!(pids.contains(&std::os::unix::process::parent_id()));
    }
}
