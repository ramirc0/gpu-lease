//! Claim GPUs atomically so concurrent jobs do not collide. See `gpu-lease --help`.

mod gpu;
mod holder;
mod lease;
mod process;
mod status;

use std::collections::HashSet;
use std::fmt::Display;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};
use std::time::Duration;

use clap::builder::RangedU64ValueParser;
use clap::{Args, Parser, Subcommand};
use nix::unistd::{Uid, User, gethostname};

use gpu::Gpu;
use holder::HoldArgs;
use lease::{DirLock, GpuState, Lease, LeaseDir, Locked, State, Want, now};
use process::{Process, lineage};

/// Claim GPUs atomically so concurrent jobs do not collide.
///
/// Checking `nvidia-smi` and then launching is a race. Two jobs that check
/// within the same few seconds see the same free GPU and both take it. This
/// tool does the check and the claim inside one lock, so only one caller can
/// win a given GPU.
///
/// A GPU is available when it is not reserved (GPU 0 by default, see
/// GPU_LEASE_RESERVED), no lease holds it, and the NVIDIA driver reports no
/// compute process on it. The last test catches jobs started without this
/// tool. Free memory is never the test.
///
/// Every user on a machine shares one lease directory: GPU_LEASE_DIR if set,
/// else /var/lib/gpu-lease if it exists, else /scratch/gpu-lease, created on
/// first use. An admin sets up the canonical one with `install -d -m 1777
/// /var/lib/gpu-lease`, or with `-m 3770 -g GROUP` to admit one group.
///
/// A lease is an flock on the GPU's lock file in that directory. A small
/// background process holds it until the job exits, the lease expires, or
/// `release` stops it. The kernel drops the lock when that process exits, so
/// a crash never wedges a GPU. Only the lease's owner, or root, can release
/// it.
///
/// `run` has two forms, and mixing them double-remaps the devices. With
/// `{gpus}` in the command, it is replaced by the physical indices and
/// CUDA_VISIBLE_DEVICES is left alone. Without it, CUDA_VISIBLE_DEVICES is set
/// to the leased indices, so torch sees them as cuda:0..N-1. GPU_LEASE_IDS
/// carries the physical indices in both forms. Both set
/// CUDA_DEVICE_ORDER=PCI_BUS_ID, so CUDA numbers GPUs as `nvidia-smi` does.
/// GPUs with MIG enabled are refused, since leases cover whole GPUs.
///
/// This is not a scheduler. Nothing stops a job that ignores the tool, and
/// there is no queue. A caller that finds nothing free waits and retries.
#[derive(Parser)]
#[command(name = "gpu-lease", version)]
struct Cli {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Show per-GPU state.
    Status {
        /// Print JSON for scripts instead of a table.
        #[arg(long)]
        json: bool,
    },

    /// Claim GPUs and print their indices on stdout, e.g. `1,2`.
    ///
    /// All or nothing: with -n, either every requested GPU is claimed or none
    /// is and the exit status is 1. The lease is not tied to a process, so it
    /// expires after --hours unless --pid ties it to one. `renew` extends it.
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
    /// Naming a GPU frees it whatever process holds it. --all frees every
    /// lease of yours on this machine, except one tied to a running process
    /// outside the caller's own process tree.
    Release {
        /// Indices, e.g. `1 2` or `1,2`.
        #[arg(value_delimiter = ',', required_unless_present = "all")]
        gpus: Vec<u32>,

        /// Release all of your leases, except those held by another running process.
        #[arg(long, conflicts_with = "gpus")]
        all: bool,
    },

    /// Extend leases you took with `acquire`.
    ///
    /// A lease tied to a process ends with it, so it has no expiry to extend.
    Renew {
        /// Indices, e.g. `1 2` or `1,2`.
        #[arg(value_delimiter = ',', required_unless_present = "all")]
        gpus: Vec<u32>,

        /// Renew all of your leases on this machine.
        #[arg(long, conflicts_with = "gpus")]
        all: bool,

        /// Expire the leases H hours from now.
        #[arg(long, default_value_t = 12.0, value_name = "H")]
        hours: f64,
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

    /// Hold a lease's locks. Started by `acquire` and `run`.
    #[command(name = "__hold", hide = true)]
    Hold(HoldArgs),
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

/// The user running this command, and the machine it runs on.
struct Caller {
    uid: u32,
    user: String,
    host: String,
}

/// What a new lease is tied to, and why it was taken.
struct Terms {
    job: Option<Process>,
    expires_at: Option<f64>,
    note: Option<String>,
    cmd: Option<String>,
}

/// What a release or renewal did to one GPU's lease.
#[derive(Debug, PartialEq)]
enum Outcome {
    Done,
    NoLease,
    NoSuchGpu,
    OtherUser(String),
    OtherHost(String),
    RunningJob { pid: u32, note: Option<String> },
    NoExpiry,
    Stuck(String),
}

fn fail(msg: impl Display) -> ! {
    eprintln!("gpu-lease: {msg}");
    exit(1)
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

fn caller() -> Caller {
    let uid = Uid::current();
    let user = User::from_uid(uid)
        .ok()
        .flatten()
        .map_or_else(|| uid.to_string(), |user| user.name);
    let host = gethostname()
        .unwrap_or_else(|e| fail(format!("cannot read hostname: {e}")))
        .to_string_lossy()
        .into_owned();
    Caller {
        uid: uid.as_raw(),
        user,
        host,
    }
}

/// The lease directory that every user on this machine shares.
fn lease_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("GPU_LEASE_DIR") {
        let home = || std::env::home_dir().unwrap_or_else(|| fail("cannot find home directory"));
        return match dir.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => {
                home().join(rest.trim_start_matches('/'))
            }
            _ => PathBuf::from(dir),
        };
    }
    let canonical = Path::new("/var/lib/gpu-lease");
    if canonical.is_dir() {
        return canonical.to_path_buf();
    }
    if Path::new("/scratch").is_dir() {
        return PathBuf::from("/scratch/gpu-lease");
    }
    fail(
        "no lease directory: ask an admin to create /var/lib/gpu-lease (see --help), \
         or set GPU_LEASE_DIR",
    )
}

fn gpus() -> Vec<Gpu> {
    gpu::gpus().unwrap_or_else(|e| fail(e))
}

fn join_ids(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// One line per GPU.
fn describe(caller: &Caller, state: &State) -> Vec<String> {
    state
        .iter()
        .map(|(idx, gpu)| match gpu {
            GpuState::Leased(Some(lease)) => {
                let host = if lease.host == caller.host {
                    String::new()
                } else {
                    format!(" on {}", lease.host)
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
            GpuState::Leased(None) => format!("GPU {idx}: leased, details unavailable"),
            GpuState::Busy(pids) => {
                let pids: Vec<String> = pids.iter().map(u32::to_string).collect();
                format!("GPU {idx}: in use by another job (PID {})", pids.join(", "))
            }
            GpuState::Reserved => format!("GPU {idx}: reserved, never leased"),
            GpuState::Free => format!("GPU {idx}: free"),
        })
        .collect()
}

fn current_state(dir: &LeaseDir, gpus: &[Gpu], reserved: &HashSet<u32>) -> State {
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    dir.state(&lock, gpus, reserved).unwrap_or_else(|e| fail(e))
}

fn report(dir: &LeaseDir, caller: &Caller, gpus: &[Gpu], reserved: &HashSet<u32>) {
    for line in describe(caller, &current_state(dir, gpus, reserved)) {
        eprintln!("{line}");
    }
}

/// Claim GPUs and start the process that holds them, or exit 1 having
/// claimed none.
fn take(dir: &LeaseDir, caller: &Caller, gpus: &[Gpu], count: &Count, terms: Terms) -> Vec<u32> {
    let reserved = count.reserved();
    let candidates: Vec<&Gpu> = gpus
        .iter()
        .filter(|gpu| !reserved.contains(&gpu.index) && gpu.processes.is_empty())
        .collect();
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    let claim = dir
        .claim(&lock, &candidates, count.want())
        .unwrap_or_else(|e| fail(e));
    let Some(claim) = claim else {
        let state = dir
            .state(&lock, gpus, &reserved)
            .unwrap_or_else(|e| fail(e));
        for line in describe(caller, &state) {
            eprintln!("{line}");
        }
        let wanted = match count.want() {
            Want::Exactly(n) => n.to_string(),
            Want::UpTo(_) | Want::All => "any".to_string(),
        };
        let free = lease::free(&state).len();
        fail(format!(
            "wanted {wanted} GPU(s), {free} free. Nothing claimed; wait and retry."
        ))
    };

    let acquired_at = now();
    let mut holders = Vec::new();
    for locked in &claim {
        let lease = Lease {
            user: caller.user.clone(),
            uid: caller.uid,
            host: caller.host.clone(),
            holder: None,
            job: terms.job,
            note: terms.note.clone(),
            cmd: terms.cmd.clone(),
            acquired_at,
            expires_at: terms.expires_at,
        };
        match start_holder(locked, lease) {
            Ok(holder) => holders.push(holder),
            Err(e) => {
                for holder in holders {
                    let _ = holder::stop(holder);
                }
                fail(format!("cannot start the lease holder: {e}"));
            }
        }
    }
    claim.iter().map(|locked| locked.index).collect()
}

/// Record `lease` for `locked`, start the process that holds the lock, then
/// record that process as the holder.
fn start_holder(locked: &Locked, mut lease: Lease) -> io::Result<Process> {
    locked.record(&lease)?;
    let holder = holder::spawn(locked, lease.job, lease.expires_at)?;
    lease.holder = Some(holder);
    locked.record(&lease).inspect_err(|_| {
        let _ = holder::stop(holder);
    })?;
    Ok(holder)
}

fn status(dir: &LeaseDir, caller: &Caller, json: bool) {
    let gpus = gpus();
    let state = current_state(dir, &gpus, &reserved());
    if json {
        let report = status::json(caller, dir.path(), &gpus, &state);
        println!("{report:#}");
        return;
    }
    for line in describe(caller, &state) {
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

fn acquire(dir: &LeaseDir, caller: &Caller, count: &Count, hours: f64, pid: Option<u32>) {
    let job = pid.map(|pid| {
        Process::of(pid).unwrap_or_else(|| fail(format!("no running process has PID {pid}")))
    });
    let terms = Terms {
        job,
        expires_at: job.is_none().then(|| now() + hours * 3600.0),
        note: count.note.clone(),
        cmd: None,
    };
    let gpus = gpus();
    let chosen = take(dir, caller, &gpus, count, terms);
    report(dir, caller, &gpus, &count.reserved());
    println!("{}", join_ids(&chosen));
}

/// Why `caller` may not release `lease`, if they may not.
fn refusal(lease: &Lease, caller: &Caller, all: bool, lineage: &HashSet<u32>) -> Option<Outcome> {
    if lease.uid != caller.uid && caller.uid != 0 {
        return Some(Outcome::OtherUser(lease.user.clone()));
    }
    if lease.host != caller.host {
        return Some(Outcome::OtherHost(lease.host.clone()));
    }
    match lease.job {
        Some(job) if all && !lineage.contains(&job.pid) && job.is_alive() => {
            Some(Outcome::RunningJob {
                pid: job.pid,
                note: lease.note.clone(),
            })
        }
        _ => None,
    }
}

/// Stop the holder of `gpu`'s lease and wait for its lock to go.
fn release_one(
    dir: &LeaseDir,
    lock: &DirLock,
    caller: &Caller,
    gpu: &Gpu,
    all: bool,
    lineage: &HashSet<u32>,
) -> Outcome {
    if !dir.is_leased(lock, gpu).unwrap_or_else(|e| fail(e)) {
        return Outcome::NoLease;
    }
    let Some(lease) = dir.lease(gpu) else {
        return Outcome::Stuck("its record cannot be read".into());
    };
    if let Some(refused) = refusal(&lease, caller, all, lineage) {
        return refused;
    }
    let Some(holder) = lease.holder.filter(Process::is_alive) else {
        return Outcome::Stuck("its holder is not running".into());
    };
    if let Err(e) = holder::stop(holder) {
        return Outcome::Stuck(format!("cannot stop its holder, PID {}: {e}", holder.pid));
    }
    match dir.wait_free(lock, gpu, Duration::from_secs(5)) {
        Ok(true) => Outcome::Done,
        Ok(false) => Outcome::Stuck(format!("its holder, PID {}, kept the lock", holder.pid)),
        Err(e) => fail(e),
    }
}

/// Move the expiry of `gpu`'s lease to `hours` from now. Its holder reads the
/// new expiry within a second.
fn renew_one(dir: &LeaseDir, lock: &DirLock, caller: &Caller, gpu: &Gpu, hours: f64) -> Outcome {
    if !dir.is_leased(lock, gpu).unwrap_or_else(|e| fail(e)) {
        return Outcome::NoLease;
    }
    let Some(mut lease) = dir.lease(gpu) else {
        return Outcome::Stuck("its record cannot be read".into());
    };
    if let Some(refused) = refusal(&lease, caller, false, &HashSet::new()) {
        return refused;
    }
    if lease.expires_at.is_none() {
        return Outcome::NoExpiry;
    }
    lease.expires_at = Some(now() + hours * 3600.0);
    dir.rewrite(lock, gpu, &lease).unwrap_or_else(|e| fail(e));
    Outcome::Done
}

/// The GPUs that `release` or `renew` acts on: those named, or with `all`
/// every GPU whose lease the caller holds on this machine.
fn targets<'a>(
    dir: &LeaseDir,
    lock: &DirLock,
    caller: &Caller,
    gpus: &'a [Gpu],
    mut named: Vec<u32>,
    all: bool,
) -> Vec<(u32, Option<&'a Gpu>)> {
    if all {
        let mine = |gpu: &&Gpu| {
            dir.is_leased(lock, gpu).unwrap_or_else(|e| fail(e))
                && dir
                    .lease(gpu)
                    .is_some_and(|lease| lease.uid == caller.uid && lease.host == caller.host)
        };
        return gpus
            .iter()
            .filter(mine)
            .map(|gpu| (gpu.index, Some(gpu)))
            .collect();
    }
    named.sort_unstable();
    named.dedup();
    named
        .iter()
        .map(|&idx| (idx, gpus.iter().find(|gpu| gpu.index == idx)))
        .collect()
}

/// Print what `release` or `renew` did to GPU `idx`. `done` names the change
/// in the past tense, such as "released".
fn print_outcome(idx: u32, outcome: Outcome, done: &str) {
    match outcome {
        Outcome::Done => eprintln!("GPU {idx}: {done}"),
        Outcome::NoLease => eprintln!("GPU {idx}: no lease"),
        Outcome::NoSuchGpu => eprintln!("GPU {idx}: no such GPU"),
        Outcome::OtherUser(user) => eprintln!("GPU {idx}: held by {user}, not {done}"),
        Outcome::OtherHost(host) => eprintln!("GPU {idx}: held on {host}, not {done}"),
        Outcome::RunningJob { pid, note } => eprintln!(
            "GPU {idx}: held by running PID {pid} (`{}`), not {done}; \
             release {idx} by index to take it anyway",
            note.unwrap_or_default()
        ),
        Outcome::NoExpiry => {
            eprintln!("GPU {idx}: ends with its process, so it has no expiry to renew")
        }
        Outcome::Stuck(why) => eprintln!("GPU {idx}: not {done}; {why}"),
    }
}

fn release(dir: &LeaseDir, caller: &Caller, named: Vec<u32>, all: bool) {
    let gpus = gpus();
    let lineage = lineage();
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    let targets = targets(dir, &lock, caller, &gpus, named, all);
    if targets.is_empty() {
        eprintln!("gpu-lease: no leases of yours to release.");
    }
    for (idx, gpu) in targets {
        let outcome = gpu.map_or(Outcome::NoSuchGpu, |gpu| {
            release_one(dir, &lock, caller, gpu, all, &lineage)
        });
        print_outcome(idx, outcome, "released");
    }
}

fn renew(dir: &LeaseDir, caller: &Caller, named: Vec<u32>, all: bool, hours: f64) {
    let gpus = gpus();
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    let targets = targets(dir, &lock, caller, &gpus, named, all);
    if targets.is_empty() {
        eprintln!("gpu-lease: no leases of yours to renew.");
    }
    for (idx, gpu) in targets {
        let outcome = gpu.map_or(Outcome::NoSuchGpu, |gpu| {
            renew_one(dir, &lock, caller, gpu, hours)
        });
        print_outcome(idx, outcome, "renewed");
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

fn run(dir: &LeaseDir, caller: &Caller, count: &Count, cmd: &[String]) {
    let joined = cmd.join(" ");
    let note = count
        .note
        .clone()
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| joined.clone());
    let me = Process::current();
    let terms = Terms {
        job: Some(me),
        expires_at: None,
        note: Some(note.clone()),
        cmd: Some(joined),
    };
    let gpus = gpus();
    let chosen = take(dir, caller, &gpus, count, terms);
    report(dir, caller, &gpus, &count.reserved());
    let ids = join_ids(&chosen);
    eprintln!("gpu-lease: holding {ids} for `{note}` (PID {})", me.pid);

    let e = job(cmd, &ids).exec();
    fail(format!("cannot run {}: {e}", cmd[0]));
}

fn main() {
    let action = match Cli::parse().action {
        Action::Hold(args) => holder::hold(&args),
        action => action,
    };
    let dir = LeaseDir::open(lease_dir()).unwrap_or_else(|e| fail(e));
    let caller = caller();
    match action {
        Action::Status { json } => status(&dir, &caller, json),
        Action::Acquire { count, hours, pid } => acquire(&dir, &caller, &count, hours, pid),
        Action::Release { gpus, all } => release(&dir, &caller, gpus, all),
        Action::Renew { gpus, all, hours } => renew(&dir, &caller, gpus, all, hours),
        Action::Run { count, cmd } => run(&dir, &caller, &count, &cmd),
        Action::Hold(_) => unreachable!("handled above"),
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

    #[test]
    fn renew_takes_indices_or_all_and_hours() {
        let Action::Renew { gpus, all, hours } = parse(&["renew", "2,3", "--hours", "6"]).unwrap()
        else {
            panic!()
        };
        assert_eq!((gpus, all, hours), (vec![2, 3], false, 6.0));
        let Action::Renew { hours, .. } = parse(&["renew", "--all"]).unwrap() else {
            panic!()
        };
        assert_eq!(hours, 12.0);
        assert!(parse(&["renew"]).is_err());
    }

    #[test]
    fn the_holder_command_is_hidden_from_help() {
        let mut help = Vec::new();
        <Cli as clap::CommandFactory>::command()
            .write_long_help(&mut help)
            .unwrap();
        assert!(!String::from_utf8(help).unwrap().contains("__hold"));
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

    fn me() -> Caller {
        Caller {
            uid: 1000,
            user: "me".into(),
            host: "here".into(),
        }
    }

    fn lease_of(uid: u32, host: &str, job: Option<Process>) -> Lease {
        Lease {
            user: format!("user{uid}"),
            uid,
            host: host.into(),
            holder: None,
            job,
            note: Some("planted".into()),
            cmd: None,
            acquired_at: now(),
            expires_at: None,
        }
    }

    #[test]
    fn only_the_owner_or_root_may_release_a_lease() {
        let theirs = lease_of(2000, "here", None);
        assert_eq!(
            refusal(&theirs, &me(), false, &HashSet::new()),
            Some(Outcome::OtherUser("user2000".into()))
        );
        let root = Caller { uid: 0, ..me() };
        assert_eq!(refusal(&theirs, &root, false, &HashSet::new()), None);
        assert_eq!(
            refusal(&lease_of(1000, "here", None), &me(), false, &HashSet::new()),
            None
        );
    }

    #[test]
    fn a_lease_from_another_machine_is_not_released_here() {
        let elsewhere = lease_of(1000, "there", None);
        assert_eq!(
            refusal(&elsewhere, &me(), false, &HashSet::new()),
            Some(Outcome::OtherHost("there".into()))
        );
    }

    #[test]
    fn release_all_spares_a_running_job_outside_the_callers_tree() {
        let job = Process::current();
        let lease = lease_of(1000, "here", Some(job));
        let running = Some(Outcome::RunningJob {
            pid: job.pid,
            note: Some("planted".into()),
        });
        assert_eq!(refusal(&lease, &me(), true, &HashSet::new()), running);
        assert_eq!(
            refusal(&lease, &me(), true, &HashSet::from([job.pid])),
            None
        );
        assert_eq!(
            refusal(&lease, &me(), false, &HashSet::new()),
            None,
            "named"
        );
    }
}
