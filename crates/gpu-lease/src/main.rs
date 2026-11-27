//! Claim GPUs atomically so concurrent jobs do not collide. See `gpu-lease --help`.

mod audit;
mod gpu;
mod holder;
mod lease;
mod policy;
mod process;
mod status;

use std::collections::HashSet;
use std::fmt::Display;
use std::io::{self, IsTerminal};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};
use std::thread;
use std::time::{Duration, Instant};

use clap::builder::RangedU64ValueParser;
use clap::{Args, Parser, Subcommand};
use nix::unistd::{Uid, User, gethostname};

use audit::{Cause, Event};
use gpu::Gpu;
use holder::HoldArgs;
use lease::{DirLock, Lease, LeaseDir, Locked, State, Want, now};
use policy::{Barrier, GpuList, Policy};
use process::{Process, lineage};

/// Claim GPUs atomically so concurrent jobs do not collide.
///
/// Checking `nvidia-smi` and then launching is a race. Two jobs that check
/// within the same few seconds see the same free GPU and both take it. This
/// tool does the check and the claim inside one lock, so only one caller can
/// win a given GPU.
///
/// A GPU is available when no lease holds it, the NVIDIA driver reports no
/// compute process on it, and the shared policy leaves it to you. The
/// process test catches jobs started without this tool. Free memory is never
/// the test.
///
/// The policy reserves GPUs for everyone and claims GPUs for one user. A new
/// machine reserves and claims nothing. `reserve` and `claim` change it.
/// GPU_LEASE_RESERVED overrides the reservations for one caller.
///
/// The audit log in the lease directory holds one JSON object per line for
/// every policy change and for every lease's start, renewal and end, in a
/// file per month such as audit-2026-11.log. A lease's start lists the
/// reservations and claims it overrode.
///
/// Every user on a machine shares one lease directory. It is fixed when
/// gpu-lease is built, from GPU_LEASE_DIR, and defaults to /scratch/gpu-lease.
/// `status` shows it. A missing one is created world-writable and sticky, like
/// /tmp. An admin can create it instead, as with `install -d -m 3770 -g GROUP
/// DIR` to admit one group.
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
/// A GPU with MIG enabled, or one the driver reports an error for, shows as
/// unusable and is never leased.
///
/// This is not a scheduler. Nothing stops a job that ignores the tool, and
/// there is no queue: `--wait` retries until GPUs free up, in no set order.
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
        #[arg(long, default_value_t = 12.0, value_name = "H", value_parser = hours)]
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
    ///
    /// The exit status is 1 when a GPU stays held that should not: another
    /// user's lease, one that cannot be stopped, or an index this machine
    /// lacks. A GPU without a lease is free, so it counts as released.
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
    ///
    /// The exit status is 1 when a named GPU's lease was not extended, for
    /// any reason. --all skips leases tied to a process and still exits 0.
    Renew {
        /// Indices, e.g. `1 2` or `1,2`.
        #[arg(value_delimiter = ',', required_unless_present = "all")]
        gpus: Vec<u32>,

        /// Renew all of your leases on this machine.
        #[arg(long, conflicts_with = "gpus")]
        all: bool,

        /// Expire the leases H hours from now.
        #[arg(long, default_value_t = 12.0, value_name = "H", value_parser = hours)]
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

    /// Keep GPUs for one user. Others skip them unless they pass
    /// --ignore-claims.
    Claim {
        /// GPUs, e.g. `4` or `4-7`.
        gpus: GpuList,

        /// The user to keep them for. Defaults to you.
        #[arg(long = "for", value_name = "USER")]
        user: Option<String>,
    },

    /// Remove the claims on GPUs, whoever made them.
    Unclaim {
        /// GPUs, e.g. `4` or `4-7`.
        gpus: GpuList,
    },

    /// Keep GPUs out of every user's pool, as for maintenance.
    Reserve {
        /// GPUs, e.g. `0` or `0,7`.
        gpus: GpuList,

        /// Why. Shown in status.
        #[arg(long)]
        note: Option<String>,
    },

    /// Return reserved GPUs to the pool.
    Unreserve {
        /// GPUs, e.g. `0` or `0,7`.
        gpus: GpuList,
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

    /// Claim exactly these GPUs, e.g. `5,3`, or fail. Their order is the
    /// order of CUDA_VISIBLE_DEVICES.
    #[arg(long, value_name = "GPUS", conflicts_with_all = ["n", "up_to", "all", "prefer"])]
    gpu: Option<GpuList>,

    /// Try these GPUs first, e.g. `6,7`, then any other free GPU.
    #[arg(long, value_name = "GPUS")]
    prefer: Option<GpuList>,

    /// Wait up to SECONDS for GPUs to free up, or `inf` to wait for good.
    #[arg(long, default_value_t = 0.0, value_name = "SECONDS", value_parser = seconds)]
    wait: f64,

    /// What the GPUs are for. Shown in status.
    #[arg(long)]
    note: Option<String>,

    /// Also lease reserved GPUs. Only with the user's explicit say-so. Goes
    /// to the audit log, with --reason if given.
    #[arg(long)]
    allow_reserved: bool,

    /// Also take GPUs that other users claimed. Needs --reason, which goes to
    /// the audit log.
    #[arg(long, requires = "reason")]
    ignore_claims: bool,

    /// Why --ignore-claims or --allow-reserved is needed.
    #[arg(long)]
    reason: Option<String>,
}

impl Count {
    fn want(&self) -> Want {
        match (&self.gpu, self.up_to) {
            (Some(list), _) => Want::Exactly(list.0.len()),
            _ if self.all => Want::All,
            (None, Some(n)) => Want::UpTo(n),
            (None, None) => Want::Exactly(self.n),
        }
    }

    /// The GPUs to try, in order: the --gpu list alone, or the --prefer list
    /// and then every other GPU.
    fn ranked<'a>(&self, gpus: &'a [Gpu]) -> Vec<&'a Gpu> {
        let find = |index: &u32| {
            gpus.iter()
                .find(|gpu| gpu.index == *index)
                .unwrap_or_else(|| fail(format!("this machine has no GPU {index}")))
        };
        if let Some(list) = &self.gpu {
            return list.0.iter().map(find).collect();
        }
        let preferred: Vec<&Gpu> = self
            .prefer
            .iter()
            .flat_map(|list| &list.0)
            .map(find)
            .collect();
        let rest = gpus
            .iter()
            .filter(|gpu| !preferred.iter().any(|p| p.index == gpu.index));
        preferred.iter().copied().chain(rest).collect()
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
    /// How long the lease lasts, in seconds, when no process ends it.
    lifetime: Option<f64>,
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

impl Outcome {
    /// Whether `release` failed: the GPU stays held against the caller's
    /// wish, or the machine has no such GPU. A GPU without a lease is free,
    /// and `--all` spares running jobs on purpose.
    fn fails_release(&self) -> bool {
        matches!(
            self,
            Outcome::NoSuchGpu | Outcome::OtherUser(_) | Outcome::OtherHost(_) | Outcome::Stuck(_)
        )
    }

    /// Whether `renew` failed: a lease the caller counts on was not extended.
    /// With `all`, leases that end with their process are skipped on purpose.
    fn fails_renew(&self, all: bool) -> bool {
        match self {
            Outcome::Done => false,
            Outcome::NoExpiry => !all,
            _ => true,
        }
    }
}

/// A number of hours above 0 whose seconds fit a timestamp.
fn hours(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(hours) if hours > 0.0 && (hours * 3600.0).is_finite() => Ok(hours),
        _ => Err(format!("expected hours above 0; got {text:?}")),
    }
}

/// A number of seconds, at least 0, or `inf`.
fn seconds(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(seconds) if seconds >= 0.0 => Ok(seconds),
        _ => Err(format!(
            "expected seconds of at least 0, or inf; got {text:?}"
        )),
    }
}

fn fail(msg: impl Display) -> ! {
    eprintln!("gpu-lease: {msg}");
    exit(1)
}

/// The policy that every user on this machine shares.
fn shared_policy(dir: &LeaseDir, lock: &DirLock) -> Policy {
    dir.policy(lock).unwrap_or_else(|e| fail(e))
}

/// `shared` as this caller applies it: its reservations are replaced by
/// the indices in GPU_LEASE_RESERVED, among `gpus`, when that is set.
fn effective(shared: &Policy, gpus: &[Gpu]) -> Policy {
    let mut policy = shared.clone();
    if let Ok(list) = std::env::var("GPU_LEASE_RESERVED") {
        policy.reserved = list
            .split(',')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .filter_map(|x| {
                let index: u32 = x
                    .parse()
                    .unwrap_or_else(|_| fail(format!("bad GPU_LEASE_RESERVED entry {x:?}")));
                let gpu = gpus.iter().find(|gpu| gpu.index == index)?;
                Some((gpu.uuid.clone(), "GPU_LEASE_RESERVED".to_string()))
            })
            .collect();
    }
    policy
}

fn caller() -> Caller {
    let uid = Uid::current().as_raw();
    let host = gethostname()
        .unwrap_or_else(|e| fail(format!("cannot read hostname: {e}")))
        .to_string_lossy()
        .into_owned();
    Caller {
        uid,
        user: process::user_name(uid),
        host,
    }
}

/// The lease directory that every user on a machine shares. It is fixed when
/// gpu-lease is built, from GPU_LEASE_DIR at build time, so that no one splits
/// the leases by setting a variable. The PGL machines keep it on local /scratch.
const LEASE_DIR: &str = match option_env!("GPU_LEASE_DIR") {
    Some(dir) => dir,
    None => "/scratch/gpu-lease",
};

const _: () = assert!(
    matches!(LEASE_DIR.as_bytes().first(), Some(b'/')),
    "GPU_LEASE_DIR must be an absolute path"
);

/// The lease directory. Debug builds also take GPU_LEASE_DIR at run time, so
/// that tests can use their own.
fn lease_dir() -> PathBuf {
    #[cfg(debug_assertions)]
    if let Some(dir) = std::env::var_os("GPU_LEASE_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(LEASE_DIR)
}

/// Whether this runs inside a container, whose /scratch is the host's only
/// when it was bound in.
fn in_container() -> bool {
    ["APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"]
        .iter()
        .any(|var| std::env::var_os(var).is_some())
        || Path::new("/.dockerenv").exists()
        || Path::new("/run/.containerenv").exists()
}

fn gpus() -> Vec<Gpu> {
    gpu::gpus().unwrap_or_else(|e| fail(e))
}

fn join_ids(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// Whether to color what goes to `stream`: only on a terminal, and never when
/// NO_COLOR is set.
fn colors(stream: &impl IsTerminal) -> bool {
    stream.is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty())
}

/// The policy and what each GPU is doing, read under the directory's lock.
fn snapshot(dir: &LeaseDir, caller: &Caller, gpus: &[Gpu]) -> (Policy, State) {
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    let policy = effective(&shared_policy(dir, &lock), gpus);
    let state = dir.state(&lock, gpus, &policy, &caller.user);
    (policy, state)
}

/// Print the status table to stderr, where `acquire` and `run` report.
fn report(dir: &LeaseDir, caller: &Caller, gpus: &[Gpu], policy: &Policy, state: &State) {
    let color = colors(&io::stderr());
    eprint!(
        "{}",
        status::table(caller, dir.path(), gpus, policy, state, color)
    );
}

/// Claim GPUs and start the processes that hold them, retrying for up to
/// --wait seconds. Exits 1 having claimed none when the wait runs out.
fn take(dir: &LeaseDir, caller: &Caller, count: &Count, terms: &Terms) -> Vec<u32> {
    if count.reason.is_some() && !count.ignore_claims && !count.allow_reserved {
        fail("--reason explains --ignore-claims or --allow-reserved, so it needs one of them");
    }
    let start = Instant::now();
    let mut waiting = false;
    loop {
        let gpus = gpus();
        let (policy, state) = match try_take(dir, caller, &gpus, count, terms) {
            Ok(chosen) => return chosen,
            Err(shortfall) => shortfall,
        };
        let wanted = match (&count.gpu, count.want()) {
            (Some(list), _) => format!("GPU(s) {}", join_ids(&list.0)),
            (None, Want::Exactly(n)) => format!("{n} GPU(s)"),
            (None, Want::UpTo(_) | Want::All) => "any GPU(s)".to_string(),
        };
        let left = count.wait - start.elapsed().as_secs_f64();
        if left <= 0.0 {
            report(dir, caller, &gpus, &policy, &state);
            let free = lease::free(&state).len();
            fail(format!(
                "wanted {wanted}, {free} free. Nothing claimed; wait and retry."
            ));
        }
        if !waiting {
            eprintln!("gpu-lease: waiting for {wanted}");
            waiting = true;
        }
        // Jitter spreads out callers that wait together, so they do not
        // retry in lockstep.
        let jitter = now().fract();
        thread::sleep(Duration::from_secs_f64(left.min(1.5 + jitter)));
    }
}

/// Claim GPUs once and start the processes that hold them. Returns the
/// policy and state that left too few GPUs when the claim falls short.
fn try_take(
    dir: &LeaseDir,
    caller: &Caller,
    gpus: &[Gpu],
    count: &Count,
    terms: &Terms,
) -> Result<Vec<u32>, (Policy, State)> {
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    let shared = shared_policy(dir, &lock);
    let policy = effective(&shared, gpus);
    let barrier = |gpu: &Gpu| {
        policy.barrier(
            &gpu.uuid,
            &caller.user,
            count.allow_reserved,
            count.ignore_claims,
        )
    };
    let ranked = count.ranked(gpus);
    if count.gpu.is_some()
        && let Some(gpu) = ranked.iter().find(|gpu| gpu.problem.is_some())
    {
        fail(format!(
            "GPU {} is unusable: {}",
            gpu.index,
            gpu.problem.as_deref().unwrap_or_default()
        ));
    }
    if count.gpu.is_some()
        && let Some((gpu, barred)) = ranked.iter().find_map(|gpu| Some((gpu, barrier(gpu)?)))
    {
        fail(match barred {
            Barrier::Reserved(note) => {
                format!(
                    "GPU {} is reserved ({note}); --allow-reserved takes it",
                    gpu.index
                )
            }
            Barrier::ClaimedBy(owner) => format!(
                "GPU {} is claimed by {owner}; --ignore-claims --reason takes it",
                gpu.index
            ),
        });
    }
    let candidates: Vec<&Gpu> = ranked
        .into_iter()
        .filter(|gpu| gpu.problem.is_none() && gpu.processes.is_empty() && barrier(gpu).is_none())
        .collect();
    let Some(claim) = dir.claim(&lock, &candidates, count.want()) else {
        let state = dir.state(&lock, gpus, &policy, &caller.user);
        return Err((policy, state));
    };

    let acquired_at = now();
    let mut holders = Vec::new();
    let mut leases = Vec::new();
    let give_up = |holders: Vec<Process>, why: String| -> ! {
        for holder in holders {
            let _ = holder::stop(holder);
        }
        fail(why)
    };
    for locked in &claim {
        let overrides = shared.overrides(&locked.uuid, &caller.user, count.reason.as_deref());
        let lease = Lease {
            user: caller.user.clone(),
            uid: caller.uid,
            host: caller.host.clone(),
            holder: None,
            job: terms.job,
            note: terms.note.clone(),
            cmd: terms.cmd.clone(),
            acquired_at,
            expires_at: terms.lifetime.map(|seconds| acquired_at + seconds),
            overrides,
        };
        match start_holder(locked, lease.clone()) {
            Ok(holder) => holders.push(holder),
            Err(e) => give_up(holders, format!("cannot start the lease holder: {e}")),
        }
        leases.push(lease);
    }
    for (locked, lease) in claim.iter().zip(&leases) {
        let start = Event::Start {
            job: lease.job.map(|job| job.pid),
            expires: lease.expires_at.map(audit::local),
            note: lease.note.as_deref(),
            cmd: lease.cmd.as_deref(),
            overrides: &lease.overrides,
        };
        if let Err(e) = audit::record(dir.path(), &lease.user, locked.index, &locked.uuid, &start) {
            give_up(holders, format!("nothing claimed: {e}"));
        }
    }
    Ok(claim.iter().map(|locked| locked.index).collect())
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
    let (policy, state) = snapshot(dir, caller, &gpus);
    if json {
        let report = status::json(caller, dir.path(), &gpus, &policy, &state);
        println!("{report:#}");
    } else {
        let color = colors(&io::stdout());
        let table = status::table(caller, dir.path(), &gpus, &policy, &state, color);
        print!("{table}");
    }
}

/// Change the policy on each GPU in `list` with `change`, which says what it
/// did, then log `event` for each to the audit log.
fn change_policy(
    dir: &LeaseDir,
    caller: &Caller,
    list: &GpuList,
    event: &Event,
    change: impl Fn(&mut Policy, &Gpu) -> String,
) {
    let known = gpus();
    let named: Vec<&Gpu> = list
        .0
        .iter()
        .map(|&index| {
            known
                .iter()
                .find(|gpu| gpu.index == index)
                .unwrap_or_else(|| fail(format!("this machine has no GPU {index}")))
        })
        .collect();
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    let mut policy = dir.policy(&lock).unwrap_or_else(|e| fail(e));
    for gpu in &named {
        eprintln!("GPU {}: {}", gpu.index, change(&mut policy, gpu));
    }
    dir.set_policy(&lock, &policy).unwrap_or_else(|e| fail(e));
    for gpu in named {
        audit::record(dir.path(), &caller.user, gpu.index, &gpu.uuid, event)
            .unwrap_or_else(|e| fail(e));
    }
}

fn claim(dir: &LeaseDir, caller: &Caller, list: &GpuList, user: Option<String>) {
    let user = user.unwrap_or_else(|| caller.user.clone());
    if !matches!(User::from_name(&user), Ok(Some(_))) {
        fail(format!("no user is named {user}"));
    }
    let event = Event::Claim { owner: &user };
    change_policy(dir, caller, list, &event, |policy, gpu| {
        match policy.claims.insert(gpu.uuid.clone(), user.clone()) {
            Some(old) if old != user => format!("claimed for {user}, was {old}'s"),
            _ => format!("claimed for {user}"),
        }
    });
}

fn unclaim(dir: &LeaseDir, caller: &Caller, list: &GpuList) {
    change_policy(
        dir,
        caller,
        list,
        &Event::Unclaim,
        |policy, gpu| match policy.claims.remove(&gpu.uuid) {
            Some(owner) => format!("no longer claimed for {owner}"),
            None => "was not claimed".into(),
        },
    );
}

fn reserve(dir: &LeaseDir, caller: &Caller, list: &GpuList, note: Option<String>) {
    let note = note.unwrap_or_else(|| format!("reserved by {}", caller.user));
    let event = Event::Reserve { note: &note };
    change_policy(dir, caller, list, &event, |policy, gpu| {
        policy.reserved.insert(gpu.uuid.clone(), note.clone());
        format!("reserved, {note}")
    });
}

fn unreserve(dir: &LeaseDir, caller: &Caller, list: &GpuList) {
    change_policy(
        dir,
        caller,
        list,
        &Event::Unreserve,
        |policy, gpu| match policy.reserved.remove(&gpu.uuid) {
            Some(_) => "no longer reserved".into(),
            None => "was not reserved".into(),
        },
    );
}

fn acquire(dir: &LeaseDir, caller: &Caller, count: &Count, hours: f64, pid: Option<u32>) {
    let job = pid.map(|pid| {
        Process::of(pid).unwrap_or_else(|| fail(format!("no running process has PID {pid}")))
    });
    let terms = Terms {
        job,
        lifetime: job.is_none().then_some(hours * 3600.0),
        note: count.note.clone(),
        cmd: None,
    };
    let chosen = take(dir, caller, count, &terms);
    let gpus = gpus();
    let (policy, state) = snapshot(dir, caller, &gpus);
    report(dir, caller, &gpus, &policy, &state);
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

/// Append `event` about `lease` on `gpu` to the audit log. A failure is only
/// reported, since the release or renewal it describes is already done.
fn log(dir: &LeaseDir, lease: &Lease, gpu: &Gpu, event: &Event) {
    if let Err(e) = audit::record(dir.path(), &lease.user, gpu.index, &gpu.uuid, event) {
        eprintln!("gpu-lease: {e}");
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
    match dir.is_leased(lock, gpu) {
        Ok(true) => {}
        Ok(false) => return Outcome::NoLease,
        Err(e) => return Outcome::Stuck(e.to_string()),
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
        Ok(true) => {
            let end = Event::End {
                cause: Cause::Released,
                by: Some(&caller.user),
                held_seconds: (now() - lease.acquired_at) as u64,
            };
            log(dir, &lease, gpu, &end);
            Outcome::Done
        }
        Ok(false) => Outcome::Stuck(format!("its holder, PID {}, kept the lock", holder.pid)),
        Err(e) => fail(e),
    }
}

/// Move the expiry of `gpu`'s lease to `hours` from now. Its holder reads the
/// new expiry within a second.
fn renew_one(dir: &LeaseDir, lock: &DirLock, caller: &Caller, gpu: &Gpu, hours: f64) -> Outcome {
    match dir.is_leased(lock, gpu) {
        Ok(true) => {}
        Ok(false) => return Outcome::NoLease,
        Err(e) => return Outcome::Stuck(e.to_string()),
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
    let expires_at = now() + hours * 3600.0;
    lease.expires_at = Some(expires_at);
    dir.rewrite(lock, gpu, &lease).unwrap_or_else(|e| fail(e));
    let renewal = Event::Renew {
        by: &caller.user,
        expires: audit::local(expires_at),
    };
    log(dir, &lease, gpu, &renewal);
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
            matches!(dir.is_leased(lock, gpu), Ok(true))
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
    let mut failed = false;
    for (idx, gpu) in targets {
        let outcome = gpu.map_or(Outcome::NoSuchGpu, |gpu| {
            release_one(dir, &lock, caller, gpu, all, &lineage)
        });
        failed |= outcome.fails_release();
        print_outcome(idx, outcome, "released");
    }
    if failed {
        exit(1);
    }
}

fn renew(dir: &LeaseDir, caller: &Caller, named: Vec<u32>, all: bool, hours: f64) {
    let gpus = gpus();
    let lock = dir.lock().unwrap_or_else(|e| fail(e));
    let targets = targets(dir, &lock, caller, &gpus, named, all);
    if targets.is_empty() {
        eprintln!("gpu-lease: no leases of yours to renew.");
    }
    let mut failed = false;
    for (idx, gpu) in targets {
        let outcome = gpu.map_or(Outcome::NoSuchGpu, |gpu| {
            renew_one(dir, &lock, caller, gpu, hours)
        });
        failed |= outcome.fails_renew(all);
        print_outcome(idx, outcome, "renewed");
    }
    if failed {
        exit(1);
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
        lifetime: None,
        note: Some(note.clone()),
        cmd: Some(joined),
    };
    let chosen = take(dir, caller, count, &terms);
    let gpus = gpus();
    let (policy, state) = snapshot(dir, caller, &gpus);
    report(dir, caller, &gpus, &policy, &state);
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
    let path = lease_dir();
    if !path.exists() && in_container() {
        fail(format!(
            "{}: missing inside a container. Leases count only in the host's directory, so run \
             gpu-lease on the host or bind it in, as with `apptainer exec --bind /scratch`.",
            path.display()
        ));
    }
    let dir = LeaseDir::open(path).unwrap_or_else(|e| fail(e));
    let caller = caller();
    match action {
        Action::Status { json } => status(&dir, &caller, json),
        Action::Acquire { count, hours, pid } => acquire(&dir, &caller, &count, hours, pid),
        Action::Release { gpus, all } => release(&dir, &caller, gpus, all),
        Action::Renew { gpus, all, hours } => renew(&dir, &caller, gpus, all, hours),
        Action::Run { count, cmd } => run(&dir, &caller, &count, &cmd),
        Action::Claim { gpus, user } => claim(&dir, &caller, &gpus, user),
        Action::Unclaim { gpus } => unclaim(&dir, &caller, &gpus),
        Action::Reserve { gpus, note } => reserve(&dir, &caller, &gpus, note),
        Action::Unreserve { gpus } => unreserve(&dir, &caller, &gpus),
        Action::Hold(_) => unreachable!("handled above"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    /// Words that the command line takes, so random lists of them reach deep
    /// into parsing.
    const WORDS: &[&str] = &[
        "status",
        "acquire",
        "release",
        "renew",
        "run",
        "claim",
        "unclaim",
        "reserve",
        "unreserve",
        "__hold",
        "--",
        "-n",
        "--up-to",
        "--all",
        "--gpu",
        "--prefer",
        "--wait",
        "--note",
        "--allow-reserved",
        "--ignore-claims",
        "--reason",
        "--hours",
        "--pid",
        "--for",
        "--json",
        "--lease",
        "--job",
        "--expires-at",
        "--detached",
        "0",
        "1",
        "-1",
        "3,1",
        "0-7",
        "7-0",
        "inf",
        "nan",
        "1e308",
        "12:34",
        "x",
        "",
        "{gpus}",
        "\u{0}",
        "é",
    ];

    proptest! {
        #[test]
        fn time_flags_take_only_sensible_numbers(text in "\\PC{0,12}") {
            if let Ok(hours) = hours(&text) {
                prop_assert!(hours > 0.0 && (hours * 3600.0).is_finite());
            }
            if let Ok(seconds) = seconds(&text) {
                prop_assert!(seconds >= 0.0);
            }
        }

        #[test]
        fn any_command_line_parses_or_fails_cleanly(
            words in proptest::collection::vec(proptest::sample::select(WORDS), 0..10)
        ) {
            let _ = parse(&words);
        }
    }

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
    fn ignoring_claims_needs_a_reason() {
        assert!(parse(&["acquire", "--ignore-claims"]).is_err());
        assert!(parse(&["acquire", "--allow-reserved", "--reason", "debug"]).is_ok());
        let Action::Acquire { count, .. } =
            parse(&["acquire", "--ignore-claims", "--reason", "deadline"]).unwrap()
        else {
            panic!()
        };
        assert!(count.ignore_claims);
        assert_eq!(count.reason.as_deref(), Some("deadline"));
    }

    #[test]
    fn gpu_takes_exact_gpus_and_sets_the_count() {
        assert_eq!(count_of(&["acquire", "--gpu", "5,3"]), Want::Exactly(2));
        assert_eq!(
            count_of(&["run", "--prefer", "6", "-n", "2", "--", "x"]),
            Want::Exactly(2)
        );
        assert!(parse(&["acquire", "--gpu", "1", "-n", "2"]).is_err());
        assert!(parse(&["acquire", "--gpu", "1", "--prefer", "2"]).is_err());
        assert!(parse(&["acquire", "--gpu", "1", "--all"]).is_err());
    }

    #[test]
    fn wait_takes_seconds_or_inf_and_defaults_to_none() {
        let wait_of = |args: &[&str]| match parse(args).unwrap() {
            Action::Acquire { count, .. } | Action::Run { count, .. } => count.wait,
            _ => panic!(),
        };
        assert_eq!(wait_of(&["acquire"]), 0.0);
        assert_eq!(wait_of(&["acquire", "--wait", "90"]), 90.0);
        assert_eq!(wait_of(&["run", "--wait", "inf", "--", "x"]), f64::INFINITY);
        assert!(parse(&["acquire", "--wait", "-1"]).is_err());
        assert!(parse(&["acquire", "--wait", "nan"]).is_err());
    }

    #[test]
    fn hours_must_be_above_zero_and_finite() {
        for bad in ["0", "-1", "inf", "nan", "1e306"] {
            assert!(parse(&["acquire", "--hours", bad]).is_err(), "{bad}");
            assert!(parse(&["renew", "--all", "--hours", bad]).is_err(), "{bad}");
        }
        assert!(parse(&["acquire", "--hours", "0.5"]).is_ok());
    }

    #[test]
    fn policy_commands_take_gpu_lists() {
        let Action::Claim { gpus, user } = parse(&["claim", "4-5", "--for", "alice"]).unwrap()
        else {
            panic!()
        };
        assert_eq!(
            (gpus, user.as_deref()),
            (GpuList(vec![4, 5]), Some("alice"))
        );
        let Action::Reserve { gpus, note } = parse(&["reserve", "0,7", "--note", "fan"]).unwrap()
        else {
            panic!()
        };
        assert_eq!((gpus, note.as_deref()), (GpuList(vec![0, 7]), Some("fan")));
        assert!(parse(&["unclaim", "x"]).is_err());
        assert!(parse(&["unreserve"]).is_err());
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
            overrides: Vec::new(),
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
