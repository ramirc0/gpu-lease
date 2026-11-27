//! The background process that keeps one GPU's lease lock held.

use std::env;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::thread;
use std::time::Duration;

use clap::Args;
use nix::fcntl::{FcntlArg, FdFlag, fcntl};
use nix::sys::signal::{Signal, kill};
use nix::unistd::{Pid, Uid, setsid};

use crate::audit::{self, Cause, Event};
use crate::lease::{Locked, now, read};
use crate::process::{Process, user_name};

/// Arguments of the hidden `__hold` command, which [`spawn`] passes.
#[derive(Args)]
pub struct HoldArgs {
    /// The GPU's lock file, where the holder rereads its expiry.
    #[arg(long)]
    lease: PathBuf,

    /// The GPU's index, for the audit log.
    #[arg(long)]
    gpu: u32,

    /// The GPU's UUID, for the audit log.
    #[arg(long)]
    uuid: String,

    /// End the lease when this process exits.
    #[arg(long)]
    job: Option<Process>,

    /// End the lease at this time, in seconds since the epoch, until the
    /// lease file gives another.
    #[arg(long)]
    expires_at: Option<f64>,

    /// Marks the second stage, which runs outside the caller's process tree.
    #[arg(long)]
    detached: bool,
}

/// Start a holder for `locked` and return it.
///
/// The holder inherits this one lock, so the GPU stays locked after this
/// process closes its copy. Every other descriptor stays close-on-exec, so
/// each GPU of a lease has its own holder and can be released alone. The
/// holder keeps the lock until `job` exits, the lease expires, or it receives
/// SIGTERM. It logs the first two ends to the audit log. SIGTERM kills it
/// before it could, so whoever sends that logs the release.
///
/// # Errors
///
/// Fails when the holder cannot be started or does not report itself.
pub fn spawn(
    locked: &Locked,
    job: Option<Process>,
    expires_at: Option<f64>,
) -> io::Result<Process> {
    fcntl(locked.file(), FcntlArg::F_SETFD(FdFlag::empty()))?;
    let started = start(locked, job, expires_at);
    fcntl(locked.file(), FcntlArg::F_SETFD(FdFlag::FD_CLOEXEC))?;
    started
}

/// Ask `holder` to let go of its lock, if it still runs.
///
/// # Errors
///
/// Fails when the signal cannot be sent, for example to another user's
/// holder.
pub fn stop(holder: Process) -> nix::Result<()> {
    if !holder.is_alive() {
        return Ok(());
    }
    let pid = i32::try_from(holder.pid).map_err(|_| nix::Error::ESRCH)?;
    kill(Pid::from_raw(pid), Signal::SIGTERM)
}

/// This program's file, for starting holders. Once an upgrade replaces the
/// file, `/proc/self/exe` still reaches the version that is running, so a
/// caller and its holders never mix versions.
fn this_program() -> PathBuf {
    env::current_exe()
        .ok()
        .filter(|path| path.exists())
        .unwrap_or_else(|| PathBuf::from("/proc/self/exe"))
}

fn start(locked: &Locked, job: Option<Process>, expires_at: Option<f64>) -> io::Result<Process> {
    let mut holder = Command::new(this_program());
    holder.args(["__hold", "--lease"]).arg(locked.path()).args([
        "--gpu",
        &locked.index.to_string(),
        "--uuid",
        &locked.uuid,
    ]);
    if let Some(job) = job {
        holder.arg("--job").arg(job.to_string());
    }
    if let Some(at) = expires_at {
        holder.arg("--expires-at").arg(at.to_string());
    }
    let mut first = holder
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let report = first.stdout.take().expect("stdout is piped");
    first.wait()?;
    let mut line = String::new();
    BufReader::new(report).read_line(&mut line)?;
    line.trim()
        .parse()
        .map_err(|_| io::Error::other("the lease holder exited before it started"))
}

/// Run as the holder of a lease, and exit when the lease ends.
pub fn hold(args: &HoldArgs) -> ! {
    if !args.detached {
        // A second start puts the holder outside the caller's process tree,
        // so it is never a child of the job that `run` becomes.
        let detached = Command::new(this_program())
            .args(env::args_os().skip(1))
            .arg("--detached")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        process::exit(i32::from(detached.is_err()));
    }

    let _ = setsid();
    let _ = env::set_current_dir("/");
    let me = Process::current();
    let mut stdout = io::stdout();
    if writeln!(stdout, "{me}")
        .and_then(|()| stdout.flush())
        .is_err()
    {
        process::exit(1);
    }
    let started = now();
    let mut expires_at = args.expires_at;
    let cause = loop {
        if let Some(cause) = ending(&args.lease, me, args.job, &mut expires_at) {
            break cause;
        }
        thread::sleep(Duration::from_secs(1));
    };
    if let Some(dir) = args.lease.parent() {
        let end = Event::End {
            cause,
            by: None,
            held_seconds: (now() - started) as u64,
        };
        let user = user_name(Uid::current().as_raw());
        let _ = audit::record(dir, &user, args.gpu, &args.uuid, &end);
    }
    process::exit(0)
}

/// Why the lease that `me` holds is over, if it is: its job exited, it
/// expired, or its lock file names another holder, which means the claim that
/// started `me` never finished. A record that cannot be read keeps the last
/// expiry seen, since a renewal may be rewriting it.
fn ending(
    path: &Path,
    me: Process,
    job: Option<Process>,
    expires_at: &mut Option<f64>,
) -> Option<Cause> {
    if job.is_some_and(|job| !job.is_alive()) {
        return Some(Cause::JobExited);
    }
    if let Some(lease) = read(path) {
        if lease.holder.is_some_and(|holder| holder != me) {
            return Some(Cause::Replaced);
        }
        *expires_at = lease.expires_at;
    }
    expires_at
        .is_some_and(|at| now() > at)
        .then_some(Cause::Expired)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;
    use crate::lease::Lease;

    fn lease(holder: Option<Process>, expires_at: Option<f64>) -> Lease {
        Lease {
            user: "tester".into(),
            uid: 1,
            host: "here".into(),
            holder,
            job: None,
            note: None,
            cmd: None,
            acquired_at: now(),
            expires_at,
            overrides: Vec::new(),
        }
    }

    fn written(tmp: &TempDir, lease: &Lease) -> PathBuf {
        let path = tmp.path().join("GPU-1.lock");
        fs::write(&path, serde_json::to_string(lease).unwrap()).unwrap();
        path
    }

    fn exited() -> Process {
        let mut child = Command::new("true").spawn().unwrap();
        let process = Process {
            pid: child.id(),
            start: 0,
        };
        child.wait().unwrap();
        process
    }

    #[test]
    fn a_lease_ends_when_its_job_exits() {
        let tmp = TempDir::new().unwrap();
        let me = Process::current();
        let path = written(&tmp, &lease(Some(me), None));

        assert_eq!(ending(&path, me, Some(me), &mut None), None);
        assert_eq!(
            ending(&path, me, Some(exited()), &mut None),
            Some(Cause::JobExited)
        );
    }

    #[test]
    fn a_lease_ends_at_the_expiry_its_file_gives() {
        let tmp = TempDir::new().unwrap();
        let me = Process::current();
        let renewed = written(&tmp, &lease(Some(me), Some(now() + 60.0)));
        let mut stale = Some(now() - 1.0);
        assert_eq!(
            ending(&renewed, me, None, &mut stale),
            None,
            "the file wins"
        );

        let expired = written(&tmp, &lease(Some(me), Some(now() - 1.0)));
        assert_eq!(
            ending(&expired, me, None, &mut Some(now() + 60.0)),
            Some(Cause::Expired)
        );
    }

    #[test]
    fn an_unreadable_record_keeps_the_last_expiry_seen() {
        let tmp = TempDir::new().unwrap();
        let me = Process::current();
        let path = tmp.path().join("GPU-1.lock");
        fs::write(&path, "{\"user\": \"tes").unwrap();

        assert_eq!(ending(&path, me, None, &mut Some(now() + 60.0)), None);
        assert_eq!(
            ending(&path, me, None, &mut Some(now() - 1.0)),
            Some(Cause::Expired)
        );
        assert_eq!(ending(&path, me, None, &mut None), None);
    }

    #[test]
    fn a_lease_ends_when_its_file_names_another_holder() {
        let tmp = TempDir::new().unwrap();
        let me = Process::current();
        let other = Process {
            start: me.start + 1,
            ..me
        };
        let starting = written(&tmp, &lease(None, None));
        assert_eq!(ending(&starting, me, None, &mut None), None);

        let taken = written(&tmp, &lease(Some(other), None));
        assert_eq!(ending(&taken, me, None, &mut None), Some(Cause::Replaced));
    }
}
