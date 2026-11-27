//! Lease files and the lock that serializes every check-and-claim on them.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use nix::errno::Errno;
use nix::sys::signal::kill;
use nix::unistd::Pid;
use serde::{Deserialize, Serialize};

/// The compute PIDs on each GPU, by GPU index.
pub type Gpus = BTreeMap<u32, Vec<u32>>;

/// What each GPU is doing, by GPU index.
pub type State = BTreeMap<u32, GpuState>;

/// One lease file. The layout matches the Python `gpu-lease`, so both tools
/// can share a lease directory.
#[derive(Debug, Serialize, Deserialize)]
pub struct Lease {
    pub user: String,
    pub host: Option<String>,
    pub pid: Option<u32>,
    pub acquired_at: f64,
    pub expires_at: Option<f64>,
    pub note: Option<String>,
    pub cmd: Option<String>,
    #[serde(default)]
    pub gpu: u32,
}

/// What a new lease binds to, and why it was taken.
pub struct Terms {
    pub pid: Option<u32>,
    pub expires_at: Option<f64>,
    pub note: Option<String>,
    pub cmd: Option<String>,
}

#[derive(Debug)]
pub enum GpuState {
    Reserved,
    Leased(Lease),
    Busy(Vec<u32>),
    Free,
}

/// How many GPUs a claim asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Want {
    Exactly(usize),
    UpTo(usize),
    All,
}

#[derive(Debug)]
pub enum ClaimError {
    /// Too few GPUs were free. Nothing was claimed. `wanted` is `None` when
    /// any number would have done.
    Shortfall {
        wanted: Option<usize>,
        state: State,
    },
    Io(io::Error),
}

impl From<io::Error> for ClaimError {
    fn from(e: io::Error) -> Self {
        ClaimError::Io(e)
    }
}

/// Which leases a release targets.
pub enum Which {
    All,
    Gpus(Vec<u32>),
}

/// What a release did to one GPU's lease.
#[derive(Debug, PartialEq)]
pub enum Outcome {
    Released,
    NoLease,
    OtherUser(String),
    OtherHost(String),
    RunningJob { pid: u32, note: Option<String> },
}

/// The lease directory of one machine, as seen by one user.
#[derive(Clone)]
pub struct Leases {
    pub dir: PathBuf,
    /// The old directory that every machine shared. Leases of this machine
    /// left there move into `dir`.
    pub old_dir: Option<PathBuf>,
    pub host: String,
    pub user: String,
}

/// Seconds since the Unix epoch.
pub fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

/// The indices of the free GPUs.
pub fn free(state: &State) -> Vec<u32> {
    state
        .iter()
        .filter(|(_, gpu)| matches!(gpu, GpuState::Free))
        .map(|(idx, _)| *idx)
        .collect()
}

fn alive(pid: u32) -> bool {
    i32::try_from(pid).is_ok_and(|pid| kill(Pid::from_raw(pid), None) != Err(Errno::ESRCH))
}

/// A lease binds while its process lives and it has not expired.
fn live(lease: &Lease) -> bool {
    lease.pid.is_none_or(alive) && lease.expires_at.is_none_or(|t| now() <= t)
}

fn at(path: &Path) -> impl FnOnce(io::Error) -> io::Error {
    move |e| io::Error::new(e.kind(), format!("{}: {e}", path.display()))
}

/// Names of the lease files in `dir`, or none if it does not exist.
fn lease_files(dir: &Path) -> io::Result<Vec<String>> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(at(dir)(e)),
    };
    let mut names = Vec::new();
    for entry in entries {
        if let Ok(name) = entry.map_err(at(dir))?.file_name().into_string()
            && name.starts_with("gpu")
            && name.ends_with(".json")
        {
            names.push(name);
        }
    }
    Ok(names)
}

/// The lease at `path`, or `None` when it is missing or unparseable.
fn read(path: &Path) -> io::Result<Option<Lease>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(serde_json::from_str(&text).ok()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(path)(e)),
    }
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(at(path)(e)),
        _ => Ok(()),
    }
}

/// Take the exclusive lock in `dir`. It is held until the file drops.
fn lock(dir: &Path) -> io::Result<File> {
    fs::create_dir_all(dir).map_err(at(dir))?;
    let path = dir.join(".lock");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o644)
        .open(&path)
        .map_err(at(&path))?;
    file.lock().map_err(at(&path))?;
    Ok(file)
}

impl Leases {
    fn path(&self, idx: u32) -> PathBuf {
        self.dir.join(format!("gpu{idx}.json"))
    }

    /// The lease on GPU `idx`, if any.
    ///
    /// # Errors
    ///
    /// Fails when the lease file exists but cannot be read.
    pub fn lease(&self, idx: u32) -> io::Result<Option<Lease>> {
        read(&self.path(idx))
    }

    /// A lease written on another machine, whose PID means nothing here.
    pub fn is_foreign(&self, lease: &Lease) -> bool {
        lease.host.as_ref().is_some_and(|host| *host != self.host)
    }

    /// Move this machine's leases out of the old shared directory.
    ///
    /// Holds the old lock so it cannot race an old copy of the tool. A hard
    /// link never overwrites, so a lease already in `dir` wins. Leases from
    /// other machines are left for those machines to move.
    fn migrate(&self) -> io::Result<()> {
        let Some(old_dir) = &self.old_dir else {
            return Ok(());
        };
        if lease_files(old_dir)?.is_empty() {
            return Ok(());
        }

        fs::create_dir_all(&self.dir).map_err(at(&self.dir))?;
        let _lock = lock(old_dir)?;
        for name in lease_files(old_dir)? {
            let src = old_dir.join(&name);
            match read(&src)? {
                Some(lease) if !self.is_foreign(&lease) => {}
                _ => continue,
            }
            match fs::hard_link(&src, self.dir.join(&name)) {
                Ok(()) => remove_if_present(&src)?,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => return Err(at(&src)(e)),
            }
        }
        Ok(())
    }

    /// Delete every lease of this machine whose process is gone or whose
    /// expiry has passed.
    fn reap(&self) -> io::Result<()> {
        self.migrate()?;
        for name in lease_files(&self.dir)? {
            let path = self.dir.join(name);
            match read(&path)? {
                Some(lease) if self.is_foreign(&lease) || live(&lease) => {}
                _ => remove_if_present(&path)?,
            }
        }
        Ok(())
    }

    /// Per-GPU state after reaping. The caller must hold the lock: a claim
    /// creates its lease file empty and then writes it, and a reap that reads
    /// it in between deletes it as dead.
    fn state_locked(&self, gpus: &Gpus, reserved: &HashSet<u32>) -> io::Result<State> {
        self.reap()?;
        let mut state = State::new();
        for (&idx, pids) in gpus {
            let gpu = if reserved.contains(&idx) {
                GpuState::Reserved
            } else if let Some(lease) = self.lease(idx)? {
                GpuState::Leased(lease)
            } else if !pids.is_empty() {
                GpuState::Busy(pids.clone())
            } else {
                GpuState::Free
            };
            state.insert(idx, gpu);
        }
        Ok(state)
    }

    /// Reap dead leases, then report what each GPU in `gpus` is doing.
    ///
    /// # Errors
    ///
    /// Fails when the lease directory cannot be locked, read or cleaned.
    pub fn state(&self, gpus: &Gpus, reserved: &HashSet<u32>) -> io::Result<State> {
        let _lock = lock(&self.dir)?;
        self.state_locked(gpus, reserved)
    }

    /// Claim free GPUs for `terms`, all or nothing, and return their indices.
    ///
    /// # Errors
    ///
    /// Returns [`ClaimError::Shortfall`] when too few GPUs are free, and
    /// [`ClaimError::Io`] when the lease directory fails. Either way no lease
    /// is left behind.
    pub fn claim(
        &self,
        gpus: &Gpus,
        reserved: &HashSet<u32>,
        want: Want,
        terms: &Terms,
    ) -> Result<Vec<u32>, ClaimError> {
        let _lock = lock(&self.dir)?;
        let state = self.state_locked(gpus, reserved)?;
        let free = free(&state);
        let count = match want {
            Want::Exactly(n) => n,
            Want::UpTo(n) => n.min(free.len()),
            Want::All => free.len(),
        };
        if count == 0 || free.len() < count {
            let wanted = matches!(want, Want::Exactly(_)).then_some(count);
            return Err(ClaimError::Shortfall { wanted, state });
        }

        let chosen = &free[..count];
        let acquired_at = now();
        for (i, &idx) in chosen.iter().enumerate() {
            let lease = Lease {
                user: self.user.clone(),
                host: Some(self.host.clone()),
                pid: terms.pid,
                acquired_at,
                expires_at: terms.expires_at,
                note: terms.note.clone(),
                cmd: terms.cmd.clone(),
                gpu: idx,
            };
            if let Err(e) = self.write(idx, &lease) {
                self.remove(&chosen[..i])?;
                return Err(e.into());
            }
        }
        Ok(chosen.to_vec())
    }

    fn write(&self, idx: u32, lease: &Lease) -> io::Result<()> {
        let path = self.path(idx);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .open(&path)
            .map_err(at(&path))?;
        file.write_all(serde_json::to_string_pretty(lease)?.as_bytes())
            .map_err(at(&path))
    }

    /// Delete the leases on `gpus` whatever holds them.
    ///
    /// # Errors
    ///
    /// Fails when a lease file exists but cannot be deleted.
    pub fn remove(&self, gpus: &[u32]) -> io::Result<()> {
        gpus.iter()
            .try_for_each(|&idx| remove_if_present(&self.path(idx)))
    }

    /// Release this user's leases on this machine.
    ///
    /// A named GPU is freed whatever process holds it. [`Which::All`] spares a
    /// lease whose process is alive and outside `lineage`, so one session
    /// cannot drop another session's running job.
    ///
    /// # Errors
    ///
    /// Fails when the lease directory cannot be locked, read or changed.
    pub fn release(&self, which: Which, lineage: &HashSet<u32>) -> io::Result<Vec<(u32, Outcome)>> {
        let _lock = lock(&self.dir)?;
        self.reap()?;

        let all = matches!(which, Which::All);
        let mut targets = match which {
            Which::All => lease_files(&self.dir)?
                .iter()
                .filter_map(|name| {
                    name.strip_prefix("gpu")?
                        .strip_suffix(".json")?
                        .parse()
                        .ok()
                })
                .collect(),
            Which::Gpus(gpus) => gpus,
        };
        targets.sort_unstable();

        let mut outcomes = Vec::new();
        for idx in targets {
            let outcome = match self.lease(idx)? {
                None => Outcome::NoLease,
                Some(lease) if lease.user != self.user => Outcome::OtherUser(lease.user),
                Some(lease) if self.is_foreign(&lease) => {
                    Outcome::OtherHost(lease.host.unwrap_or_default())
                }
                Some(Lease {
                    pid: Some(pid),
                    note,
                    ..
                }) if all && !lineage.contains(&pid) && alive(pid) => {
                    Outcome::RunningJob { pid, note }
                }
                Some(_) => {
                    fs::remove_file(self.path(idx)).map_err(at(&self.path(idx)))?;
                    Outcome::Released
                }
            };
            outcomes.push((idx, outcome));
        }
        Ok(outcomes)
    }
}

#[cfg(test)]
mod tests;
