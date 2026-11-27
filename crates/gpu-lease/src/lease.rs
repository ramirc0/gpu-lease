//! The lease directory that every user on a machine shares.
//!
//! Each GPU has a lock file there, named by its UUID. A lease is an exclusive
//! `flock` on that file, and the file records who holds it. The kernel drops
//! the lock when its last holder exits, so a crash never leaves a stale lease.
//! A lock on `.lock` serializes every check-and-claim. The directory also
//! holds the shared `policy.json` and an `audit.log` of changes to it.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, Permissions, TryLockError};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{FileExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::gpu::Gpu;
use crate::policy::Policy;
use crate::process::Process;

/// Who holds a lease, for what, and until when. Every lock file of the lease
/// holds a copy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lease {
    pub user: String,
    pub uid: u32,
    pub host: String,
    /// The process that keeps the locks. It is `None` while the lease starts.
    pub holder: Option<Process>,
    /// The process whose exit ends the lease, if any.
    pub job: Option<Process>,
    pub note: Option<String>,
    pub cmd: Option<String>,
    pub acquired_at: f64,
    pub expires_at: Option<f64>,
    /// The claim this lease took the GPU from, if it overrode one.
    #[serde(default)]
    pub overrode: Option<Override>,
}

/// A claim that a lease overrode with `--ignore-claims`, and why.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Override {
    pub owner: String,
    pub reason: String,
}

/// What a GPU is doing. A lease whose record cannot be read is
/// `Leased(None)`. `Claimed` names the user who claimed a GPU that is
/// otherwise free.
#[derive(Debug, PartialEq)]
pub enum GpuState {
    Leased(Option<Lease>),
    Reserved(String),
    Busy(Vec<u32>),
    Claimed(String),
    Free,
}

/// What each GPU is doing, by GPU index.
pub type State = BTreeMap<u32, GpuState>;

/// How many GPUs a claim asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Want {
    Exactly(usize),
    UpTo(usize),
    All,
}

/// The lease directory of one machine.
pub struct LeaseDir {
    path: PathBuf,
}

/// The directory's lock, held until this drops. Methods that read or take
/// GPU locks require it, so a check never races a claim.
pub struct DirLock {
    _file: File,
}

/// One GPU's lock, held by this process. Dropping it closes this process's
/// copy; a holder that inherited the lock keeps the GPU.
pub struct Locked {
    pub index: u32,
    file: File,
    path: PathBuf,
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
        .filter(|(_, gpu)| **gpu == GpuState::Free)
        .map(|(idx, _)| *idx)
        .collect()
}

/// The lease recorded in the lock file at `path`, or `None` when the file is
/// missing or does not hold a whole record.
pub fn read(path: &Path) -> Option<Lease> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

fn at(path: &Path) -> impl FnOnce(io::Error) -> io::Error {
    move |e| io::Error::new(e.kind(), format!("{}: {e}", path.display()))
}

/// Open a file of the lease directory for reading and writing. A missing file
/// is created readable and writable by everyone, so the directory's own mode
/// decides who takes part. An existing file is opened without O_CREAT, which
/// `fs.protected_regular` refuses on other users' files in sticky
/// directories.
fn open_shared(path: &Path) -> io::Result<File> {
    let open = || OpenOptions::new().read(true).write(true).open(path);
    match open() {
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        result => return result.map_err(at(path)),
    }
    match OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)
    {
        Ok(file) => {
            file.set_permissions(Permissions::from_mode(0o666))
                .map_err(at(path))?;
            Ok(file)
        }
        Err(e) if e.kind() == ErrorKind::AlreadyExists => open().map_err(at(path)),
        Err(e) => Err(at(path)(e)),
    }
}

fn write_lease(file: &File, lease: &Lease) -> io::Result<()> {
    let text = serde_json::to_string_pretty(lease)?;
    file.set_len(0)?;
    file.write_all_at(text.as_bytes(), 0)
}

impl LeaseDir {
    /// The lease directory at `path`. A missing one is created
    /// world-writable and sticky, like /tmp.
    ///
    /// # Errors
    ///
    /// Fails when a missing directory cannot be created.
    pub fn open(path: PathBuf) -> io::Result<LeaseDir> {
        if !path.exists() {
            fs::create_dir_all(&path).map_err(at(&path))?;
            fs::set_permissions(&path, Permissions::from_mode(0o1777)).map_err(at(&path))?;
        }
        Ok(LeaseDir { path })
    }

    /// Where the directory is.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Take the directory's lock, waiting while another caller holds it.
    ///
    /// # Errors
    ///
    /// Fails when the lock file cannot be opened or locked, for example
    /// because the directory is not writable.
    pub fn lock(&self) -> io::Result<DirLock> {
        let path = self.path.join(".lock");
        let file = open_shared(&path)?;
        file.lock().map_err(at(&path))?;
        Ok(DirLock { _file: file })
    }

    fn lock_path(&self, gpu: &Gpu) -> PathBuf {
        self.path.join(format!("{}.lock", gpu.uuid))
    }

    /// Whether a process holds `gpu`'s lock.
    ///
    /// # Errors
    ///
    /// Fails when the lock file exists but cannot be opened or tested.
    pub fn is_leased(&self, _lock: &DirLock, gpu: &Gpu) -> io::Result<bool> {
        let path = self.lock_path(gpu);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(at(&path)(e)),
        };
        match file.try_lock_shared() {
            Ok(()) => Ok(false),
            Err(TryLockError::WouldBlock) => Ok(true),
            Err(TryLockError::Error(e)) => Err(at(&path)(e)),
        }
    }

    /// The lease recorded for `gpu`. It is stale when no process holds the
    /// GPU's lock.
    pub fn lease(&self, gpu: &Gpu) -> Option<Lease> {
        read(&self.lock_path(gpu))
    }

    /// What each GPU in `gpus` is doing, as `user` sees it. A lease outranks
    /// a reservation, a reservation outranks compute processes, and those
    /// outrank another user's claim.
    ///
    /// # Errors
    ///
    /// Fails when a lock file cannot be tested.
    pub fn state(
        &self,
        lock: &DirLock,
        gpus: &[Gpu],
        policy: &Policy,
        user: &str,
    ) -> io::Result<State> {
        let mut state = State::new();
        for gpu in gpus {
            let claim = policy.claims.get(&gpu.index).filter(|owner| *owner != user);
            let doing = if self.is_leased(lock, gpu)? {
                GpuState::Leased(self.lease(gpu))
            } else if let Some(note) = policy.reserved.get(&gpu.index) {
                GpuState::Reserved(note.clone())
            } else if !gpu.processes.is_empty() {
                GpuState::Busy(gpu.processes.clone())
            } else if let Some(owner) = claim {
                GpuState::Claimed(owner.clone())
            } else {
                GpuState::Free
            };
            state.insert(gpu.index, doing);
        }
        Ok(state)
    }

    /// The policy in this directory, or the default when it has none.
    ///
    /// # Errors
    ///
    /// Fails when the policy file cannot be read or parsed.
    pub fn policy(&self, _lock: &DirLock) -> io::Result<Policy> {
        let path = self.path.join("policy.json");
        match fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| {
                io::Error::new(ErrorKind::InvalidData, format!("{}: {e}", path.display()))
            }),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Policy::default()),
            Err(e) => Err(at(&path)(e)),
        }
    }

    /// Replace the policy in this directory.
    ///
    /// # Errors
    ///
    /// Fails when the policy file cannot be written.
    pub fn set_policy(&self, _lock: &DirLock, policy: &Policy) -> io::Result<()> {
        let path = self.path.join("policy.json");
        let text = serde_json::to_string_pretty(policy)? + "\n";
        let file = open_shared(&path)?;
        file.set_len(0).map_err(at(&path))?;
        file.write_all_at(text.as_bytes(), 0).map_err(at(&path))
    }

    /// Append `entry` to the audit log, after the time and `user`.
    ///
    /// # Errors
    ///
    /// Fails when the audit log cannot be written.
    pub fn audit(&self, _lock: &DirLock, user: &str, entry: &str) -> io::Result<()> {
        let path = self.path.join("audit.log");
        let file = open_shared(&path)?;
        let time = jiff::Timestamp::from_second(now() as i64).unwrap_or_default();
        let line = format!("{time} {user} {entry}\n");
        let end = file.metadata().map_err(at(&path))?.len();
        file.write_all_at(line.as_bytes(), end).map_err(at(&path))
    }

    /// Lock the first unleased GPUs among `candidates`, in order, as many as
    /// `want` asks for. Returns `None`, holding nothing, when too few are
    /// unleased.
    ///
    /// # Errors
    ///
    /// Fails when a lock file cannot be opened or locked.
    pub fn claim(
        &self,
        _lock: &DirLock,
        candidates: &[&Gpu],
        want: Want,
    ) -> io::Result<Option<Vec<Locked>>> {
        let limit = match want {
            Want::Exactly(n) | Want::UpTo(n) => n,
            Want::All => usize::MAX,
        };
        let mut claim = Vec::new();
        for gpu in candidates {
            if claim.len() == limit {
                break;
            }
            let path = self.lock_path(gpu);
            let file = open_shared(&path)?;
            match file.try_lock() {
                Ok(()) => claim.push(Locked {
                    index: gpu.index,
                    file,
                    path,
                }),
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(e)) => return Err(at(&path)(e)),
            }
        }
        let enough = match want {
            Want::Exactly(n) => claim.len() == n,
            Want::UpTo(_) | Want::All => !claim.is_empty(),
        };
        Ok(enough.then_some(claim))
    }

    /// Replace the lease recorded for `gpu`.
    ///
    /// # Errors
    ///
    /// Fails when the lock file cannot be written.
    pub fn rewrite(&self, _lock: &DirLock, gpu: &Gpu, lease: &Lease) -> io::Result<()> {
        let path = self.lock_path(gpu);
        write_lease(&open_shared(&path)?, lease).map_err(at(&path))
    }

    /// Wait up to `timeout` for `gpu`'s lock to be let go. Returns whether it
    /// was.
    ///
    /// # Errors
    ///
    /// Fails when the lock file cannot be tested.
    pub fn wait_free(&self, lock: &DirLock, gpu: &Gpu, timeout: Duration) -> io::Result<bool> {
        let start = Instant::now();
        while self.is_leased(lock, gpu)? {
            if start.elapsed() > timeout {
                return Ok(false);
            }
            thread::sleep(Duration::from_millis(50));
        }
        Ok(true)
    }
}

impl Locked {
    /// This process's handle on the lock.
    pub fn file(&self) -> &File {
        &self.file
    }

    /// The lock file, where the GPU's holder rereads its lease.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Record `lease` in the lock file.
    ///
    /// # Errors
    ///
    /// Fails when the lock file cannot be written.
    pub fn record(&self, lease: &Lease) -> io::Result<()> {
        write_lease(&self.file, lease).map_err(at(&self.path))
    }
}

#[cfg(test)]
mod tests;
