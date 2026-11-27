//! The lease directory that every user on a machine shares.
//!
//! Each GPU has a lock file there, named by its UUID. A lease is an exclusive
//! `flock` on that file, and the file records who holds it. The kernel drops
//! the lock when its last holder exits, so a crash never leaves a stale lease.
//! A lock on `.lock` serializes every check-and-claim. The directory also
//! holds the shared `policy.json` and an `audit.log` of changes to it.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions, Permissions, TryLockError};
use std::io::{self, ErrorKind, Read};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nix::libc::O_NOFOLLOW;
use nix::unistd::{AccessFlags, Gid, Group, access};
use serde::{Deserialize, Serialize};

use crate::gpu::Gpu;
use crate::policy::{Override, Policy};
use crate::process::{Process, user_name};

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
    /// Policy that this lease set aside to take its GPU.
    #[serde(default)]
    pub overrides: Vec<Override>,
}

/// What a GPU is doing. A lease whose record cannot be read is
/// `Leased(None)`. `Claimed` names the user who claimed a GPU that is
/// otherwise free. `Unusable` holds why this user cannot open the GPU's lock
/// file, and who can fix it.
#[derive(Debug, PartialEq)]
pub enum GpuState {
    Leased(Option<Lease>),
    Reserved(String),
    Busy(Vec<u32>),
    Claimed(String),
    Unusable(String),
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
    pub uuid: String,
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
    let mut text = String::new();
    open_read(path).ok()??.read_to_string(&mut text).ok()?;
    serde_json::from_str(&text).ok()
}

/// Put `path` in front of an error. A refusal also says who can let every
/// user use the file.
fn at(path: &Path) -> impl FnOnce(io::Error) -> io::Error {
    move |e| {
        let fix = match fs::symlink_metadata(path) {
            Ok(meta) if e.kind() == ErrorKind::PermissionDenied => format!(
                "; {} or root can open it to everyone with `chmod 666 {}`",
                user_name(meta.uid()),
                path.display()
            ),
            _ => String::new(),
        };
        io::Error::new(e.kind(), format!("{}: {e}{fix}", path.display()))
    }
}

/// Open `file` up to every user if it lacks `rw-rw-rw-`, as a file does when
/// its creator was killed between making it and opening it up. Only its owner
/// or root may change it, so a refusal is ignored.
fn share(file: &File) {
    if file
        .metadata()
        .is_ok_and(|meta| meta.mode() & 0o666 != 0o666)
    {
        let _ = file.set_permissions(Permissions::from_mode(0o666));
    }
}

/// Open a file of the lease directory for reading, or `None` when it is
/// missing.
///
/// Files of the lease directory never follow a symbolic link: the directory is
/// world-writable, so a planted link could otherwise make another user's
/// `gpu-lease` change the file it points to.
fn open_read(path: &Path) -> io::Result<Option<File>> {
    match OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
    {
        Ok(file) => {
            share(&file);
            Ok(Some(file))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(path)(e)),
    }
}

/// Open a file of the lease directory for reading and writing. A missing file
/// is created readable and writable by everyone, so the directory's own mode
/// decides who takes part. An existing file is opened without O_CREAT, which
/// `fs.protected_regular` refuses on other users' files in sticky
/// directories. Like [`open_read`], it never follows a symbolic link.
fn open_shared(path: &Path) -> io::Result<File> {
    let open = |create: bool| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(create)
            .custom_flags(O_NOFOLLOW)
            .open(path)
    };
    let file = match open(false) {
        Err(e) if e.kind() == ErrorKind::NotFound => match open(true) {
            Err(e) if e.kind() == ErrorKind::AlreadyExists => open(false),
            created => created,
        },
        opened => opened,
    }
    .map_err(at(path))?;
    share(&file);
    Ok(file)
}

/// The policy in `path`, or `None` when the file is missing.
fn read_policy(path: &Path) -> io::Result<Option<Policy>> {
    let Some(mut file) = open_read(path)? else {
        return Ok(None);
    };
    let mut text = String::new();
    file.read_to_string(&mut text).map_err(at(path))?;
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("{}: {e}", path.display())))
}

/// Replace the contents of the shared file at `path` with `value` as JSON.
fn write_json(path: &Path, value: &impl Serialize) -> io::Result<()> {
    let text = serde_json::to_string_pretty(value)? + "\n";
    let file = open_shared(path)?;
    file.set_len(0).map_err(at(path))?;
    file.write_all_at(text.as_bytes(), 0).map_err(at(path))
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
    /// Fails when a missing directory cannot be created, or when this user
    /// cannot write to it. The error says who can fix it.
    pub fn open(path: PathBuf) -> io::Result<LeaseDir> {
        let shown = path.display();
        if !path.exists() {
            fs::create_dir_all(&path).map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!(
                        "{shown}: cannot create it ({e}); an admin can create it with \
                         `install -d -m 1777 {shown}`"
                    ),
                )
            })?;
            fs::set_permissions(&path, Permissions::from_mode(0o1777)).map_err(at(&path))?;
        }
        if let Err(errno) = access(&path, AccessFlags::W_OK | AccessFlags::X_OK) {
            let meta = fs::metadata(&path).map_err(at(&path))?;
            let group = Group::from_gid(Gid::from_raw(meta.gid()))
                .ok()
                .flatten()
                .map_or_else(|| meta.gid().to_string(), |group| group.name);
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                format!(
                    "{shown}: you cannot write to it ({errno}). It has mode {:o} and belongs to \
                     {} in group {group}. Its owner or root can open it to everyone with \
                     `chmod 1777 {shown}`, or an admin can add you to {group}.",
                    meta.mode() & 0o7777,
                    user_name(meta.uid()),
                ),
            ));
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
        let Some(file) = open_read(&path)? else {
            return Ok(false);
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
    /// outrank another user's claim. A GPU whose lock file cannot be tested is
    /// `Unusable`, so one bad file never stops the whole command.
    pub fn state(&self, lock: &DirLock, gpus: &[Gpu], policy: &Policy, user: &str) -> State {
        let mut state = State::new();
        for gpu in gpus {
            if let Some(problem) = &gpu.problem {
                state.insert(gpu.index, GpuState::Unusable(problem.clone()));
                continue;
            }
            let claim = policy.claims.get(&gpu.uuid).filter(|owner| *owner != user);
            let leased = match self.is_leased(lock, gpu) {
                Ok(leased) => leased,
                Err(e) => {
                    state.insert(gpu.index, GpuState::Unusable(e.to_string()));
                    continue;
                }
            };
            let doing = if leased {
                GpuState::Leased(self.lease(gpu))
            } else if let Some(note) = policy.reserved.get(&gpu.uuid) {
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
        state
    }

    /// The policy in this directory, or the default when it has none. When
    /// `policy.json` was cut short, as by a writer that was killed, this reads
    /// `policy.json.bak` instead, which holds the policy before that change.
    ///
    /// # Errors
    ///
    /// Fails when neither file holds a whole policy.
    pub fn policy(&self, _lock: &DirLock) -> io::Result<Policy> {
        match read_policy(&self.path.join("policy.json")) {
            Ok(policy) => Ok(policy.unwrap_or_default()),
            Err(e) => match read_policy(&self.path.join("policy.json.bak")) {
                Ok(Some(policy)) => Ok(policy),
                _ => Err(e),
            },
        }
    }

    /// Replace the policy in this directory. The policy it replaces goes to
    /// `policy.json.bak` first, so one whole copy survives a write cut short.
    ///
    /// # Errors
    ///
    /// Fails when the current policy cannot be read or a file cannot be
    /// written.
    pub fn set_policy(&self, lock: &DirLock, policy: &Policy) -> io::Result<()> {
        let current = self.policy(lock)?;
        write_json(&self.path.join("policy.json.bak"), &current)?;
        write_json(&self.path.join("policy.json"), policy)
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
    /// unleased. A GPU whose lock file cannot be opened or locked is skipped.
    pub fn claim(&self, _lock: &DirLock, candidates: &[&Gpu], want: Want) -> Option<Vec<Locked>> {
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
            let Ok(file) = open_shared(&path) else {
                continue;
            };
            if file.try_lock().is_ok() {
                claim.push(Locked {
                    index: gpu.index,
                    uuid: gpu.uuid.clone(),
                    file,
                    path,
                });
            }
        }
        let enough = match want {
            Want::Exactly(n) => claim.len() == n,
            Want::UpTo(_) | Want::All => !claim.is_empty(),
        };
        enough.then_some(claim)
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
