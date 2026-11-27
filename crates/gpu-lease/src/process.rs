//! Processes named by PID and start time, so a reused PID never passes for a
//! process that has exited.

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::str::FromStr;

use nix::unistd::{Uid, User};
use serde::{Deserialize, Serialize};

/// A process, told apart from later processes that reuse its PID by its start
/// time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Process {
    pub pid: u32,
    /// Clock ticks from boot to the start of the process, from
    /// `/proc/<pid>/stat`.
    pub start: u64,
}

/// The fields of `/proc/<pid>/stat` after the command name, which may itself
/// hold spaces and parentheses.
fn stat_fields(pid: u32) -> Option<Vec<String>> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_, rest) = stat.rsplit_once(')')?;
    Some(rest.split_whitespace().map(String::from).collect())
}

impl Process {
    /// The running process with this PID, or `None` if there is none or it
    /// has exited and awaits reaping.
    pub fn of(pid: u32) -> Option<Process> {
        let fields = stat_fields(pid)?;
        if fields.first()? == "Z" {
            return None;
        }
        let start = fields.get(19)?.parse().ok()?;
        Some(Process { pid, start })
    }

    /// This process.
    ///
    /// # Panics
    ///
    /// Panics if `/proc` does not describe this process, which happens only
    /// when `/proc` is not mounted.
    pub fn current() -> Process {
        Process::of(std::process::id()).expect("/proc describes this process")
    }

    /// Whether this process still runs. A new process with the same PID does
    /// not count.
    pub fn is_alive(&self) -> bool {
        Process::of(self.pid) == Some(*self)
    }
}

impl fmt::Display for Process {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.pid, self.start)
    }
}

impl FromStr for Process {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let bad = || format!("expected PID:START, got {s:?}");
        let (pid, start) = s.split_once(':').ok_or_else(bad)?;
        Ok(Process {
            pid: pid.parse().map_err(|_| bad())?,
            start: start.parse().map_err(|_| bad())?,
        })
    }
}

/// The name of the user with `uid`, or the number when it has no name.
pub fn user_name(uid: u32) -> String {
    User::from_uid(Uid::from_raw(uid))
        .ok()
        .flatten()
        .map_or_else(|| uid.to_string(), |user| user.name)
}

/// The name of the user who runs process `pid`, or `None` when this machine
/// shows no such process, as for one in another PID namespace.
pub fn owner(pid: u32) -> Option<String> {
    Some(user_name(fs::metadata(format!("/proc/{pid}")).ok()?.uid()))
}

/// The command line of process `pid`, or `None` when it cannot be read.
pub fn command(pid: u32) -> Option<String> {
    let raw = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let words: Vec<String> = raw
        .split(|&byte| byte == 0)
        .filter(|word| !word.is_empty())
        .map(|word| String::from_utf8_lossy(word).into_owned())
        .collect();
    (!words.is_empty()).then(|| words.join(" "))
}

/// This process and its ancestors, so `release --all` from inside a job still
/// frees the lease tied to that job.
pub fn lineage() -> HashSet<u32> {
    let mut pids = HashSet::new();
    let mut pid = std::process::id();
    while pid > 1 && pids.insert(pid) {
        match stat_fields(pid).and_then(|fields| fields.get(1)?.parse().ok()) {
            Some(parent) => pid = parent,
            None => break,
        }
    }
    pids
}

/// Start `program` and wait until it has replaced the forked copy of this
/// process, whose command line it shows until then.
#[cfg(test)]
pub fn spawned(program: &mut std::process::Command) -> std::process::Child {
    let me = command(std::process::id());
    let child = program.spawn().unwrap();
    for _ in 0..1000 {
        let now = command(child.id());
        if now.is_some() && now != me {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    child
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::thread;
    use std::time::Duration;

    use super::*;

    proptest::proptest! {
        #[test]
        fn any_text_parses_as_a_process_or_fails_cleanly(text in "\\PC{0,30}") {
            let _ = text.parse::<Process>();
        }
    }

    #[test]
    fn this_process_is_alive() {
        assert!(Process::current().is_alive());
    }

    #[test]
    fn an_exited_process_is_not_alive_whether_reaped_or_not() {
        let mut child = Command::new("true").spawn().unwrap();
        let process = Process::of(child.id());
        while fs::read_to_string(format!("/proc/{}/stat", child.id()))
            .is_ok_and(|stat| !stat.contains(") Z "))
        {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(Process::of(child.id()), None, "a zombie is not running");
        child.wait().unwrap();
        assert!(process.is_none_or(|p| !p.is_alive()));
    }

    #[test]
    fn a_pid_with_another_start_time_is_another_process() {
        let me = Process::current();
        let earlier = Process {
            start: me.start - 1,
            ..me
        };
        assert!(!earlier.is_alive());
    }

    #[test]
    fn a_process_reads_back_from_its_text_form() {
        let me = Process::current();
        assert_eq!(me.to_string().parse(), Ok(me));
        assert!("12".parse::<Process>().is_err());
        assert!("12:x".parse::<Process>().is_err());
    }

    #[test]
    fn owner_and_command_describe_a_running_process() {
        let mut child = spawned(Command::new("sleep").args(["5", "--"]));
        let me = User::from_uid(Uid::current()).unwrap().unwrap().name;

        let who = owner(child.id());
        let what = command(child.id());
        child.kill().unwrap();
        child.wait().unwrap();

        assert_eq!(who, Some(me));
        assert_eq!(what.as_deref(), Some("sleep 5 --"));
        assert_eq!(command(child.id()), None, "an exited process has none");
    }

    #[test]
    fn lineage_holds_this_process_and_its_parent() {
        let pids = lineage();
        assert!(pids.contains(&std::process::id()));
        assert!(pids.contains(&std::os::unix::process::parent_id()));
    }
}
