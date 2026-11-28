//! The audit log of the lease directory: one JSON object per line for every
//! lease and policy event, in a file per month such as `audit-2026-11.log`.

use std::io::{self, Write};
use std::path::Path;

use jiff::Timestamp;
use jiff::tz::TimeZone;
use nix::unistd::gethostname;
use serde::Serialize;

use crate::lease::{now, open_shared};
use crate::policy::Override;

/// Why a lease ended.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Cause {
    JobExited,
    Expired,
    /// The lock file names another holder, so the claim that started this one
    /// never finished.
    Replaced,
    Released,
}

/// What happened to one GPU. Times are local, as [`local`] writes them.
#[derive(Debug, Serialize)]
#[serde(tag = "event", rename_all = "lowercase")]
pub enum Event<'a> {
    /// A lease began. It ends with the process `job`, or at `expires`.
    Start {
        job: Option<u32>,
        expires: Option<String>,
        note: Option<&'a str>,
        cmd: Option<&'a str>,
        overrides: &'a [Override],
    },
    /// A lease ended. `by` names who released it, when someone did.
    End {
        cause: Cause,
        by: Option<&'a str>,
        held_seconds: u64,
    },
    /// `by` moved a lease's expiry to `expires`.
    Renew {
        by: &'a str,
        expires: String,
    },
    /// The GPU is kept for `owner`.
    Claim {
        owner: &'a str,
    },
    Unclaim,
    Reserve {
        note: &'a str,
    },
    Unreserve,
}

/// One line of the log. `user` owns the lease in a lease event, and made the
/// change in a policy event.
#[derive(Serialize)]
struct Entry<'a> {
    time: String,
    host: String,
    user: &'a str,
    gpu: u32,
    uuid: &'a str,
    #[serde(flatten)]
    event: &'a Event<'a>,
}

fn stamp(at: f64, format: &str) -> String {
    Timestamp::from_second(at as i64)
        .unwrap_or_default()
        .to_zoned_datetime(TimeZone::system())
        .strftime(format)
        .to_string()
}

/// `at`, in seconds since the epoch, as local time with its offset, such as
/// `2026-11-16T11:48:18-05:00`.
pub fn local(at: f64) -> String {
    stamp(at, "%Y-%m-%dT%H:%M:%S%:z")
}

/// Append `event`, about `user` and the GPU with `uuid` at index `gpu`, to
/// this month's log in the lease directory `dir`.
///
/// The line goes out in one appending write, so callers need no lock and
/// lines from processes that write together never mix.
///
/// # Errors
///
/// Fails when the log cannot be opened or written.
pub fn record(dir: &Path, user: &str, gpu: u32, uuid: &str, event: &Event) -> io::Result<()> {
    let at = now();
    let entry = Entry {
        time: local(at),
        host: gethostname()?.to_string_lossy().into_owned(),
        user,
        gpu,
        uuid,
        event,
    };
    let line = serde_json::to_string(&entry)? + "\n";
    let path = dir.join(format!("audit-{}.log", stamp(at, "%Y-%m")));
    let mut log = open_shared(&path, true)?;
    log.write_all(line.as_bytes())
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::thread;

    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    fn entries(dir: &Path) -> Vec<Value> {
        let month = stamp(now(), "%Y-%m");
        fs::read_to_string(dir.join(format!("audit-{month}.log")))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn local_time_carries_its_offset() {
        let text = local(now());
        let parsed: Timestamp = text.parse().unwrap();

        assert_eq!(text.len(), "2026-11-16T11:48:18-05:00".len(), "{text}");
        assert!((parsed.as_second() - now() as i64).abs() <= 1, "{text}");
    }

    #[test]
    fn each_event_is_one_json_line_with_who_where_and_when() {
        let tmp = TempDir::new().unwrap();
        let overrides = [Override::Claim {
            owner: "bob".into(),
            reason: "deadline".into(),
        }];
        let start = Event::Start {
            job: Some(42),
            expires: None,
            note: Some("train"),
            cmd: None,
            overrides: &overrides,
        };
        let end = Event::End {
            cause: Cause::JobExited,
            by: None,
            held_seconds: 7,
        };

        record(tmp.path(), "alice", 4, "GPU-4", &start).unwrap();
        record(tmp.path(), "alice", 4, "GPU-4", &end).unwrap();
        record(tmp.path(), "bob", 5, "GPU-5", &Event::Unclaim).unwrap();

        let log = entries(tmp.path());
        let host = gethostname().unwrap().to_string_lossy().into_owned();
        let time = log[0]["time"].as_str().unwrap();
        assert!(time.parse::<Timestamp>().is_ok(), "{time}");
        assert_eq!(log.len(), 3);
        assert_eq!(
            log[0],
            json!({"time": time, "host": host, "user": "alice", "gpu": 4, "uuid": "GPU-4",
                "event": "start", "job": 42, "expires": null, "note": "train", "cmd": null,
                "overrides": [{"kind": "claim", "owner": "bob", "reason": "deadline"}]})
        );
        assert_eq!(log[1]["event"], "end");
        assert_eq!(log[1]["cause"], "job_exited");
        assert_eq!(log[1]["held_seconds"], 7);
        assert_eq!(log[2]["event"], "unclaim");
        assert_eq!(log[2]["user"], "bob");
    }

    #[test]
    fn the_log_is_open_to_every_user() {
        let tmp = TempDir::new().unwrap();

        record(tmp.path(), "alice", 0, "GPU-0", &Event::Unreserve).unwrap();

        let log = fs::read_dir(tmp.path()).unwrap().next().unwrap().unwrap();
        assert_eq!(log.metadata().unwrap().permissions().mode() & 0o777, 0o666);
    }

    #[test]
    fn lines_written_together_stay_whole() {
        let tmp = TempDir::new().unwrap();
        let note = "x".repeat(2000);

        thread::scope(|scope| {
            for writer in 0..8 {
                let (dir, note) = (tmp.path(), &note);
                scope.spawn(move || {
                    for _ in 0..50 {
                        record(dir, "alice", writer, "GPU", &Event::Reserve { note }).unwrap();
                    }
                });
            }
        });

        let log = entries(tmp.path());
        assert_eq!(log.len(), 400);
        assert!(log.iter().all(|entry| entry["note"] == note.as_str()));
    }
}
