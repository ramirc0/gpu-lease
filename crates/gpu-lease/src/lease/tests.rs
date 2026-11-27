use std::process::Command;
use std::thread;

use serde_json::{Value, json};
use tempfile::TempDir;

use super::*;

fn leases(tmp: &TempDir) -> Leases {
    Leases {
        dir: tmp.path().join("leases"),
        old_dir: None,
        host: "here".into(),
        user: "tester".into(),
    }
}

fn idle(n: u32) -> Gpus {
    (0..n).map(|idx| (idx, Vec::new())).collect()
}

fn gpu0() -> HashSet<u32> {
    HashSet::from([0])
}

fn terms() -> Terms {
    Terms {
        pid: None,
        expires_at: Some(now() + 3600.0),
        note: Some("test".into()),
        cmd: None,
    }
}

fn plant(dir: &Path, idx: u32, lease: &Value) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join(format!("gpu{idx}.json")), lease.to_string()).unwrap();
}

fn held(user: &str, host: &str, pid: Option<u32>, expires_at: Option<f64>) -> Value {
    json!({"user": user, "host": host, "pid": pid, "acquired_at": now(),
        "expires_at": expires_at, "note": "planted", "cmd": null, "gpu": 1})
}

fn dead_pid() -> u32 {
    let mut child = Command::new("true").spawn().unwrap();
    child.wait().unwrap();
    child.id()
}

fn kinds(state: &State) -> Vec<&'static str> {
    state
        .values()
        .map(|gpu| match gpu {
            GpuState::Reserved => "reserved",
            GpuState::Leased(_) => "leased",
            GpuState::Busy(_) => "busy",
            GpuState::Free => "free",
        })
        .collect()
}

#[test]
fn state_marks_reserved_leased_busy_and_free() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    let mut gpus = idle(4);
    gpus.insert(2, vec![999]);
    plant(&leases.dir, 1, &held("tester", "here", None, None));

    let state = leases.state(&gpus, &gpu0()).unwrap();

    assert_eq!(kinds(&state), ["reserved", "leased", "busy", "free"]);
    assert!(matches!(&state[&2], GpuState::Busy(pids) if *pids == [999]));
}

#[test]
fn a_lease_outranks_a_busy_gpu_and_reserved_outranks_both() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    let gpus: Gpus = [(0, vec![5]), (1, vec![5])].into();
    plant(&leases.dir, 0, &held("tester", "here", None, None));
    plant(&leases.dir, 1, &held("tester", "here", None, None));

    let state = leases.state(&gpus, &gpu0()).unwrap();

    assert_eq!(kinds(&state), ["reserved", "leased"]);
}

#[test]
fn claim_writes_one_lease_per_gpu_in_the_python_layout() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);

    let chosen = leases
        .claim(&idle(4), &gpu0(), Want::Exactly(2), &terms())
        .unwrap();

    assert_eq!(chosen, [1, 2]);
    let text = fs::read_to_string(leases.dir.join("gpu2.json")).unwrap();
    let lease: Value = serde_json::from_str(&text).unwrap();
    let mut keys: Vec<&str> = lease
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "acquired_at",
            "cmd",
            "expires_at",
            "gpu",
            "host",
            "note",
            "pid",
            "user"
        ]
    );
    assert_eq!(lease["gpu"], 2);
    assert_eq!(lease["host"], "here");
    assert_eq!(lease["user"], "tester");
    assert!(lease["pid"].is_null() && lease["cmd"].is_null());
    assert!(leases.lease(3).unwrap().is_none());
}

#[test]
fn claim_is_all_or_nothing() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);

    let err = leases
        .claim(&idle(3), &gpu0(), Want::Exactly(3), &terms())
        .unwrap_err();

    assert!(
        matches!(err, ClaimError::Shortfall { wanted: Some(3), ref state } if free(state) == [1, 2])
    );
    assert!(lease_files(&leases.dir).unwrap().is_empty());
}

#[test]
fn up_to_takes_what_is_free_and_refuses_when_none_is() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);

    let chosen = leases
        .claim(&idle(3), &gpu0(), Want::UpTo(5), &terms())
        .unwrap();
    let err = leases
        .claim(&idle(3), &gpu0(), Want::UpTo(1), &terms())
        .unwrap_err();

    assert_eq!(chosen, [1, 2]);
    assert!(matches!(err, ClaimError::Shortfall { wanted: None, .. }));
}

#[test]
fn all_takes_every_free_gpu_and_reserved_only_when_allowed() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);

    let first = leases
        .claim(&idle(3), &gpu0(), Want::All, &terms())
        .unwrap();
    let second = leases
        .claim(&idle(3), &HashSet::new(), Want::All, &terms())
        .unwrap();

    assert_eq!(first, [1, 2]);
    assert_eq!(second, [0]);
}

#[test]
fn concurrent_claims_never_share_a_gpu() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    let gpus = idle(8);

    let mut claimed: Vec<u32> = thread::scope(|s| {
        let callers: Vec<_> = (0..7)
            .map(|_| {
                let leases = leases.clone();
                let gpus = &gpus;
                s.spawn(move || {
                    leases
                        .claim(gpus, &gpu0(), Want::Exactly(1), &terms())
                        .unwrap()
                })
            })
            .collect();
        callers
            .into_iter()
            .flat_map(|c| c.join().unwrap())
            .collect()
    });
    claimed.sort_unstable();

    assert_eq!(claimed, [1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn dead_expired_and_garbled_leases_are_reaped() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    plant(
        &leases.dir,
        1,
        &held("tester", "here", Some(dead_pid()), None),
    );
    plant(&leases.dir, 2, &held("tester", "here", None, Some(1.0)));
    fs::write(leases.dir.join("gpu3.json"), "").unwrap();

    let state = leases.state(&idle(4), &gpu0()).unwrap();

    assert_eq!(free(&state), [1, 2, 3]);
    assert!(lease_files(&leases.dir).unwrap().is_empty());
}

#[test]
fn a_lease_with_a_live_pid_and_no_expiry_holds() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    plant(
        &leases.dir,
        1,
        &held("tester", "here", Some(std::process::id()), None),
    );

    let state = leases.state(&idle(2), &gpu0()).unwrap();

    assert_eq!(kinds(&state), ["reserved", "leased"]);
}

#[test]
fn foreign_leases_are_neither_reaped_nor_released() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    plant(
        &leases.dir,
        1,
        &held("tester", "elsewhere", Some(dead_pid()), Some(1.0)),
    );

    let state = leases.state(&idle(2), &gpu0()).unwrap();
    let outcomes = leases
        .release(Which::Gpus(vec![1]), &HashSet::new())
        .unwrap();

    assert_eq!(kinds(&state), ["reserved", "leased"]);
    assert_eq!(outcomes, [(1, Outcome::OtherHost("elsewhere".into()))]);
    assert!(leases.lease(1).unwrap().is_some());
}

#[test]
fn release_all_spares_running_jobs_outside_the_callers_lineage() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    let mut job = Command::new("sleep").arg("30").spawn().unwrap();
    plant(
        &leases.dir,
        1,
        &held("tester", "here", Some(job.id()), None),
    );
    plant(
        &leases.dir,
        2,
        &held("tester", "here", None, Some(now() + 60.0)),
    );

    let all = leases.release(Which::All, &HashSet::new()).unwrap();
    let named = leases
        .release(Which::Gpus(vec![1]), &HashSet::new())
        .unwrap();
    job.kill().unwrap();
    job.wait().unwrap();

    let note = Some("planted".to_string());
    assert_eq!(
        all,
        [
            (
                1,
                Outcome::RunningJob {
                    pid: job.id(),
                    note
                }
            ),
            (2, Outcome::Released)
        ]
    );
    assert_eq!(named, [(1, Outcome::Released)]);
}

#[test]
fn release_all_frees_a_running_job_in_the_callers_lineage() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    let me = std::process::id();
    plant(&leases.dir, 1, &held("tester", "here", Some(me), None));

    let outcomes = leases.release(Which::All, &HashSet::from([me])).unwrap();

    assert_eq!(outcomes, [(1, Outcome::Released)]);
}

#[test]
fn release_refuses_other_users_and_reports_missing_leases() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    plant(
        &leases.dir,
        1,
        &held("someone", "here", None, Some(now() + 60.0)),
    );

    let outcomes = leases
        .release(Which::Gpus(vec![2, 1]), &HashSet::new())
        .unwrap();

    assert_eq!(
        outcomes,
        [
            (1, Outcome::OtherUser("someone".into())),
            (2, Outcome::NoLease)
        ]
    );
    assert!(leases.lease(1).unwrap().is_some());
}

#[test]
fn migrate_moves_this_hosts_leases_out_of_the_old_shared_dir() {
    let tmp = TempDir::new().unwrap();
    let old_dir = tmp.path().join("shared");
    let leases = Leases {
        dir: old_dir.join("here"),
        old_dir: Some(old_dir.clone()),
        ..leases(&tmp)
    };
    let live = Some(now() + 60.0);
    plant(&old_dir, 1, &held("tester", "here", None, live));
    plant(&old_dir, 2, &held("tester", "elsewhere", None, live));

    let state = leases.state(&idle(3), &gpu0()).unwrap();

    assert_eq!(kinds(&state), ["reserved", "leased", "free"]);
    assert!(!old_dir.join("gpu1.json").exists());
    assert!(old_dir.join("gpu2.json").exists());
}

#[test]
fn migrate_keeps_a_lease_already_in_the_new_dir() {
    let tmp = TempDir::new().unwrap();
    let old_dir = tmp.path().join("shared");
    let leases = Leases {
        dir: old_dir.join("here"),
        old_dir: Some(old_dir.clone()),
        ..leases(&tmp)
    };
    let live = Some(now() + 60.0);
    plant(&old_dir, 1, &held("tester", "here", None, live));
    plant(&leases.dir, 1, &held("newer", "here", None, live));

    leases.state(&idle(2), &gpu0()).unwrap();

    assert_eq!(leases.lease(1).unwrap().unwrap().user, "newer");
    assert!(old_dir.join("gpu1.json").exists());
}

#[test]
fn reads_a_lease_written_by_the_python_tool() {
    let tmp = TempDir::new().unwrap();
    let leases = leases(&tmp);
    let python = r#"{
 "user": "tester",
 "host": "here",
 "pid": null,
 "acquired_at": 1795740000.123456,
 "expires_at": 1795783200.123456,
 "note": "ledidi design",
 "cmd": null,
 "gpu": 1
}"#;
    fs::create_dir_all(&leases.dir).unwrap();
    fs::write(leases.dir.join("gpu1.json"), python).unwrap();

    let lease = leases.lease(1).unwrap().unwrap();

    assert_eq!(lease.note.as_deref(), Some("ledidi design"));
    assert_eq!(lease.expires_at, Some(1795783200.123456));
}
