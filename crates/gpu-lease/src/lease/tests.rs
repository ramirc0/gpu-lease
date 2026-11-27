use std::collections::BTreeMap;
use std::os::unix::fs::{MetadataExt, symlink};
use std::thread;

use tempfile::TempDir;

use super::*;

fn lease_dir(tmp: &TempDir) -> LeaseDir {
    LeaseDir::open(tmp.path().join("leases")).unwrap()
}

fn gpus(n: u32) -> Vec<Gpu> {
    (0..n)
        .map(|index| Gpu {
            index,
            uuid: format!("GPU-{index}"),
            name: "Fake GPU".into(),
            memory: None,
            utilization: None,
            processes: Vec::new(),
            problem: None,
        })
        .collect()
}

fn all(gpus: &[Gpu]) -> Vec<&Gpu> {
    gpus.iter().collect()
}

fn lease(note: &str) -> Lease {
    Lease {
        user: "tester".into(),
        uid: 1000,
        host: "here".into(),
        holder: None,
        job: None,
        note: Some(note.into()),
        cmd: None,
        acquired_at: now(),
        expires_at: Some(now() + 60.0),
        overrides: Vec::new(),
    }
}

fn indices(claim: &[Locked]) -> Vec<u32> {
    claim.iter().map(|locked| locked.index).collect()
}

fn claimed(dir: &LeaseDir, candidates: &[&Gpu], want: Want) -> Option<Vec<Locked>> {
    dir.claim(&dir.lock().unwrap(), candidates, want)
}

/// A policy that reserves `gpus` and claims nothing.
fn reserving(gpus: &[u32]) -> Policy {
    Policy {
        reserved: gpus
            .iter()
            .map(|gpu| (format!("GPU-{gpu}"), "test".to_string()))
            .collect(),
        claims: BTreeMap::new(),
    }
}

fn kinds(state: &State) -> Vec<&'static str> {
    state
        .values()
        .map(|gpu| match gpu {
            GpuState::Leased(_) => "leased",
            GpuState::Reserved(_) => "reserved",
            GpuState::Claimed(_) => "claimed",
            GpuState::Unusable(_) => "unusable",
            GpuState::Busy(_) => "busy",
            GpuState::Free => "free",
        })
        .collect()
}

fn mode(path: &Path) -> u32 {
    fs::metadata(path).unwrap().mode() & 0o7777
}

#[test]
fn a_new_lease_directory_is_world_writable_and_sticky() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);

    assert_eq!(mode(&dir.path), 0o1777);
}

#[test]
fn shared_files_are_world_writable_whatever_the_umask() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);

    let _claim = claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap();

    assert_eq!(mode(&dir.path.join(".lock")), 0o666);
    assert_eq!(mode(&dir.path.join("GPU-0.lock")), 0o666);
}

#[test]
fn a_claim_locks_the_first_unleased_candidates_in_order() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(4);
    let order = [&gpus[2], &gpus[0], &gpus[3]];

    let first = claimed(&dir, &order, Want::Exactly(2)).unwrap();
    let second = claimed(&dir, &order, Want::Exactly(1)).unwrap();

    assert_eq!(indices(&first), [2, 0]);
    assert_eq!(indices(&second), [3]);
}

#[test]
fn a_claim_is_all_or_nothing() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(3);
    let _held = claimed(&dir, &[&gpus[0]], Want::Exactly(1)).unwrap();

    assert!(claimed(&dir, &all(&gpus), Want::Exactly(3)).is_none());

    let rest = claimed(&dir, &[&gpus[1], &gpus[2]], Want::Exactly(2)).unwrap();
    assert_eq!(
        indices(&rest),
        [1, 2],
        "the failed claim let go of what it took"
    );
}

#[test]
fn up_to_and_all_take_what_is_unleased_and_refuse_when_nothing_is() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(4);
    let _held = claimed(&dir, &[&gpus[1]], Want::Exactly(1)).unwrap();

    let some = claimed(&dir, &all(&gpus), Want::UpTo(2)).unwrap();
    assert_eq!(indices(&some), [0, 2]);
    let rest = claimed(&dir, &all(&gpus), Want::All).unwrap();
    assert_eq!(indices(&rest), [3]);
    assert!(claimed(&dir, &all(&gpus), Want::UpTo(1)).is_none());
    assert!(claimed(&dir, &all(&gpus), Want::All).is_none());
}

#[test]
fn dropping_a_claim_lets_go_of_its_gpus() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);

    drop(claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap());

    assert!(claimed(&dir, &all(&gpus), Want::Exactly(1)).is_some());
}

#[test]
fn concurrent_claims_never_share_a_gpu() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(8);

    let claims: Vec<Vec<Locked>> = thread::scope(|s| {
        let callers: Vec<_> = (0..8)
            .map(|_| s.spawn(|| claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap()))
            .collect();
        callers.into_iter().map(|c| c.join().unwrap()).collect()
    });
    let mut taken: Vec<u32> = claims.iter().flat_map(|c| indices(c)).collect();
    taken.sort_unstable();

    assert_eq!(taken, [0, 1, 2, 3, 4, 5, 6, 7]);
}

#[test]
fn state_ranks_leases_over_reservations_over_processes() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let mut gpus = gpus(5);
    gpus[2].processes = vec![999];
    gpus[3].processes = vec![999];
    let claim = claimed(&dir, &[&gpus[0], &gpus[3]], Want::Exactly(2)).unwrap();
    claim[0].record(&lease("training")).unwrap();

    let state = dir.state(&dir.lock().unwrap(), &gpus, &reserving(&[0, 1]), "me");

    assert_eq!(
        kinds(&state),
        ["leased", "reserved", "busy", "leased", "free"]
    );
    let GpuState::Leased(Some(recorded)) = &state[&0] else {
        panic!("{:?}", state[&0])
    };
    assert_eq!(recorded.note.as_deref(), Some("training"));
    assert_eq!(state[&2], GpuState::Busy(vec![999]));
}

#[test]
fn a_lease_without_a_readable_record_is_still_a_lease() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);
    let _claim = claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap();

    let state = dir.state(&dir.lock().unwrap(), &gpus, &reserving(&[]), "me");

    assert_eq!(state[&0], GpuState::Leased(None));
}

#[test]
fn a_record_left_by_an_ended_lease_does_not_make_a_lease() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);
    let claim = claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap();
    claim[0].record(&lease("done")).unwrap();
    drop(claim);

    let state = dir.state(&dir.lock().unwrap(), &gpus, &reserving(&[]), "me");

    assert_eq!(state[&0], GpuState::Free);
    assert_eq!(dir.lease(&gpus[0]).unwrap().note.as_deref(), Some("done"));
}

#[test]
fn checking_a_gpu_does_not_hold_its_lock() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);

    let lock = dir.lock().unwrap();
    assert!(!dir.is_leased(&lock, &gpus[0]).unwrap());
    let _ = dir.state(&lock, &gpus, &reserving(&[]), "me");
    assert!(dir.claim(&lock, &all(&gpus), Want::Exactly(1)).is_some());
}

#[test]
fn a_shorter_record_replaces_a_longer_one_whole() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);
    let claim = claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap();

    claim[0].record(&lease(&"long ".repeat(100))).unwrap();
    claim[0].record(&lease("short")).unwrap();

    assert_eq!(dir.lease(&gpus[0]).unwrap().note.as_deref(), Some("short"));
}

#[test]
fn wait_free_reports_when_a_lock_goes() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);
    let claim = claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap();
    let lock = dir.lock().unwrap();

    assert!(
        !dir.wait_free(&lock, &gpus[0], Duration::from_millis(100))
            .unwrap()
    );
    drop(claim);
    assert!(
        dir.wait_free(&lock, &gpus[0], Duration::from_millis(100))
            .unwrap()
    );
}

#[test]
fn rewrite_replaces_the_record_of_a_held_lock() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);
    let claim = claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap();
    claim[0].record(&lease("before")).unwrap();

    dir.rewrite(&dir.lock().unwrap(), &gpus[0], &lease("after"))
        .unwrap();

    assert_eq!(dir.lease(&gpus[0]).unwrap().note.as_deref(), Some("after"));
    let lock = dir.lock().unwrap();
    assert!(
        dir.is_leased(&lock, &gpus[0]).unwrap(),
        "the lock stays held"
    );
}

#[test]
fn another_users_claim_shows_on_an_otherwise_free_gpu() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let mut gpus = gpus(3);
    gpus[1].processes = vec![999];
    let policy = Policy {
        reserved: BTreeMap::new(),
        claims: BTreeMap::from([
            ("GPU-0".into(), "alice".into()),
            ("GPU-1".into(), "alice".into()),
            ("GPU-2".into(), "me".into()),
        ]),
    };

    let state = dir.state(&dir.lock().unwrap(), &gpus, &policy, "me");

    assert_eq!(state[&0], GpuState::Claimed("alice".into()));
    assert_eq!(
        state[&1],
        GpuState::Busy(vec![999]),
        "processes outrank claims"
    );
    assert_eq!(state[&2], GpuState::Free, "your own claim is free to you");
}

#[test]
fn a_directory_without_a_policy_file_has_the_default_policy() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);

    assert_eq!(dir.policy(&dir.lock().unwrap()).unwrap(), Policy::default());
}

#[test]
fn a_policy_reads_back_as_written_in_a_shared_file() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let policy = Policy {
        reserved: BTreeMap::new(),
        claims: BTreeMap::from([("GPU-4".into(), "alice".into())]),
    };
    let lock = dir.lock().unwrap();

    dir.set_policy(&lock, &Policy::default()).unwrap();
    dir.set_policy(&lock, &policy).unwrap();

    assert_eq!(dir.policy(&lock).unwrap(), policy);
    assert_eq!(mode(&dir.path.join("policy.json")), 0o666);
}

#[test]
fn an_unreadable_policy_is_an_error_not_a_default() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    fs::write(dir.path.join("policy.json"), "{\"claims\": ").unwrap();

    let error = dir.policy(&dir.lock().unwrap()).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert!(error.to_string().contains("policy.json"), "{error}");
}

#[test]
fn the_audit_log_gains_one_stamped_line_per_entry() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let lock = dir.lock().unwrap();

    dir.audit(&lock, "alice", "claim GPUs 4 for alice").unwrap();
    dir.audit(&lock, "bob", "unclaim GPUs 4").unwrap();

    let log = fs::read_to_string(dir.path.join("audit.log")).unwrap();
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(lines.len(), 2, "{log}");
    assert!(
        lines[0].ends_with("Z alice claim GPUs 4 for alice"),
        "{log}"
    );
    assert!(lines[1].ends_with("Z bob unclaim GPUs 4"), "{log}");
    assert!(
        lines[0].starts_with("20") && lines[0].as_bytes()[10] == b'T',
        "{log}"
    );
}

#[test]
fn a_file_left_closed_is_opened_up_again() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(1);
    for name in ["GPU-0.lock", "policy.json"] {
        let path = dir.path.join(name);
        fs::write(&path, if name == "policy.json" { "{}" } else { "" }).unwrap();
        fs::set_permissions(&path, Permissions::from_mode(0o600)).unwrap();
    }

    let _claim = claimed(&dir, &all(&gpus), Want::Exactly(1)).unwrap();
    dir.policy(&dir.lock().unwrap()).unwrap();

    assert_eq!(mode(&dir.path.join("GPU-0.lock")), 0o666);
    assert_eq!(mode(&dir.path.join("policy.json")), 0o666);
}

#[test]
fn a_linked_lock_file_makes_its_gpu_unusable_and_is_never_followed() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let gpus = gpus(3);
    let target = tmp.path().join("someone's file");
    fs::write(&target, "keep me").unwrap();
    fs::set_permissions(&target, Permissions::from_mode(0o600)).unwrap();
    symlink(&target, dir.path.join("GPU-1.lock")).unwrap();

    let state = dir.state(&dir.lock().unwrap(), &gpus, &reserving(&[]), "me");
    let claim = claimed(&dir, &all(&gpus[1..]), Want::Exactly(1)).unwrap();

    let GpuState::Unusable(why) = &state[&1] else {
        panic!("{:?}", state[&1])
    };
    assert!(why.contains("GPU-1.lock"), "{why}");
    assert_eq!(kinds(&state), ["free", "unusable", "free"]);
    assert_eq!(indices(&claim), [2], "the linked GPU is skipped");
    assert_eq!(fs::read_to_string(&target).unwrap(), "keep me");
    assert_eq!(mode(&target), 0o600);
}

#[test]
fn a_closed_lease_directory_says_who_can_open_it() {
    if nix::unistd::Uid::current().is_root() {
        return;
    }
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("leases");
    fs::create_dir(&path).unwrap();
    fs::set_permissions(&path, Permissions::from_mode(0o555)).unwrap();

    let error = LeaseDir::open(path.clone()).err().unwrap();
    fs::set_permissions(&path, Permissions::from_mode(0o755)).unwrap();

    let me = crate::process::user_name(nix::unistd::Uid::current().as_raw());
    let message = error.to_string();
    assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    assert!(message.contains("you cannot write to it"), "{message}");
    assert!(
        message.contains(&format!("mode 555 and belongs to {me}")),
        "{message}"
    );
    assert!(
        message.contains(&format!("chmod 1777 {}", path.display())),
        "{message}"
    );
}

#[test]
fn a_policy_cut_short_falls_back_to_the_last_good_one() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let lock = dir.lock().unwrap();
    let before = reserving(&[0]);
    dir.set_policy(&lock, &before).unwrap();
    dir.set_policy(&lock, &reserving(&[1])).unwrap();

    fs::write(dir.path.join("policy.json"), "{\"reserved\": {\"GPU-").unwrap();

    assert_eq!(dir.policy(&lock).unwrap(), before);
    assert_eq!(mode(&dir.path.join("policy.json.bak")), 0o666);
}

#[test]
fn a_policy_with_no_whole_copy_is_an_error() {
    let tmp = TempDir::new().unwrap();
    let dir = lease_dir(&tmp);
    let lock = dir.lock().unwrap();
    fs::write(dir.path.join("policy.json"), "{").unwrap();
    fs::write(dir.path.join("policy.json.bak"), "").unwrap();

    let error = dir.policy(&lock).unwrap_err();

    assert!(error.to_string().contains("policy.json"), "{error}");
}
