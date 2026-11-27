use std::os::unix::fs::MetadataExt;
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
    }
}

fn indices(claim: &[Locked]) -> Vec<u32> {
    claim.iter().map(|locked| locked.index).collect()
}

fn claimed(dir: &LeaseDir, candidates: &[&Gpu], want: Want) -> Option<Vec<Locked>> {
    dir.claim(&dir.lock().unwrap(), candidates, want).unwrap()
}

fn kinds(state: &State) -> Vec<&'static str> {
    state
        .values()
        .map(|gpu| match gpu {
            GpuState::Leased(_) => "leased",
            GpuState::Reserved => "reserved",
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

    let state = dir
        .state(&dir.lock().unwrap(), &gpus, &HashSet::from([0, 1]))
        .unwrap();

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

    let state = dir
        .state(&dir.lock().unwrap(), &gpus, &HashSet::new())
        .unwrap();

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

    let state = dir
        .state(&dir.lock().unwrap(), &gpus, &HashSet::new())
        .unwrap();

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
    let _ = dir.state(&lock, &gpus, &HashSet::new()).unwrap();
    assert!(
        dir.claim(&lock, &all(&gpus), Want::Exactly(1))
            .unwrap()
            .is_some()
    );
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
