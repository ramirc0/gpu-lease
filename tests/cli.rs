//! End-to-end tests of `gpu-lease` and its holder processes, run against a
//! fake list of GPUs. They read state through `status --json`; the table is
//! for people.

use std::fs::{self, File, OpenOptions};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use nix::unistd::{Uid, User};
use serde_json::{Value, json};
use tempfile::TempDir;

const BIN: &str = env!("CARGO_BIN_EXE_gpu-lease");

/// A lease directory and a fake list of GPUs.
struct Machine {
    tmp: TempDir,
}

impl Machine {
    /// A machine whose policy reserves GPU 0, so that the first free GPU is 1.
    fn new(gpus: u32) -> Machine {
        let machine = Machine::bare(gpus);
        fs::create_dir_all(machine.leases()).unwrap();
        let policy = r#"{"reserved": {"GPU-0": "kept free"}}"#;
        fs::write(machine.leases().join("policy.json"), policy).unwrap();
        machine
    }

    /// A machine without a policy file.
    fn bare(gpus: u32) -> Machine {
        let machine = Machine {
            tmp: TempDir::new().unwrap(),
        };
        machine.set_processes(gpus, &[]);
        machine
    }

    /// Rewrite the fake GPU list, with `busy` as (GPU, PID) pairs.
    fn set_processes(&self, gpus: u32, busy: &[(u32, u32)]) {
        let list: Vec<Value> = (0..gpus)
            .map(|index| {
                let pids: Vec<u32> = busy
                    .iter()
                    .filter(|(gpu, _)| *gpu == index)
                    .map(|(_, pid)| *pid)
                    .collect();
                json!({"index": index, "uuid": format!("GPU-{index}"), "name": "Fake GPU",
                    "memory": {"used": 1 << 30, "total": 16u64 << 30}, "utilization": 7,
                    "processes": pids})
            })
            .collect();
        fs::write(
            self.tmp.path().join("gpus.json"),
            Value::from(list).to_string(),
        )
        .unwrap();
    }

    /// Renumber the GPUs: the card at index `i` gets `uuids[i]`.
    fn renumber(&self, uuids: &[&str]) {
        let path = self.tmp.path().join("gpus.json");
        let mut list: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        for (index, uuid) in uuids.iter().enumerate() {
            list[index]["uuid"] = json!(uuid);
        }
        fs::write(&path, list.to_string()).unwrap();
    }

    /// Make the driver report `problem` for GPU `index`.
    fn break_gpu(&self, index: usize, problem: &str) {
        let path = self.tmp.path().join("gpus.json");
        let mut list: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        list[index]["problem"] = json!(problem);
        fs::write(&path, list.to_string()).unwrap();
    }

    fn leases(&self) -> PathBuf {
        self.tmp.path().join("leases")
    }

    fn command(&self, args: &[&str]) -> Command {
        self.command_of(BIN.as_ref(), args)
    }

    /// `args` run with `program`, a build of `gpu-lease`.
    fn command_of(&self, program: &std::path::Path, args: &[&str]) -> Command {
        let mut cmd = Command::new(program);
        cmd.args(args)
            .env("GPU_LEASE_DIR", self.leases())
            .env("GPU_LEASE_FAKE_GPUS", self.tmp.path().join("gpus.json"))
            .env_remove("GPU_LEASE_RESERVED")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .env_remove("CUDA_DEVICE_ORDER")
            .env_remove("APPTAINER_CONTAINER")
            .env_remove("SINGULARITY_CONTAINER");
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn report(&self) -> Value {
        let out = self.run(&["status", "--json"]);
        serde_json::from_str(&stdout(&out)).unwrap_or_else(|e| panic!("{e}: {}", stderr(&out)))
    }

    fn gpu(&self, index: usize) -> Value {
        self.report()["gpus"][index].clone()
    }

    fn state(&self, index: usize) -> String {
        self.gpu(index)["state"].as_str().unwrap().to_string()
    }

    fn record(&self, gpu: u32) -> Value {
        let text = fs::read_to_string(self.leases().join(format!("GPU-{gpu}.lock"))).unwrap();
        serde_json::from_str(&text).unwrap()
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn me() -> String {
    User::from_uid(Uid::current()).unwrap().unwrap().name
}

/// Whether `check` passes within a few seconds. Holders look at their job and
/// expiry once a second.
fn eventually(check: impl Fn() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if check() {
            return true;
        }
        thread::sleep(Duration::from_millis(100));
    }
    false
}

#[test]
fn an_acquired_gpu_stays_leased_after_the_command_exits_until_released() {
    let machine = Machine::new(3);

    let out = machine.run(&["acquire", "--hours", "0.01", "--note", "design"]);

    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(stdout(&out), "1\n");
    let gpu = machine.gpu(1);
    assert_eq!(gpu["state"], "leased");
    assert_eq!(gpu["lease"]["user"], me());
    assert_eq!(gpu["lease"]["note"], "design");

    let release = machine.run(&["release", "1"]);
    assert!(
        stderr(&release).contains("GPU 1: released"),
        "{}",
        stderr(&release)
    );
    assert_eq!(machine.state(1), "free");
}

#[test]
fn releasing_one_gpu_of_a_lease_keeps_the_others() {
    let machine = Machine::new(3);
    let out = machine.run(&["acquire", "-n", "2", "--hours", "0.01"]);
    assert_eq!(stdout(&out), "1,2\n");

    let release = machine.run(&["release", "1"]);
    let states = (machine.state(1), machine.state(2));
    machine.run(&["release", "--all"]);

    assert!(
        stderr(&release).contains("GPU 1: released"),
        "{}",
        stderr(&release)
    );
    assert_eq!(states, ("free".into(), "leased".into()));
}

#[test]
fn run_holds_the_gpu_while_its_job_runs_and_lets_go_after() {
    let machine = Machine::new(3);
    let inside = machine.tmp.path().join("inside.json");
    let script = format!(
        "{BIN} status --json > {}; echo CVD=$CUDA_VISIBLE_DEVICES ORDER=$CUDA_DEVICE_ORDER",
        inside.display()
    );

    let out = machine.run(&["run", "--", "sh", "-c", &script]);

    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(stdout(&out), "CVD=1 ORDER=PCI_BUS_ID\n");
    let report: Value = serde_json::from_str(&fs::read_to_string(&inside).unwrap()).unwrap();
    let lease = &report["gpus"][1]["lease"];
    assert_eq!(report["gpus"][1]["state"], "leased");
    assert_eq!(lease["user"], me());
    assert!(
        lease["cmd"].as_str().unwrap().starts_with("sh -c"),
        "{lease}"
    );
    assert!(eventually(|| machine.state(1) == "free"));
}

#[test]
fn a_lease_ends_soon_after_its_command_fails_to_start() {
    let machine = Machine::new(3);

    let out = machine.run(&["run", "--", "/nonexistent/job"]);

    assert_eq!(out.status.code(), Some(1));
    assert!(stderr(&out).contains("cannot run /nonexistent/job"));
    assert!(eventually(|| machine.state(1) == "free"));
}

#[test]
fn the_holder_is_not_a_child_of_the_job() {
    let machine = Machine::new(2);
    let mut job = machine
        .command(&["run", "--", "sleep", "5"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert!(eventually(|| machine.state(1) == "leased"));

    let holder = machine.record(1)["holder"]["pid"].as_u64().unwrap();
    let stat = fs::read_to_string(format!("/proc/{holder}/stat")).unwrap();
    let parent: u32 = stat
        .rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    job.kill().unwrap();
    job.wait().unwrap();

    assert_ne!(parent, job.id());
    assert!(eventually(|| machine.state(1) == "free"));
}

#[test]
fn release_all_spares_jobs_outside_the_callers_tree() {
    let machine = Machine::new(3);
    let mut job = machine
        .command(&["run", "--", "sleep", "30"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert!(eventually(|| machine.state(1) == "leased"));
    machine.run(&["acquire", "--hours", "0.01"]);

    let all = machine.run(&["release", "--all"]);
    let named = machine.run(&["release", "1"]);
    let still_running = job.try_wait().unwrap().is_none();
    job.kill().unwrap();
    job.wait().unwrap();

    let text = stderr(&all);
    assert!(all.status.success(), "--all spares running jobs on purpose");
    assert!(
        text.contains(&format!("GPU 1: held by running PID {}", job.id())),
        "{text}"
    );
    assert!(text.contains("GPU 2: released"), "{text}");
    assert!(
        stderr(&named).contains("GPU 1: released"),
        "{}",
        stderr(&named)
    );
    assert!(still_running, "releasing a lease leaves its job running");
}

#[test]
fn release_all_inside_a_job_frees_its_own_lease() {
    let machine = Machine::new(2);

    let out = machine.run(&["run", "--", BIN, "release", "--all"]);

    assert!(stderr(&out).contains("GPU 1: released"), "{}", stderr(&out));
}

#[test]
fn a_lease_tied_to_a_pid_ends_with_that_process() {
    let machine = Machine::new(2);
    let mut sleeper = Command::new("sleep").arg("1").spawn().unwrap();

    let out = machine.run(&["acquire", "--pid", &sleeper.id().to_string()]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(machine.state(1), "leased");
    sleeper.wait().unwrap();

    assert!(eventually(|| machine.state(1) == "free"));
}

#[test]
fn an_acquired_lease_expires() {
    let machine = Machine::new(2);

    machine.run(&["acquire", "--hours", "0.0003"]);
    assert_eq!(machine.state(1), "leased");

    assert!(eventually(|| machine.state(1) == "free"));
}

#[test]
fn renew_moves_the_expiry_of_an_acquired_lease() {
    let machine = Machine::new(2);
    machine.run(&["acquire", "--hours", "0.0003"]);

    let renew = machine.run(&["renew", "1", "--hours", "0.01"]);
    thread::sleep(Duration::from_millis(2500));
    let state = machine.state(1);
    machine.run(&["release", "--all"]);

    assert!(
        stderr(&renew).contains("GPU 1: renewed"),
        "{}",
        stderr(&renew)
    );
    assert_eq!(state, "leased");
}

#[test]
fn renew_leaves_a_lease_that_ends_with_its_process() {
    let machine = Machine::new(2);

    let all = machine.run(&["run", "--", BIN, "renew", "--all"]);
    assert!(eventually(|| machine.state(1) == "free"));
    let named = machine.run(&["run", "--", BIN, "renew", "1"]);

    assert!(
        stderr(&all).contains("GPU 1: ends with its process, so it has no expiry to renew"),
        "{}",
        stderr(&all)
    );
    assert!(all.status.success(), "--all skips such leases on purpose");
    assert!(
        stderr(&named).contains("GPU 1: ends with its process"),
        "{}",
        stderr(&named)
    );
    assert_eq!(
        named.status.code(),
        Some(1),
        "the named lease is not extended"
    );
}

#[test]
fn release_fails_only_when_a_gpu_stays_held_or_does_not_exist() {
    let machine = Machine::new(3);
    machine.run(&["acquire", "--hours", "0.01"]);

    let free = machine.run(&["release", "2"]);
    let none = machine.run(&["release", "--all"]);
    let again = machine.run(&["release", "--all"]);
    let missing = machine.run(&["release", "9"]);

    assert!(free.status.success(), "a GPU without a lease is free");
    assert!(
        stderr(&none).contains("GPU 1: released"),
        "{}",
        stderr(&none)
    );
    assert!(none.status.success());
    assert!(again.status.success(), "nothing to release is no failure");
    assert_eq!(missing.status.code(), Some(1));
    assert!(stderr(&missing).contains("GPU 9: no such GPU"));
}

#[test]
fn renew_fails_when_a_named_gpu_has_no_lease_to_extend() {
    let machine = Machine::new(3);
    machine.run(&["acquire", "--hours", "0.01"]);

    let mixed = machine.run(&["renew", "1,2"]);
    let expires = machine.record(1)["expires_at"].as_f64().unwrap();
    let all = machine.run(&["renew", "--all"]);
    machine.run(&["release", "--all"]);
    let none = machine.run(&["renew", "--all"]);

    assert_eq!(mixed.status.code(), Some(1));
    assert!(
        stderr(&mixed).contains("GPU 1: renewed"),
        "{}",
        stderr(&mixed)
    );
    assert!(
        stderr(&mixed).contains("GPU 2: no lease"),
        "{}",
        stderr(&mixed)
    );
    assert!(expires > now() + 11.0 * 3600.0, "GPU 1 was still renewed");
    assert!(all.status.success());
    assert!(none.status.success(), "nothing to renew is no failure");
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

#[test]
fn reserved_and_busy_gpus_are_skipped() {
    let machine = Machine::new(3);
    machine.set_processes(3, &[(1, 4242)]);

    let out = machine.run(&["acquire", "--hours", "0.01"]);
    let report = machine.report();
    machine.run(&["release", "--all"]);

    assert_eq!(stdout(&out), "2\n");
    assert_eq!(report["gpus"][0]["state"], "reserved");
    assert_eq!(report["gpus"][1]["state"], "busy");
    assert_eq!(report["gpus"][1]["processes"][0]["pid"], 4242);
}

#[test]
fn status_names_the_owner_and_command_of_unleased_processes() {
    let machine = Machine::new(2);
    let mut sleeper = Command::new("sleep").arg("30").spawn().unwrap();
    machine.set_processes(2, &[(1, sleeper.id())]);

    let gpu = machine.gpu(1);
    sleeper.kill().unwrap();
    sleeper.wait().unwrap();

    assert_eq!(gpu["name"], "Fake GPU");
    assert_eq!(gpu["memory"]["total"], 16u64 << 30);
    assert_eq!(gpu["utilization"], 7);
    assert_eq!(gpu["processes"][0]["user"], me());
    assert_eq!(gpu["processes"][0]["command"], "sleep 30");
}

#[test]
fn a_short_claim_takes_nothing_and_says_why() {
    let machine = Machine::new(3);

    let out = machine.run(&["acquire", "-n", "3"]);

    assert_eq!(out.status.code(), Some(1));
    assert!(stderr(&out).contains("wanted 3 GPU(s), 2 free. Nothing claimed"));
    assert_eq!(machine.report()["free"], json!([1, 2]));
}

#[test]
fn concurrent_acquires_never_share_a_gpu() {
    let machine = Machine::new(8);

    let callers: Vec<_> = (0..8)
        .map(|_| {
            let mut acquire = machine.command(&["acquire", "--hours", "0.01"]);
            acquire.env("GPU_LEASE_RESERVED", "");
            thread::spawn(move || stdout(&acquire.output().unwrap()))
        })
        .collect();
    let mut taken: Vec<String> = callers
        .into_iter()
        .map(|c| c.join().unwrap().trim().to_string())
        .collect();
    taken.sort();
    machine.run(&["release", "--all"]);

    assert_eq!(taken, ["0", "1", "2", "3", "4", "5", "6", "7"]);
}

#[test]
fn another_users_lease_is_shown_and_not_released() {
    let machine = Machine::new(2);
    machine.report();
    let path = machine.leases().join("GPU-1.lock");
    let held: File = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .unwrap();
    held.lock().unwrap();
    let host = nix::unistd::gethostname().unwrap();
    let theirs = json!({"user": "someone", "uid": Uid::current().as_raw() + 1,
        "host": host.to_string_lossy(), "holder": null, "job": null, "note": "planted",
        "cmd": null, "acquired_at": 0.0, "expires_at": null});
    fs::write(&path, theirs.to_string()).unwrap();

    let gpu = machine.gpu(1);
    let release = machine.run(&["release", "1"]);
    let renew = machine.run(&["renew", "1"]);

    assert_eq!(gpu["lease"]["user"], "someone");
    assert!(stderr(&release).contains("GPU 1: held by someone, not released"));
    assert_eq!(release.status.code(), Some(1), "the GPU stays held");
    assert_eq!(renew.status.code(), Some(1), "the lease is not extended");
    drop(held);
}

/// The entries of the audit log, oldest first.
fn audit_log(machine: &Machine) -> Vec<Value> {
    let mut logs: Vec<PathBuf> = fs::read_dir(machine.leases())
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            let name = path.file_name().unwrap().to_string_lossy();
            name.starts_with("audit-") && name.ends_with(".log")
        })
        .collect();
    logs.sort();
    logs.iter()
        .flat_map(|path| {
            let text = fs::read_to_string(path).unwrap();
            let entries: Vec<Value> = text
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect();
            entries
        })
        .collect()
}

/// The entries of `log` for `event`, such as `start`.
fn events<'a>(log: &'a [Value], event: &str) -> Vec<&'a Value> {
    log.iter().filter(|entry| entry["event"] == event).collect()
}

#[test]
fn the_audit_log_follows_a_lease_from_start_through_renewal_to_release() {
    let machine = Machine::new(3);

    machine.run(&["acquire", "--hours", "1", "--note", "design"]);
    machine.run(&["renew", "1", "--hours", "2"]);
    let expires = machine.record(1)["expires_at"].as_f64().unwrap();
    machine.run(&["release", "1"]);

    let log = audit_log(&machine);
    let kinds: Vec<&str> = log.iter().map(|e| e["event"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["start", "renew", "end"], "{log:?}");
    for entry in &log {
        assert_eq!(entry["user"], me(), "{entry}");
        assert_eq!(
            (&entry["gpu"], &entry["uuid"]),
            (&json!(1), &json!("GPU-1"))
        );
        let time: jiff::Timestamp = entry["time"].as_str().unwrap().parse().unwrap();
        assert!(
            (time.as_second() - expires as i64 + 7200).abs() < 60,
            "{entry}"
        );
    }
    assert_eq!(log[0]["note"], "design");
    assert_eq!(log[0]["job"], Value::Null);
    assert_eq!(log[0]["overrides"], json!([]));
    let first: jiff::Timestamp = log[0]["expires"].as_str().unwrap().parse().unwrap();
    let renewed: jiff::Timestamp = log[1]["expires"].as_str().unwrap().parse().unwrap();
    assert_eq!(renewed.as_second(), expires as i64);
    assert!((renewed.as_second() - first.as_second() - 3600).abs() < 60);
    assert_eq!(log[1]["by"], me());
    assert_eq!(log[2]["cause"], "released");
    assert_eq!(log[2]["by"], me());
    assert!(log[2]["held_seconds"].as_u64().unwrap() < 60);
}

#[test]
fn a_holder_logs_the_end_of_a_lease_whose_job_exits() {
    let machine = Machine::new(3);

    let out = machine.run(&["run", "--", "true"]);

    assert!(out.status.success(), "{}", stderr(&out));
    assert!(eventually(
        || !events(&audit_log(&machine), "end").is_empty()
    ));
    let log = audit_log(&machine);
    assert_eq!(log.len(), 2, "{log:?}");
    assert_eq!(log[0]["event"], "start");
    assert_eq!(log[0]["cmd"], "true");
    assert!(log[0]["job"].as_u64().is_some());
    assert_eq!(log[0]["expires"], Value::Null);
    assert_eq!(log[1]["cause"], "job_exited");
    assert_eq!(log[1]["by"], Value::Null);
    assert_eq!((&log[1]["user"], &log[1]["gpu"]), (&json!(me()), &json!(1)));
    assert_eq!(log[1]["uuid"], "GPU-1");
}

#[test]
fn a_holder_logs_the_end_of_a_lease_that_expires() {
    let machine = Machine::new(3);

    machine.run(&["acquire", "--hours", "0.0003"]);

    assert!(eventually(
        || !events(&audit_log(&machine), "end").is_empty()
    ));
    let log = audit_log(&machine);
    assert_eq!(events(&log, "end")[0]["cause"], "expired");
    assert_eq!(log.len(), 2, "{log:?}");
}

#[test]
fn a_claim_that_falls_short_logs_nothing() {
    let machine = Machine::new(2);

    let out = machine.run(&["acquire", "-n", "2"]);

    assert_eq!(out.status.code(), Some(1));
    assert_eq!(audit_log(&machine), Vec::<Value>::new());
}

#[test]
fn a_claim_keeps_a_gpu_for_its_owner_until_unclaimed() {
    let machine = Machine::new(3);

    let claim = machine.run(&["claim", "1", "--for", "root"]);
    let taken = stdout(&machine.run(&["acquire", "--hours", "0.01"]));
    let gpu = machine.gpu(1);
    let unclaim = machine.run(&["unclaim", "1"]);
    let after = machine.state(1);
    machine.run(&["release", "--all"]);

    assert!(
        stderr(&claim).contains("GPU 1: claimed for root"),
        "{}",
        stderr(&claim)
    );
    assert_eq!(taken, "2\n");
    assert_eq!(gpu["state"], "claimed");
    assert_eq!(gpu["claimed_by"], "root");
    assert!(stderr(&unclaim).contains("GPU 1: no longer claimed for root"));
    assert_eq!(after, "free");
    let log = audit_log(&machine);
    let claim = events(&log, "claim")[0];
    let unclaim = events(&log, "unclaim")[0];
    assert_eq!(
        (&claim["user"], &claim["owner"]),
        (&json!(me()), &json!("root"))
    );
    assert_eq!(
        (&claim["gpu"], &claim["uuid"]),
        (&json!(1), &json!("GPU-1"))
    );
    assert_eq!(
        (&unclaim["user"], &unclaim["gpu"]),
        (&json!(me()), &json!(1))
    );
}

#[test]
fn ignoring_claims_takes_a_claimed_gpu_and_logs_why() {
    let machine = Machine::new(2);
    machine.run(&["claim", "1", "--for", "root"]);

    let refused = machine.run(&["acquire"]);
    let taken = machine.run(&[
        "acquire",
        "--hours",
        "0.01",
        "--ignore-claims",
        "--reason",
        "deadline",
    ]);
    let lease = machine.gpu(1)["lease"].clone();
    machine.run(&["release", "--all"]);

    assert_eq!(refused.status.code(), Some(1));
    assert_eq!(stdout(&taken), "1\n", "{}", stderr(&taken));
    assert_eq!(
        lease["overrides"],
        json!([{"kind": "claim", "owner": "root", "reason": "deadline"}])
    );
    let log = audit_log(&machine);
    let starts = events(&log, "start");
    assert_eq!(starts.len(), 1, "{log:?}");
    assert_eq!(starts[0]["gpu"], 1);
    assert_eq!(starts[0]["overrides"], lease["overrides"]);
}

#[test]
fn reservations_change_the_pool_for_everyone() {
    let machine = Machine::new(3);

    machine.run(&["reserve", "1", "--note", "maintenance"]);
    let first = stdout(&machine.run(&["acquire", "--hours", "0.01"]));
    let reserved = machine.gpu(1);
    machine.run(&["unreserve", "0"]);
    let second = stdout(&machine.run(&["acquire", "--hours", "0.01"]));
    machine.run(&["release", "--all"]);

    assert_eq!((first.as_str(), second.as_str()), ("2\n", "0\n"));
    assert_eq!(reserved["state"], "reserved");
    assert_eq!(reserved["reserved"], "maintenance");
    let log = audit_log(&machine);
    let reserve = events(&log, "reserve")[0];
    assert_eq!(
        (&reserve["gpu"], &reserve["note"]),
        (&json!(1), &json!("maintenance"))
    );
    assert_eq!(events(&log, "unreserve")[0]["gpu"], 0);
}

#[test]
fn policy_changes_refuse_unknown_users_and_gpus() {
    let machine = Machine::new(2);

    let user = machine.run(&["claim", "1", "--for", "no-such-user-here"]);
    let gpu = machine.run(&["reserve", "9"]);

    assert_eq!(user.status.code(), Some(1));
    assert!(stderr(&user).contains("no user is named no-such-user-here"));
    assert_eq!(gpu.status.code(), Some(1));
    assert!(stderr(&gpu).contains("this machine has no GPU 9"));
    assert_eq!(audit_log(&machine), Vec::<Value>::new());
}

#[test]
fn gpu_takes_exactly_the_named_gpus_in_order() {
    let machine = Machine::new(4);

    let taken = machine.run(&["acquire", "--hours", "0.01", "--gpu", "3,1"]);
    let held = machine.run(&["acquire", "--gpu", "1"]);
    let reserved = machine.run(&["acquire", "--gpu", "0"]);
    machine.run(&["release", "--all"]);

    assert_eq!(stdout(&taken), "3,1\n", "{}", stderr(&taken));
    assert_eq!(held.status.code(), Some(1));
    assert!(
        stderr(&held).contains("wanted GPU(s) 1, 1 free"),
        "{}",
        stderr(&held)
    );
    assert!(
        stderr(&reserved).contains("GPU 0 is reserved"),
        "{}",
        stderr(&reserved)
    );
}

#[test]
fn prefer_tries_the_named_gpus_first_and_falls_back() {
    let machine = Machine::new(4);
    machine.set_processes(4, &[(3, 4242)]);

    let preferred = stdout(&machine.run(&["acquire", "--hours", "0.01", "--prefer", "2"]));
    let fallback = stdout(&machine.run(&["acquire", "--hours", "0.01", "--prefer", "3,2"]));
    machine.run(&["release", "--all"]);

    assert_eq!(preferred, "2\n");
    assert_eq!(fallback, "1\n", "3 is busy and 2 is leased");
}

#[test]
fn wait_takes_a_gpu_once_it_frees_up() {
    let machine = Machine::new(2);
    machine.run(&["acquire", "--hours", "0.01"]);
    let start = Instant::now();
    let waiter = machine
        .command(&["acquire", "--hours", "0.01", "--wait", "20"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    thread::sleep(Duration::from_millis(1500));
    machine.run(&["release", "1"]);
    let out = waiter.wait_with_output().unwrap();
    machine.run(&["release", "--all"]);

    assert_eq!(stdout(&out), "1\n", "{}", stderr(&out));
    assert!(stderr(&out).contains("gpu-lease: waiting for 1 GPU(s)"));
    assert!(start.elapsed() < Duration::from_secs(10));
}

#[test]
fn wait_gives_up_when_its_time_runs_out() {
    let machine = Machine::new(2);
    machine.run(&["acquire", "--hours", "0.01"]);
    let start = Instant::now();

    let out = machine.run(&["acquire", "--wait", "1"]);
    machine.run(&["release", "--all"]);

    assert_eq!(out.status.code(), Some(1));
    assert!(
        stderr(&out).contains("wanted 1 GPU(s), 0 free"),
        "{}",
        stderr(&out)
    );
    assert!(start.elapsed() >= Duration::from_secs(1));
}

#[test]
fn taking_a_reserved_gpu_is_logged_with_or_without_a_reason() {
    let machine = Machine::new(2);
    let take = ["acquire", "--hours", "0.01", "--gpu", "0"];

    let why = machine.run(&[&take[..], &["--allow-reserved", "--reason", "debug"]].concat());
    let lease = machine.gpu(0)["lease"].clone();
    machine.run(&["release", "0"]);
    let bare = machine.run(&[&take[..], &["--allow-reserved"]].concat());
    machine.run(&["release", "0"]);
    let around = machine
        .command(&take)
        .env("GPU_LEASE_RESERVED", "")
        .output()
        .unwrap();
    machine.run(&["release", "--all"]);

    assert_eq!(stdout(&why), "0\n", "{}", stderr(&why));
    assert_eq!(
        lease["overrides"],
        json!([{"kind": "reservation", "note": "kept free", "reason": "debug"}])
    );
    assert_eq!(
        (stdout(&bare).as_str(), stdout(&around).as_str()),
        ("0\n", "0\n")
    );
    let log = audit_log(&machine);
    let reasons: Vec<&Value> = events(&log, "start")
        .iter()
        .map(|start| {
            assert_eq!(start["gpu"], 0);
            assert_eq!(start["overrides"][0]["kind"], "reservation");
            assert_eq!(start["overrides"][0]["note"], "kept free");
            &start["overrides"][0]["reason"]
        })
        .collect();
    assert_eq!(reasons, [&json!("debug"), &Value::Null, &Value::Null]);
}

#[test]
fn a_reason_needs_a_flag_that_overrides_policy() {
    let machine = Machine::new(2);

    let out = machine.run(&["acquire", "--reason", "just because"]);

    assert_eq!(out.status.code(), Some(1));
    assert!(stderr(&out).contains("--reason explains --ignore-claims or --allow-reserved"));
    assert_eq!(machine.state(1), "free");
}

#[test]
fn a_machine_without_a_policy_reserves_nothing() {
    let machine = Machine::bare(2);

    let out = machine.run(&["acquire", "--hours", "0.01"]);
    machine.run(&["release", "--all"]);

    assert_eq!(stdout(&out), "0\n", "{}", stderr(&out));
}

#[test]
fn a_gpu_with_an_unusable_lock_file_is_shown_and_skipped() {
    let machine = Machine::new(3);
    let target = machine.tmp.path().join("target");
    fs::write(&target, "").unwrap();
    std::os::unix::fs::symlink(&target, machine.leases().join("GPU-1.lock")).unwrap();

    let gpu = machine.gpu(1);
    let table = machine.run(&["status"]);
    let taken = machine.run(&["acquire", "--hours", "0.01"]);
    machine.run(&["release", "--all"]);

    assert_eq!(gpu["state"], "unusable");
    assert!(
        gpu["problem"].as_str().unwrap().contains("GPU-1.lock"),
        "{gpu}"
    );
    assert!(table.status.success(), "{}", stderr(&table));
    assert!(stdout(&table).contains("unusable"), "{}", stdout(&table));
    assert_eq!(stdout(&taken), "2\n", "{}", stderr(&taken));
}

#[test]
fn a_waiting_caller_still_starts_holders_after_its_binary_is_replaced() {
    let machine = Machine::new(2);
    machine.run(&["acquire", "--hours", "0.01"]);
    let program = machine.tmp.path().join("gpu-lease");
    fs::copy(BIN, &program).unwrap();
    // A process that another test thread forks while the copy is written
    // holds it open for writing until it execs, so running the copy at once
    // can fail with "text file busy".
    let waiter = (0..100)
        .find_map(|_| {
            let started = machine
                .command_of(&program, &["acquire", "--hours", "0.01", "--wait", "20"])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn();
            match started {
                Err(e) if e.raw_os_error() == Some(nix::errno::Errno::ETXTBSY as i32) => {
                    thread::sleep(Duration::from_millis(10));
                    None
                }
                started => Some(started.unwrap()),
            }
        })
        .expect("the copy stays busy");

    thread::sleep(Duration::from_millis(1000));
    let upgrade = machine.tmp.path().join("gpu-lease.new");
    fs::copy(BIN, &upgrade).unwrap();
    fs::rename(&upgrade, &program).unwrap();
    machine.run(&["release", "1"]);
    let out = waiter.wait_with_output().unwrap();
    machine.run(&["release", "--all"]);

    assert_eq!(stdout(&out), "1\n", "{}", stderr(&out));
}

#[test]
fn a_gpu_the_driver_reports_a_problem_with_is_shown_and_never_leased() {
    let machine = Machine::new(3);
    machine.break_gpu(1, "NVML: the GPU has fallen off the bus");

    let gpu = machine.gpu(1);
    let named = machine.run(&["acquire", "--gpu", "1"]);
    let taken = machine.run(&["acquire", "--hours", "0.01"]);
    machine.run(&["release", "--all"]);

    assert_eq!(gpu["state"], "unusable");
    assert_eq!(gpu["problem"], "NVML: the GPU has fallen off the bus");
    assert_eq!(named.status.code(), Some(1));
    assert!(stderr(&named).contains("GPU 1 is unusable: NVML: the GPU has fallen off the bus"));
    assert_eq!(stdout(&taken), "2\n", "{}", stderr(&taken));
}

#[test]
fn a_claim_stays_with_its_card_when_the_gpus_are_renumbered() {
    let machine = Machine::new(3);
    machine.run(&["claim", "2", "--for", "root"]);

    machine.renumber(&["GPU-0", "GPU-2", "GPU-1"]);
    let report = machine.report();

    assert_eq!(report["gpus"][1]["claimed_by"], "root", "{report}");
    assert_eq!(report["gpus"][2]["claimed_by"], Value::Null, "{report}");
}

#[test]
fn inside_a_container_a_missing_lease_directory_is_not_created() {
    let fresh = Machine::bare(2);
    let bound = Machine::new(2);
    let in_container = |machine: &Machine| {
        machine
            .command(&["status"])
            .env("APPTAINER_CONTAINER", "/images/torch.sif")
            .output()
            .unwrap()
    };

    let refused = in_container(&fresh);
    let allowed = in_container(&bound);

    assert_eq!(refused.status.code(), Some(1));
    assert!(
        stderr(&refused).contains("inside a container"),
        "{}",
        stderr(&refused)
    );
    assert!(!fresh.leases().exists());
    assert!(allowed.status.success(), "{}", stderr(&allowed));
}
