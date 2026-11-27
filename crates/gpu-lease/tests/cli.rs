//! End-to-end tests of `gpu-lease` and its holder processes, run against a
//! fake list of GPUs.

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
    fn new(gpus: u32) -> Machine {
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
                json!({"index": index, "uuid": format!("GPU-{index}"), "processes": pids})
            })
            .collect();
        fs::write(
            self.tmp.path().join("gpus.json"),
            Value::from(list).to_string(),
        )
        .unwrap();
    }

    fn leases(&self) -> PathBuf {
        self.tmp.path().join("leases")
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut cmd = Command::new(BIN);
        cmd.args(args)
            .env("GPU_LEASE_DIR", self.leases())
            .env("GPU_LEASE_FAKE_GPUS", self.tmp.path().join("gpus.json"))
            .env_remove("GPU_LEASE_RESERVED")
            .env_remove("CUDA_VISIBLE_DEVICES")
            .env_remove("CUDA_DEVICE_ORDER");
        cmd
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }

    fn status(&self) -> String {
        stdout(&self.run(&["status"]))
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
    let leased = format!("GPU 1: leased by {}, design (0 min ago)", me());
    assert!(machine.status().contains(&leased), "{}", machine.status());

    let release = machine.run(&["release", "1"]);
    assert!(
        stderr(&release).contains("GPU 1: released"),
        "{}",
        stderr(&release)
    );
    assert!(machine.status().contains("GPU 1: free"));
}

#[test]
fn releasing_one_gpu_of_a_lease_keeps_the_others() {
    let machine = Machine::new(3);
    let out = machine.run(&["acquire", "-n", "2", "--hours", "0.01"]);
    assert_eq!(stdout(&out), "1,2\n");

    let release = machine.run(&["release", "1"]);
    let status = machine.status();
    machine.run(&["release", "--all"]);

    assert!(
        stderr(&release).contains("GPU 1: released"),
        "{}",
        stderr(&release)
    );
    assert!(status.contains("GPU 1: free"), "{status}");
    assert!(status.contains("GPU 2: leased"), "{status}");
}

#[test]
fn run_holds_the_gpu_while_its_job_runs_and_lets_go_after() {
    let machine = Machine::new(3);
    let script = format!("{BIN} status; echo CVD=$CUDA_VISIBLE_DEVICES ORDER=$CUDA_DEVICE_ORDER");

    let out = machine.run(&["run", "--", "sh", "-c", &script]);

    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains(&format!("GPU 1: leased by {}, sh -c", me())),
        "{text}"
    );
    assert!(text.contains("CVD=1 ORDER=PCI_BUS_ID"), "{text}");
    assert!(eventually(|| machine.status().contains("GPU 1: free")));
}

#[test]
fn a_lease_ends_soon_after_its_command_fails_to_start() {
    let machine = Machine::new(3);

    let out = machine.run(&["run", "--", "/nonexistent/job"]);

    assert_eq!(out.status.code(), Some(1));
    assert!(stderr(&out).contains("cannot run /nonexistent/job"));
    assert!(eventually(|| machine.status().contains("GPU 1: free")));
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
    assert!(eventually(|| machine.status().contains("GPU 1: leased")));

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
    assert!(eventually(|| machine.status().contains("GPU 1: free")));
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
    assert!(eventually(|| machine.status().contains("GPU 1: leased")));
    machine.run(&["acquire", "--hours", "0.01"]);

    let all = machine.run(&["release", "--all"]);
    let named = machine.run(&["release", "1"]);
    let still_running = job.try_wait().unwrap().is_none();
    job.kill().unwrap();
    job.wait().unwrap();

    let text = stderr(&all);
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
    assert!(machine.status().contains("GPU 1: leased"));
    sleeper.wait().unwrap();

    assert!(eventually(|| machine.status().contains("GPU 1: free")));
}

#[test]
fn an_acquired_lease_expires() {
    let machine = Machine::new(2);

    machine.run(&["acquire", "--hours", "0.0003"]);
    assert!(machine.status().contains("GPU 1: leased"));

    assert!(eventually(|| machine.status().contains("GPU 1: free")));
}

#[test]
fn reserved_and_busy_gpus_are_skipped() {
    let machine = Machine::new(3);
    machine.set_processes(3, &[(1, 4242)]);

    let out = machine.run(&["acquire", "--hours", "0.01"]);
    let status = machine.status();
    machine.run(&["release", "--all"]);

    assert_eq!(stdout(&out), "2\n");
    assert!(status.contains("GPU 0: reserved, never leased"), "{status}");
    assert!(
        status.contains("GPU 1: in use by another job (PID 4242)"),
        "{status}"
    );
}

#[test]
fn a_short_claim_takes_nothing_and_says_why() {
    let machine = Machine::new(3);

    let out = machine.run(&["acquire", "-n", "3"]);

    assert_eq!(out.status.code(), Some(1));
    assert!(stderr(&out).contains("wanted 3 GPU(s), 2 free. Nothing claimed"));
    assert!(machine.status().ends_with("2 free: 1,2\n"));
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
    machine.status();
    let path = machine.leases().join("GPU-1.lock");
    let held: File = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .unwrap();
    held.lock().unwrap();
    let theirs = json!({"user": "someone", "uid": Uid::current().as_raw() + 1, "host": nix::unistd::gethostname().unwrap().to_string_lossy(),
        "holder": null, "job": null, "note": "planted", "cmd": null,
        "acquired_at": 0.0, "expires_at": null});
    fs::write(&path, theirs.to_string()).unwrap();

    let status = machine.status();
    let release = machine.run(&["release", "1"]);

    assert!(
        status.contains("GPU 1: leased by someone, planted"),
        "{status}"
    );
    assert!(stderr(&release).contains("GPU 1: held by someone, not released"));
    drop(held);
}

#[test]
fn renew_moves_the_expiry_of_an_acquired_lease() {
    let machine = Machine::new(2);
    machine.run(&["acquire", "--hours", "0.0003"]);

    let renew = machine.run(&["renew", "1", "--hours", "0.01"]);
    thread::sleep(Duration::from_millis(2500));
    let status = machine.status();
    machine.run(&["release", "--all"]);

    assert!(
        stderr(&renew).contains("GPU 1: renewed"),
        "{}",
        stderr(&renew)
    );
    assert!(status.contains("GPU 1: leased"), "{status}");
}

#[test]
fn renew_leaves_a_lease_that_ends_with_its_process() {
    let machine = Machine::new(2);

    let out = machine.run(&["run", "--", BIN, "renew", "--all"]);

    assert!(
        stderr(&out).contains("GPU 1: ends with its process, so it has no expiry to renew"),
        "{}",
        stderr(&out)
    );
}
