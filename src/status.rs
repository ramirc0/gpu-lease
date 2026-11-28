//! What `status` shows: a table for people and JSON for scripts.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value, json};

use crate::Caller;
use crate::gpu::Gpu;
use crate::lease::{self, GpuState, State, now};
use crate::policy::Policy;
use crate::process;

/// The widest a command line of an unleased process gets in the table.
const COMMAND_WIDTH: usize = 60;

/// The word for what a GPU is doing.
pub fn name(state: &GpuState) -> &'static str {
    match state {
        GpuState::Leased(_) => "leased",
        GpuState::Reserved(_) => "reserved",
        GpuState::Busy(_) => "busy",
        GpuState::Claimed(_) => "claimed",
        GpuState::Unusable(_) => "unusable",
        GpuState::Free => "free",
    }
}

/// Every GPU, its lease, its policy and the processes on it, for scripts.
pub fn json(caller: &Caller, dir: &Path, gpus: &[Gpu], policy: &Policy, state: &State) -> Value {
    let gpus: Vec<Value> = gpus
        .iter()
        .map(|gpu| {
            let doing = &state[&gpu.index];
            let lease = match doing {
                GpuState::Leased(lease) => json!(lease),
                _ => Value::Null,
            };
            let problem = match doing {
                GpuState::Unusable(why) => json!(why),
                _ => Value::Null,
            };
            let processes: Vec<Value> = gpu
                .processes
                .iter()
                .map(|&pid| {
                    json!({"pid": pid, "user": process::owner(pid),
                        "command": process::command(pid)})
                })
                .collect();
            json!({
                "index": gpu.index,
                "uuid": gpu.uuid,
                "name": gpu.name,
                "memory": gpu.memory,
                "utilization": gpu.utilization,
                "state": name(doing),
                "lease": lease,
                "reserved": policy.reserved.get(&gpu.uuid),
                "claimed_by": policy.claims.get(&gpu.uuid),
                "problem": problem,
                "processes": processes,
            })
        })
        .collect();
    json!({
        "host": caller.host,
        "user": caller.user,
        "dir": dir.display().to_string(),
        "gpus": gpus,
        "free": lease::free(state),
    })
}

/// The status table for people: a title line, one row per GPU, and a footer
/// that counts the free GPUs.
///
/// Scripts written for the Python `gpu-lease` grep the footer with
/// `^[0-9]+ free` and count rows that hold a lease's note, so a row keeps its
/// note whole and the footer keeps its form and color.
pub fn table(
    caller: &Caller,
    dir: &Path,
    gpus: &[Gpu],
    policy: &Policy,
    state: &State,
    color: bool,
) -> String {
    let rows: Vec<Row> = gpus
        .iter()
        .map(|gpu| row(caller, gpu, policy, &state[&gpu.index]))
        .collect();
    let header = Row {
        cells: ["GPU", "STATE", "USER", "SINCE", "MEMORY", "UTIL"].map(String::from),
        details: "DETAILS".into(),
        paint: Paint::Bold,
    };
    let mut widths = [0; 6];
    for row in std::iter::once(&header).chain(&rows) {
        for (width, cell) in widths.iter_mut().zip(&row.cells) {
            *width = (*width).max(cell.chars().count());
        }
    }

    let mut lines = vec![title(caller, dir, gpus), String::new()];
    for row in std::iter::once(&header).chain(&rows) {
        let is_header = row.paint == Paint::Bold;
        let paint = |text: String, painted: bool| {
            if painted && color {
                row.paint.apply(&text)
            } else {
                text
            }
        };
        let mut line = String::new();
        for (i, (cell, width)) in row.cells.iter().zip(widths).enumerate() {
            line.push_str(&paint(format!("{cell:width$}  "), is_header || i == 1));
        }
        line.push_str(&paint(row.details.clone(), is_header));
        lines.push(line.trim_end().to_string());
    }
    let free = lease::free(state);
    let listed = if free.is_empty() {
        "none".to_string()
    } else {
        free.iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    lines.push(String::new());
    lines.push(format!("{} free: {listed}", free.len()));
    lines.join("\n") + "\n"
}

/// The machine, its GPU models and the lease directory.
fn title(caller: &Caller, dir: &Path, gpus: &[Gpu]) -> String {
    let mut models: BTreeMap<&str, usize> = BTreeMap::new();
    for gpu in gpus {
        *models.entry(gpu.name.as_str()).or_default() += 1;
    }
    let models: Vec<String> = models
        .iter()
        .map(|(model, count)| format!("{count} × {model}"))
        .collect();
    format!(
        "{}: {}, leases in {}",
        caller.host,
        models.join(", "),
        dir.display()
    )
}

/// One GPU's line of the table.
struct Row {
    cells: [String; 6],
    details: String,
    paint: Paint,
}

/// The ANSI color of a row's state.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Paint {
    Bold,
    Green,
    Cyan,
    Yellow,
    Red,
    Magenta,
    Dim,
}

impl Paint {
    fn apply(self, text: &str) -> String {
        let code = match self {
            Paint::Bold => 1,
            Paint::Green => 32,
            Paint::Cyan => 36,
            Paint::Yellow => 33,
            Paint::Red => 31,
            Paint::Magenta => 35,
            Paint::Dim => 2,
        };
        format!("\x1b[{code}m{text}\x1b[0m")
    }
}

fn row(caller: &Caller, gpu: &Gpu, policy: &Policy, doing: &GpuState) -> Row {
    let none = || "-".to_string();
    let (user, since, details, paint) = match doing {
        GpuState::Leased(Some(lease)) => {
            let user = if lease.host == caller.host {
                lease.user.clone()
            } else {
                format!("{}@{}", lease.user, lease.host)
            };
            let purpose = [&lease.note, &lease.cmd]
                .into_iter()
                .flatten()
                .find(|s| !s.is_empty())
                .map_or("?", String::as_str);
            let ends = match (lease.job, lease.expires_at) {
                (Some(job), _) => format!(" (ends with PID {})", job.pid),
                (None, Some(at)) => format!(" (expires in {})", span(at - now())),
                (None, None) => String::new(),
            };
            let overrode: String = lease
                .overrides
                .iter()
                .map(|taken| format!(" (overrode {taken})"))
                .collect();
            let mine = lease.uid == caller.uid && lease.host == caller.host;
            let paint = if mine { Paint::Cyan } else { Paint::Yellow };
            (
                user,
                span(now() - lease.acquired_at),
                format!("{purpose}{ends}{overrode}"),
                paint,
            )
        }
        GpuState::Leased(None) => (none(), none(), "details unavailable".into(), Paint::Yellow),
        GpuState::Busy(pids) => {
            let mut owners: Vec<String> = Vec::new();
            for &pid in pids {
                let owner = process::owner(pid).unwrap_or_else(|| "?".into());
                if !owners.contains(&owner) {
                    owners.push(owner);
                }
            }
            let first = pids[0];
            let command = process::command(first).unwrap_or_else(|| "?".into());
            let mut details = format!("PID {first}: {}", clip(&command, COMMAND_WIDTH));
            if pids.len() > 1 {
                details.push_str(&format!(", +{} more", pids.len() - 1));
            }
            (owners.join(","), none(), details, Paint::Red)
        }
        GpuState::Reserved(note) => (none(), none(), note.clone(), Paint::Dim),
        GpuState::Claimed(owner) => (owner.clone(), none(), String::new(), Paint::Magenta),
        GpuState::Unusable(why) => (none(), none(), why.clone(), Paint::Red),
        GpuState::Free => {
            let mine = policy.claims.get(&gpu.uuid) == Some(&caller.user);
            let details = if mine { "claimed for you" } else { "" };
            (none(), none(), details.to_string(), Paint::Green)
        }
    };
    let memory = gpu.memory.map_or_else(none, |memory| {
        let gib = |bytes: u64| bytes as f64 / f64::from(1 << 30);
        format!("{:.1}/{:.0} GiB", gib(memory.used), gib(memory.total))
    });
    let utilization = gpu.utilization.map_or_else(none, |u| format!("{u}%"));
    Row {
        cells: [
            gpu.index.to_string(),
            name(doing).to_string(),
            user,
            since,
            memory,
            utilization,
        ],
        details,
        paint,
    }
}

/// A span of seconds, coarsened for reading: `45s`, `12m`, `3h05m`, `2d04h`.
fn span(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    match s {
        0..60 => format!("{s}s"),
        60..3600 => format!("{}m", s / 60),
        3600..86400 => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
        _ => format!("{}d{:02}h", s / 86400, s % 86400 / 3600),
    }
}

/// `text` cut to `width` characters, ending in an ellipsis when cut.
fn clip(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_string();
    }
    let kept: String = text.chars().take(width - 1).collect();
    format!("{kept}…")
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;
    use crate::gpu::Memory;
    use crate::lease::Lease;
    use crate::policy::Override;

    fn caller() -> Caller {
        Caller {
            uid: 1000,
            user: "me".into(),
            host: "here".into(),
        }
    }

    fn gpus(n: u32) -> Vec<Gpu> {
        (0..n)
            .map(|index| Gpu {
                index,
                uuid: format!("GPU-{index}"),
                name: "Fake GPU".into(),
                memory: Some(Memory {
                    used: 3 << 30,
                    total: 16 << 30,
                }),
                utilization: Some(42),
                processes: Vec::new(),
                problem: None,
            })
            .collect()
    }

    fn lease(note: &str) -> Lease {
        Lease {
            user: "bob".into(),
            uid: 2000,
            host: "here".into(),
            holder: None,
            job: None,
            note: Some(note.into()),
            cmd: None,
            acquired_at: now() - 125.0,
            expires_at: Some(now() + 3700.0),
            overrides: Vec::new(),
        }
    }

    proptest::proptest! {
        #[test]
        fn any_lease_and_gpu_numbers_render(
            note in "\\PC{0,200}",
            acquired_at in proptest::num::f64::ANY,
            expires_at in proptest::option::of(proptest::num::f64::ANY),
            used in proptest::num::u64::ANY,
            total in proptest::num::u64::ANY,
            utilization in proptest::option::of(proptest::num::u32::ANY),
            color in proptest::bool::ANY,
        ) {
            let mut list = gpus(2);
            list[0].memory = Some(Memory { used, total });
            list[0].utilization = utilization;
            let mut taken = lease(&note);
            taken.acquired_at = acquired_at;
            taken.expires_at = expires_at;
            let state = State::from([(0, GpuState::Leased(Some(taken))), (1, GpuState::Free)]);
            let policy = Policy::default();

            let text = table(&caller(), Path::new("/l"), &list, &policy, &state, color);
            let _ = json(&caller(), Path::new("/l"), &list, &policy, &state);

            proptest::prop_assert!(text.ends_with("1 free: 1\n"), "{}", text);
        }
    }

    fn render(state: State, color: bool) -> String {
        let policy = Policy::default();
        table(
            &caller(),
            Path::new("/leases"),
            &gpus(4),
            &policy,
            &state,
            color,
        )
    }

    fn mixed() -> State {
        State::from([
            (0, GpuState::Reserved("maintenance".into())),
            (1, GpuState::Free),
            (
                2,
                GpuState::Leased(Some(lease("design (2026-impossible-designs)"))),
            ),
            (3, GpuState::Free),
        ])
    }

    #[test]
    fn the_footer_keeps_the_form_scripts_grep() {
        let text = render(mixed(), true);

        assert!(text.ends_with("\n\n2 free: 1,3\n"), "{text}");
    }

    #[test]
    fn a_lease_row_shows_who_since_when_and_until_when() {
        let text = render(mixed(), false);
        let row = text.lines().find(|line| line.starts_with('2')).unwrap();

        assert!(row.contains("leased"), "{row}");
        assert!(row.contains("bob"), "{row}");
        assert!(row.contains("2m"), "{row}");
        assert!(row.contains("3.0/16 GiB"), "{row}");
        assert!(row.contains("42%"), "{row}");
        assert!(
            row.ends_with("design (2026-impossible-designs) (expires in 1h01m)"),
            "{row}"
        );
    }

    #[test]
    fn a_long_note_stays_whole_on_one_row() {
        let note = format!("{} (my-project)", "x".repeat(200));
        let state = State::from([(0, GpuState::Leased(Some(lease(&note))))]);

        let policy = Policy::default();
        let text = table(&caller(), Path::new("/l"), &gpus(1), &policy, &state, false);

        assert_eq!(text.lines().filter(|line| line.contains(&note)).count(), 1);
    }

    #[test]
    fn color_marks_only_the_state_and_header() {
        let plain = render(mixed(), false);
        let colored = render(mixed(), true);

        assert!(!plain.contains('\x1b'));
        assert!(colored.contains("\x1b[32mfree"), "{colored}");
        assert!(colored.contains("\x1b[33mleased"), "{colored}");
        assert!(
            colored
                .lines()
                .last()
                .is_some_and(|line| !line.contains('\x1b'))
        );
    }

    #[test]
    fn an_unleased_process_shows_its_owner_and_a_clipped_command() {
        let mut child =
            process::spawned(Command::new("sh").args(["-c", "sleep 30; :", &"a".repeat(100)]));
        let mut list = gpus(1);
        list[0].processes = vec![child.id(), 1];
        let state = State::from([(0, GpuState::Busy(list[0].processes.clone()))]);

        let policy = Policy::default();
        let text = table(&caller(), Path::new("/l"), &list, &policy, &state, false);
        child.kill().unwrap();
        child.wait().unwrap();

        let row = text.lines().find(|line| line.starts_with('0')).unwrap();
        let me = process::owner(std::process::id()).unwrap();
        assert!(row.contains(&format!("{me},root")), "{row}");
        assert!(
            row.contains(&format!("PID {}: sh -c sleep 30; : aaa", child.id())),
            "{row}"
        );
        assert!(row.contains("…, +1 more"), "{row}");
    }

    #[test]
    fn claims_show_whose_they_are() {
        let policy = Policy {
            reserved: BTreeMap::new(),
            claims: BTreeMap::from([
                ("GPU-0".into(), "alice".into()),
                ("GPU-1".into(), "me".into()),
            ]),
        };
        let state = State::from([(0, GpuState::Claimed("alice".into())), (1, GpuState::Free)]);

        let text = table(&caller(), Path::new("/l"), &gpus(2), &policy, &state, false);

        let row = |gpu: char| text.lines().find(|line| line.starts_with(gpu)).unwrap();
        assert!(
            row('0').contains("claimed") && row('0').contains("alice"),
            "{text}"
        );
        assert!(row('1').ends_with("claimed for you"), "{text}");
        assert!(text.ends_with("1 free: 1\n"), "{text}");
    }

    #[test]
    fn a_lease_says_what_policy_it_overrode_and_why() {
        let mut taken = lease("urgent run");
        taken.overrides = vec![
            Override::Reservation {
                note: "maintenance".into(),
                reason: None,
            },
            Override::Claim {
                owner: "alice".into(),
                reason: "deadline".into(),
            },
        ];
        let state = State::from([(0, GpuState::Leased(Some(taken)))]);

        let text = table(
            &caller(),
            Path::new("/l"),
            &gpus(1),
            &Policy::default(),
            &state,
            false,
        );

        assert!(
            text.contains("urgent run (expires in 1h01m) (overrode the reservation \"maintenance\") (overrode alice's claim: deadline)"),
            "{text}"
        );
    }

    #[test]
    fn reservations_show_their_note() {
        let text = render(mixed(), false);
        let row = text.lines().find(|line| line.starts_with('0')).unwrap();

        assert!(
            row.contains("reserved") && row.ends_with("maintenance"),
            "{row}"
        );
    }

    #[test]
    fn spans_coarsen_with_length() {
        assert_eq!(span(-5.0), "0s");
        assert_eq!(span(59.9), "59s");
        assert_eq!(span(754.0), "12m");
        assert_eq!(span(3.0 * 3600.0 + 5.0 * 60.0), "3h05m");
        assert_eq!(span(2.0 * 86400.0 + 4.0 * 3600.0), "2d04h");
    }
}
