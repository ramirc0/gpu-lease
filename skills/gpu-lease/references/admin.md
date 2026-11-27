# gpu-lease Administration

## Install

From GitHub, as a collaborator on the private repository:

```sh
CARGO_NET_GIT_FETCH_WITH_CLI=true cargo install --locked --git ssh://git@github.com/ramirc0/pgl-utils.git gpu-lease
```

`CARGO_NET_GIT_FETCH_WITH_CLI` makes cargo clone with `git`, so your SSH setup works. Add `--tag gpu-lease-v0.1.0` to pin a release. From a clone, run this at its root instead:

```sh
cargo install --locked --path crates/gpu-lease
```

On the js hosts, `/home` is CephFS. If cargo hangs while it reads `~/.cargo/registry`, put its cache on local disk with `CARGO_HOME=/scratch/$USER/cargo`, and add `--root ~/.cargo` so the binary still lands in `~/.cargo/bin`.

## The Lease Directory

Every user on a machine MUST run a build with the same lease directory, or their leases do not see each other. The directory is fixed when `gpu-lease` is built, from `GPU_LEASE_DIR`, and defaults to `/scratch/gpu-lease`. `gpu-lease status` shows it. Release builds ignore `GPU_LEASE_DIR` at run time. Debug builds honor it, so that tests can use their own.

To build for another directory, such as one an admin made:

```sh
GPU_LEASE_DIR=/var/lib/gpu-lease cargo install --locked --path crates/gpu-lease
```

A missing directory is created on first use, world-writable and sticky like `/tmp`. An admin can create it instead, to admit one group:

```sh
sudo install -d -m 3770 -g GROUP /var/lib/gpu-lease
```

Moving to a new directory MUST happen while no leases are held, since leases in the old one stop counting.

## Files

| File | Holds |
| --- | --- |
| `GPU-<uuid>.lock` | One per GPU. A lease is an `flock` on it, and the file records the lease as JSON. |
| `.lock` | The lock that serializes every check-and-claim. |
| `policy.json` | Reservations and claims by GPU UUID, such as `{"reserved": {"GPU-2890ceee-…": "maintenance"}, "claims": {"GPU-6393ad35-…": "alice"}}`, so each stays with its card when the driver renumbers the GPUs. `gpu-lease status --json` lists the UUIDs. Without the file, nothing is reserved or claimed. |
| `policy.json.bak` | The policy before the last change. When `policy.json` was cut short, as by a writer that was killed, `gpu-lease` reads this instead. |
| `audit-<year>-<month>.log` | The audit log, one file per month. See below. |

`gpu-lease` creates every file with mode 0666, so the directory's mode alone decides who takes part. A file left without `rw-rw-rw-`, as by a process killed while it made the file, is opened up by the next command its owner or root runs. The directory is sticky, so users cannot delete each other's files.

`gpu-lease` never follows a symbolic link in the lease directory, since anyone can write there. A link in place of a lock file makes that GPU `unusable` until its owner or root deletes the link.

## Audit Log

Each line of `audit-<year>-<month>.log` is one JSON object about one GPU. Every line has these fields:

| Field | Holds |
| --- | --- |
| `time` | Local time with its offset, such as `2026-11-26T23:41:07-05:00`. |
| `host` | The machine. |
| `user` | The lease's owner in a lease event. Who made the change in a policy event. |
| `gpu`, `uuid` | The GPU's index at that time, and its UUID. |
| `event` | One of the events below. |

| `event` | Meaning | Further fields |
| --- | --- | --- |
| `start` | A lease began. | `job` is the PID whose exit ends it, or `expires` is when it ends. `note` and `cmd` say what it is for. `overrides` lists the reservations and claims it took, each with its `reason`. |
| `renew` | A lease's expiry moved. | `by` is who moved it, and `expires` the new time. |
| `end` | A lease ended. | `cause` is `job_exited`, `expired`, `released` or `replaced`. `by` is who released it. `held_seconds` is how long it lasted. |
| `claim` | A GPU is kept for one user. | `owner` is that user. |
| `unclaim` | A claim was removed. | |
| `reserve` | A GPU left every user's pool. | `note` is why. |
| `unreserve` | A GPU returned to the pool. | |

A field that does not apply is `null`. `replaced` marks a holder whose claim never finished, so it has no `start`. A holder that is killed, as by `pkill` or a reboot, writes no `end`. The next `start` on that GPU bounds such a lease.

```sh
jq -c 'select(.event == "start" and .overrides != [])' /scratch/gpu-lease/audit-*.log
duckdb -c "SELECT user, sum(held_seconds) / 3600 AS gpu_hours
           FROM read_json('/scratch/gpu-lease/audit-*.log')
           WHERE event = 'end' GROUP BY user"
```

Writers append each line in one write and take no lock. `gpu-lease` never deletes a log file.

## Holder Processes

Each leased GPU has a `gpu-lease __hold` process that keeps its lock. `release` sends that process SIGTERM. Killing a holder by hand frees its GPU, so `pkill gpu-lease` frees all of your leases at once.

## Settings for One Caller

- `GPU_LEASE_RESERVED=0,1` replaces the reservations for that caller. A lease that takes a GPU the shared policy reserves still goes to the audit log.
- `NO_COLOR=1` turns off color in the status table.
