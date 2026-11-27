# gpu-lease

Claim NVIDIA GPUs on a shared machine so that concurrent jobs never land on the same GPU.

## Description

Checking `nvidia-smi` and then launching is a race. Two jobs that check within the same few seconds see the same free GPU and both take it. `gpu-lease` does the check and the claim inside one lock, so only one caller wins a GPU. A GPU is free when it has no lease and the NVIDIA driver reports no compute process on it. GPUs that the lab reserves or claims for someone else are skipped.

Every user on a machine shares one lease directory. A lease is an `flock` on the GPU's lock file there, held by a small background process. The kernel drops the lock when that process exits, so a crashed job never leaves a stale lease. Only the lease's owner, or root, can release it.

## Getting Started

### Dependencies

* Linux with an NVIDIA driver. `gpu-lease` loads `libnvidia-ml.so.1` when it runs.
* Rust 1.89 or newer, to build it.

### Installing

From GitHub, as a collaborator on the private repository:

```sh
CARGO_NET_GIT_FETCH_WITH_CLI=true cargo install --locked --git ssh://git@github.com/ramirc0/pgl-utils.git gpu-lease
```

`CARGO_NET_GIT_FETCH_WITH_CLI` makes cargo clone with `git`, so your SSH setup works. Add `--tag gpu-lease-v0.1.0` to pin a release. From a clone, run this at its root instead:

```sh
cargo install --locked --path crates/gpu-lease
```

The lease directory is fixed at build time, so every user on a machine must run a build with the same one. It defaults to `/scratch/gpu-lease`, which suits the PGL machines. To use another, set `GPU_LEASE_DIR` when you build:

```sh
GPU_LEASE_DIR=/var/lib/gpu-lease cargo install --locked --path crates/gpu-lease
```

A missing directory is created on first use, world-writable and sticky like `/tmp`. An admin can create it instead, to admit one group:

```sh
sudo install -d -m 3770 -g GROUP /var/lib/gpu-lease
```

### Executing program

```sh
gpu-lease status                                # what each GPU is doing
gpu-lease status --json                         # the same, for scripts
gpu-lease run -n 1 -- python3 train.py          # lease for the job's lifetime
gpu-lease run -n 2 -- launcher {gpus}           # pass the physical indices
GPUS=$(gpu-lease acquire -n 2 --note "design")  # lease without a process
gpu-lease release 1,2                           # or: gpu-lease release --all
gpu-lease claim 4-7 --for alice                 # keep GPUs for one user
gpu-lease reserve 0 --note "maintenance"        # keep GPUs from everyone
```

* `run` sets `CUDA_VISIBLE_DEVICES` to the leased GPUs, so torch sees them as `cuda:0..N-1`. With `{gpus}` in the command, it passes the physical indices and leaves `CUDA_VISIBLE_DEVICES` alone. Do not mix the two forms.
* An `acquire` lease expires after 12 hours. `--hours H` changes that, and `--pid PID` ties the lease to a process instead. `gpu-lease renew 1,2 --hours H` moves the expiry of a lease you hold.
* `release` exits 1 when a GPU you named stays held, as by another user's lease. `renew` exits 1 when a lease you named was not extended. A GPU without a lease counts as released.
* `--up-to N` claims as many free GPUs as it can, at most N. `--all` claims every free GPU.
* `--gpu 5,3` claims exactly those GPUs, in that order. `--prefer 6,7` tries those first, then any free GPU.
* `--wait SECONDS` keeps trying until GPUs free up, and `--wait inf` waits for good. The default, 0, fails at once.
* `--allow-reserved` also leases reserved GPUs, with an optional `--reason`. `GPU_LEASE_RESERVED=0,1` replaces the reservations for one caller.
* Inside a container, bind the host's lease directory in, as with `apptainer exec --bind /scratch`, or run `gpu-lease` on the host. A lease in a directory private to the container protects nothing, so `gpu-lease` refuses to create one there.
* `--ignore-claims --reason TEXT` takes GPUs that other users claimed.
* The audit log in the lease directory records every lease's start, renewal and end, and every change to claims or reservations. A lease's start lists the claims and reservations it overrode. Each month has its own file of JSON lines, such as `audit-2026-11.log`, which `jq` and DuckDB read:

```sh
jq -c 'select(.event == "start" and .overrides != [])' /scratch/gpu-lease/audit-*.log
duckdb -c "SELECT user, sum(held_seconds) / 3600 AS gpu_hours
           FROM read_json('/scratch/gpu-lease/audit-*.log')
           WHERE event = 'end' GROUP BY user"
```

## Help

```sh
gpu-lease --help
gpu-lease run --help
```

`gpu-lease` is not a scheduler. It cannot stop a job that ignores it, and it has no queue. Callers that `--wait` take GPUs in no set order.

## Authors

Christian Ramirez (christian.ramirez1@umassmed.edu)

## Version History

See [CHANGELOG.md](CHANGELOG.md).

## Acknowledgments

* Jacob Schreiber's Python `gpu-lease`. This tool keeps its commands and the output that scripts read: the indices that `acquire` prints and the `N free:` line of `status`.
* The lock design of `snakemake-executor-plugin-local-gpu`, and the multiuser design of [redhat-et/gpulease](https://github.com/redhat-et/gpulease).
