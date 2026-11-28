# Changelog

All notable changes to `gpu-lease` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Inside a container, `gpu-lease` refuses to create a missing lease directory, since one made there would be private to the container.
- `policy.json.bak` keeps the policy before the last change, and `gpu-lease` reads it when `policy.json` was cut short. Before, a cut-short policy stopped every command on the host.
- A GPU whose lock file a user cannot open shows as `unusable` in `status`, with who can fix it, and claims skip it. Before, the error stopped the whole command.
- Each command opens up files of the lease directory that lack `rw-rw-rw-`, when their owner or root runs it.
- An error that names the mode, the owner and the fix when the lease directory is closed to the caller.
- The audit log records every lease's start, renewal and end, with who released it or why it ended. A lease that takes a reserved GPU, through `--allow-reserved` or `GPU_LEASE_RESERVED`, lists that reservation in its start, with `--reason` when given.

### Changed

- `policy.json` names GPUs by UUID, so a claim or reservation stays with its card when the driver renumbers the GPUs. Commands still take indices.
- `release` exits 1 when a GPU stays held that should not: another user's lease, a holder that cannot be stopped, or an index the machine lacks. `renew` exits 1 when a named lease was not extended. Before, both exited 0 whatever happened.
- A GPU with MIG enabled, or one the driver reports an error for, shows as `unusable` and is never leased, while the other GPUs keep working. Before, either stopped every command.
- The audit log is one JSON object per line, with local time, host, user, GPU and event, in a file per month such as `audit-2026-11.log`. `audit.log` and its text lines are no longer written.
- Leases list the reservations and claims they overrode under `overrides`, in place of `overrode`. This changes `status --json`.
- The lease directory is fixed when `gpu-lease` is built, from `GPU_LEASE_DIR`, and defaults to `/scratch/gpu-lease`.
- `gpu-lease` has its own repository, `ramirc0/gpu-lease`, with the crate at its root. Install from a clone with `cargo install --locked --path .`.

### Removed

- The default reservation of GPU 0. A machine without a `policy.json` reserves nothing, and `gpu-lease reserve 0` brings it back.
- `GPU_LEASE_DIR` at run time, outside debug builds, and the search for `/var/lib/gpu-lease`.

### Fixed

- `--hours` must be above 0 and fit a timestamp. Before, 0 or a negative value made a lease that expired at once, after `acquire` had printed its GPUs.
- A GPU list that names more than 1024 GPUs is refused. Before, a typo such as `0-4000000000` took minutes and gigabytes.
- A caller that waits across an upgrade of `gpu-lease` still starts its holders. Before, it failed just after winning its GPUs.

### Security

- `gpu-lease` no longer follows symbolic links in the lease directory, so a link planted there cannot make another user's `gpu-lease` change the file it points to.

## [0.1.0] - 2026-11-26

### Added

- `status`, `acquire`, `release` and `run`, with the commands of Jacob Schreiber's Python `gpu-lease`. `acquire` prints the same indices, and `status` ends with the same `N free:` line.
- One lease directory that every user on a machine shares: `GPU_LEASE_DIR` if set, else `/var/lib/gpu-lease` if it exists, else `/scratch/gpu-lease`.
- Leases as per-GPU `flock` locks held by a background process, so a crashed job never leaves a stale lease. Each GPU of a lease can be released alone.
- `renew` to extend a lease that `acquire` took.
- `status --json` for scripts, and a status table that shows the user, memory, utilization and command of each GPU.
- `--wait` to retry until GPUs free up, and `--gpu` and `--prefer` to pick GPUs.
- Claims and reservations shared through `policy.json`, with `claim`, `unclaim`, `reserve` and `unreserve`. `--ignore-claims --reason` takes a claimed GPU, and `audit.log` records every policy change and override.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID` in the environment of jobs that `run` starts, so CUDA numbers GPUs as `nvidia-smi` does.
- Refusal of GPUs with MIG enabled, since leases cover whole GPUs.

[Unreleased]: https://github.com/ramirc0/gpu-lease/compare/gpu-lease-v0.1.0...HEAD
[0.1.0]: https://github.com/ramirc0/gpu-lease/releases/tag/gpu-lease-v0.1.0
