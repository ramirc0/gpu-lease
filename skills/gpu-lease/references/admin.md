# gpu-lease Administration

## Install

From the root of the `pgl-utils` repository:

```sh
cargo install --locked --path crates/gpu-lease
```

On the js hosts, `/home` is CephFS. If cargo hangs while it reads `~/.cargo/registry`, build with its cache on local disk:

```sh
CARGO_HOME=/scratch/$USER/cargo cargo install --locked --path crates/gpu-lease --root ~/.cargo
```

## The Lease Directory

Every user on a machine MUST resolve the same lease directory, or their leases do not see each other. `gpu-lease` uses `GPU_LEASE_DIR` if it is set. Otherwise, it uses `/var/lib/gpu-lease` if that exists, and else creates `/scratch/gpu-lease` with mode 1777. You SHOULD set `GPU_LEASE_DIR` only for tests.

An admin sets up the canonical directory once per machine:

```sh
sudo install -d -m 1777 /var/lib/gpu-lease            # open to every user
sudo install -d -m 3770 -g GROUP /var/lib/gpu-lease   # open to one group
```

Every `gpu-lease` switches to `/var/lib/gpu-lease` as soon as it exists. Create it while no leases are held, since leases in `/scratch/gpu-lease` stop counting.

## Files

| File | Holds |
| --- | --- |
| `GPU-<uuid>.lock` | One per GPU. A lease is an `flock` on it, and the file records the lease as JSON. |
| `.lock` | The lock that serializes every check-and-claim. |
| `policy.json` | Reservations and claims, such as `{"reserved": {"0": "maintenance"}, "claims": {"4": "alice"}}`. Without it, GPU 0 is reserved. |
| `audit.log` | One line per policy change or claim override, with the time and the user. |

`gpu-lease` creates every file with mode 0666, so the directory's mode alone decides who takes part. The directory is sticky, so users cannot delete each other's files.

## Holder Processes

Each leased GPU has a `gpu-lease __hold` process that keeps its lock. `release` sends that process SIGTERM. Killing a holder by hand frees its GPU, so `pkill gpu-lease` frees all of your leases at once.

## Settings for One Caller

- `GPU_LEASE_RESERVED=0,1` replaces the reservations for that caller.
- `NO_COLOR=1` turns off color in the status table.
