---
name: gpu-lease
description: Claim NVIDIA GPUs on the PGL js0?? servers (js029, js031 and the like) with `gpu-lease` before any GPU work, so that jobs never land on a GPU that someone else uses. Use this skill whenever you start, queue or script anything that touches a GPU on these hosts, such as torch, JAX or CUDA training and inference, a vLLM server, a sweep over several GPUs, or a launcher that sets CUDA_VISIBLE_DEVICES. Also use it to see which GPUs are free and who uses them, and to manage claims, reservations, the shared lease directory and its audit log. Do not use it for the Slurm partitions `gpu` and `gpuh200`, which go through Slurm.
---

# gpu-lease

`gpu-lease` hands out whole NVIDIA GPUs on a shared machine. Checking `nvidia-smi` and then launching is a race: two jobs that look at the same moment both take the same free GPU. `gpu-lease` checks and claims inside one lock. A GPU is free to you when it has no lease, the driver reports no compute process on it, and the lab's policy leaves it to you.

Every user on a machine shares one lease directory, so all users' leases see each other. The kernel drops a lease when the process that holds it exits, so a crash never leaves a stale lease.

## Rules

- GPU work on these hosts MUST go through `gpu-lease run` or `gpu-lease acquire`. You MUST NOT pick GPUs from `nvidia-smi` or set `CUDA_VISIBLE_DEVICES` by hand, because another job can take the same GPU in between.
- If nothing is free, you MUST NOT launch anyway. Wait with `--wait` or ask for fewer GPUs. If neither works, ask the user.
- You MUST NOT pass `--allow-reserved` or `--ignore-claims` unless the user explicitly asks for it. Both take GPUs that someone set aside, and every override goes to a lab-wide audit log. When the user does ask, pass their reason as `--reason TEXT`, so that the log says why. `--ignore-claims` requires it.
- Inside a container, such as Apptainer or Docker, the host's lease directory MUST be bound in, as with `apptainer exec --bind /scratch`. Otherwise, run `gpu-lease` on the host. A lease in a directory private to the container protects nothing.
- Scripts MUST read `gpu-lease status --json`. The table is for people, and its layout can change.

## Run a Job

```sh
gpu-lease run -n 1 -- python3 train.py                            # 1 GPU for the job's lifetime
gpu-lease run -n 2 --wait 3600 -- python3 train.py                # wait up to an hour for 2 GPUs
gpu-lease run --gpu 5,3 -- torchrun --nproc-per-node 2 train.py   # exactly GPUs 5 and 3, in order
gpu-lease run --up-to 4 -- ./launcher {gpus}                      # as many as are free, at most 4
```

`run` claims the GPUs, then replaces itself with the command, so the lease lasts exactly as long as the job. The job gets these variables:

- `CUDA_VISIBLE_DEVICES`, set to the leased GPUs, so torch sees them as `cuda:0..N-1`. If the command contains `{gpus}`, the physical indices replace it instead and `CUDA_VISIBLE_DEVICES` is left alone. That form is for launchers that set it per worker. You MUST NOT mix the two forms, since that remaps the devices twice.
- `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA numbers GPUs as `nvidia-smi` does.
- `GPU_LEASE_IDS`, the physical indices, in both forms.

Other flags of `run` and `acquire`:

- `--wait SECONDS` retries until GPUs free up, and `--wait inf` waits for good. The default, 0, fails at once with exit status 1.
- `--prefer 6,7` tries those GPUs first, then any other free GPU.
- `--all` takes every free GPU.
- `--note TEXT` labels the lease in `status`.

### Snakemake

With the `local-gpu` executor, wrap the whole run:

```sh
gpu-lease run -n 4 --wait inf -- snakemake --executor local-gpu --jobs 4 ...
```

The executor takes its GPUs from the `CUDA_VISIBLE_DEVICES` that `run` sets, and gives each job its own. The lease ends with Snakemake, so it never needs a release and cannot expire mid-run. The executor's own locks live in `/tmp/snakemake-local-gpu-$USER`, so it MUST NOT run without a lease: it would see other users' leased GPUs as free. Its `--local-gpu-lock-dir` MUST NOT point at the lease directory, or it waits forever on your own lease.

## Hold GPUs Without a Job

Use `acquire` for work that `run` cannot wrap, such as a server started in the background. It prints the leased indices on standard output.

```sh
GPUS=$(gpu-lease acquire -n 2 --hours 24 --note "vllm server") || exit 1
CUDA_VISIBLE_DEVICES=$GPUS CUDA_DEVICE_ORDER=PCI_BUS_ID nohup vllm serve ... &
gpu-lease renew "$GPUS" --hours 24   # push the expiry back
gpu-lease release "$GPUS"            # when the work is done
```

An `acquire` lease expires after 12 hours unless `--hours` changes it. `--pid PID` ties the lease to a running process instead. `release --all` frees all your leases except those tied to jobs that still run outside your own process tree. Only the owner of a lease, or root, can release it.

`release` exits 1 when a GPU you named stays held, as by another user's lease or a holder that cannot be stopped. A GPU without a lease counts as released. `renew` exits 1 when a lease you named was not extended, so a script can stop before its GPUs expire under it. With `--all`, both skip leases tied to running jobs and still exit 0.

## Check What Is Free

```sh
gpu-lease status          # a table of state, user, age, memory, utilization and command
gpu-lease status --json   # the same, for scripts
gpu-lease status --json | jq '.free | length'
```

States are `free`, `leased`, `busy` (a process runs without a lease), `reserved`, `claimed` (kept for another user) and `unusable` (the driver reports a problem with the GPU, MIG is on, or you cannot open its lock file; the details say what). The table's footer counts the GPUs free to you. In the JSON, `.free` lists them. Each entry of `.gpus` holds `state`, `lease`, `processes`, `reserved`, `claimed_by` and `problem`.

## Claims and Reservations

The lease directory holds one policy for the whole machine. `reserve` keeps GPUs from everyone, and `claim` keeps GPUs for one user. A new machine reserves and claims nothing. You SHOULD change the policy only when the user asks, because it changes what every lab member can use.

```sh
gpu-lease claim 4-7 --for alice
gpu-lease unclaim 4-7
gpu-lease reserve 0 --note "maintenance"
gpu-lease unreserve 0
```

The audit log in the lease directory records every policy change, and every lease's start, renewal and end. A lease's start lists the reservations and claims it overrode. `references/admin.md` has the format.

## When Something Fails

| Message | What to do |
| --- | --- |
| `wanted 2 GPU(s), 1 free. Nothing claimed` | Too few GPUs are free. Retry with `--wait` or ask for fewer GPUs. |
| `GPU 0 is reserved (...)` or `GPU 4 is claimed by alice` | `--gpu` named a GPU set aside for others. Pick another, or ask the user. |
| `--reason explains --ignore-claims or --allow-reserved` | `--reason` came without a flag that overrides the policy. Drop it. |
| `GPU 3 is unusable: ...` | `--gpu` named a GPU that is broken or closed to you. Pick another, or ask the user. |
| `cannot load NVML` | This host has no NVIDIA driver. |
| `missing inside a container` | The host's lease directory is not bound in. Bind it, or run `gpu-lease` on the host. |
| `cannot create it` or `you cannot write to it` | The lease directory is missing or closed to you. The message names who can fix it. Read `references/admin.md`. |

Jobs started with Jacob Schreiber's older Python `gpu-lease` keep their leases in `~/.gpu-leases`, which this tool does not read. They count as `busy` once their processes run.

To install `gpu-lease`, or to set up or inspect the lease directory, read `references/admin.md`.
