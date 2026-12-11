# Volatile HCCL checkpoint for a single-NPU vLLM engine

On the dedicated 200 Docker/CRIU test runtime, run from this directory:

```
python3 run_mini.py                       # external disk file
python3 run_mini.py --backup-device 7     # engine on 6; keeper on 7
```

For a one-shot, volatile process image, use
`python3 run_mini.py --backup-device 7 --ram-image`. This requires a shared /dev/shm
tmpfs visible to the host, Docker and containerd, with 8 GiB free. The private CRIU
image is released after the restored engine exits successfully. Failed trials may retain
a temporary image for diagnosis. Keep the default image location when the CRIU files
must survive the run.

Both commands run the same Qwen2-500M request, checkpoint the whole engine container,
restore it and verify eight greedy token IDs. The host creates an isolated trial under
`/mnt/nvme2/r034-peer-trials/`. The optional keeper lives outside the checkpoint's
process tree. Only CRIU images and small control records go to disk in peer mode. The
host checks the device mask before releasing the restore gate. The engine checks the
device nodes before restoring the device context, then runs a synchronized tensor sum
after restoring the payload and before decoding. The driver requires a device_check_pass
record as well as successful generation. Existing engine/driver, CPU-memory and CRIU
prerequisites still apply.

A private Unix socket exchanges control metadata. Protocol 3 uses HcclSend and HcclRecv
on a fresh two-rank communicator. Adjacent device allocations are joined without
spanning gaps, then split into regions of at most 128 MiB. The engine transfers each
region directly to or from its original device address. The stream synchronizes every 16
regions and at completion. The keeper stores one copy and checks the key, card, size,
region lengths and layout. Capacity must cover the payload plus a 1 GiB reserve. Payload
bytes are not read back for verification. Use a new keeper for protocol 3. Existing
protocol 2 keepers require their original client. It is volatile: resetting the keeper,
its card or the host invalidates that snapshot. Use disk when durable recovery is
required.

The one-shot command removes its own keeper after validation. Use `--keep-backup` to
leave it running after success. Its container name and directory are printed.
`--keeper-dir DIR` reuses an already-running keeper. The operator owns that keeper's
lifetime. Removing that named keeper invalidates every snapshot it holds.

The peer data path in `hccl_vault.py` accepts quiescent, ordered device ranges. The
tested workload is single-engine vLLM; the multi-process RL save driver is a separate
integration. Do not apply the single-engine measurements to C01.

### Optional process-local transparent huge page control

Pass `--env MINI_DISABLE_THP=1` to `run_mini.py` to disable transparent huge pages for
the test engine before importing vLLM. The host policy stays unchanged. This can reduce
the number of resident anonymous pages captured by CRIU on hosts with THP enabled. It
does not discard mapped data or filter pages by content. The engine checks the setting
at startup. Leave the option unset for the original behavior. Measure inference and
restore latency separately.

### Single-engine NUMA placement and audit

- `--numa-policy default` (implicit) leaves placement unchanged.
- `--numa-policy auto` uses the observed engine CPU mask from a matching successful run.
  On a cold start it observes without binding. The two samples must agree and resolve to
  one CPU node to update the profile. Physical device topology alone can differ from
  vLLM Ascend's CPU plan.
- `--numa-policy bind --numa-node N` sets Docker `--cpuset-mems N` for the engine
  container only. The old `--engine-mem-node N` spelling also works. The memory floor
  defaults to 8192 MiB free and can be set with `--numa-min-free-mib`. It is a guard,
  not a memory reservation. Auto skips binding if the check fails. Explicit bind rejects
  an unsuitable node.

The host samples the engine leader before checkpoint and before resume. Inspect stderr
for `ERROR NUMA_AUDIT` and the trial's `numa-audit.json`. An unambiguous CPU/node
mismatch, exclusion of local memory, or a majority of remote anonymous pages is an
ERROR. Ambiguous affinity, incomplete evidence or a smaller remote fraction is a WARN.
These are placement heuristics, not a throughput measurement. A token PASS can coexist
with an audit ERROR. The audit does not change the engine exit status. Profiles under
the trial root are local to the machine, device, image, model path, launch environment
and observed topology. Re-evaluate after changing runtime CPU binding. This harness
restores on the same host and does not coordinate multiple engine processes.

On same-host resume, auto and bind restore the engine leader's original single-node CPU
mask only if the restored mask is a strict superset. Both original_cpus and cpus are
reported. Default never changes affinity.

### Archived live-request run on host 200

The default mini profile uses Qwen2-500M. The separate live profile reproduces the
payload selection of `run-20261211-072900Z-t9h5kmhm`. Its host log records Qwen2-7B,
engine card 6 and keeper card 7. The engine captured a live greedy request after token
16, resumed at token 17 and matched all 24 reference tokens at completion. The recorded
eight verified tokens are the suffix after restore. The host observed exit status zero
and PASS.

```
python3 run_mini.py --profile qwen2-7b-live --backup-device 7 --ram-image --numa-policy auto
```

The engine and device-state scripts under `profiles/qwen2_7b_live/` come from the trial
itself. The shared HCCL transfer module also matches its archived copy. Verify with
`sha256sum -c SHA256SUMS` from the profile directory. The host launcher, keeper launcher
and NUMA tooling are the maintained working copies. The trial did not archive those host
scripts. NUMA auto placement also depends on the host profile. This acceptance covers
the live request and device checks, independent of the multi-process C01 result.
