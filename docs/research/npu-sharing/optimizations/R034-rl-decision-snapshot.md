# R034: Comparing two RL scheduling decisions from one snapshot

Capture the state before a decision, run the switch and keep branches from that point,
and compare cumulative RL time, training wait and generated work over subsequent
batches. The original proposal used Kuasar plus a separate NPU backend. The checkpoint
lab on host 118 explores a different implementation.

## Prototype evidence

- The single-card RL probe (run_rl.sh, rl_worker.py) combines a CPU rollout subprocess
  and NPU AdamW. It saves parameters and optimizer state in host memory at an explicit
  boundary and uses CANN Lock/Backup with a dedicated Docker/CRIU daemon. An injected
  controller exit precedes publication of the second candidate. Recovery selects the
  first published generation through LATEST, checks identity and declared mount
  contents, restores device use and resubmits rollout. Acceptance checks include
  reference agreement and no duplicate update. Neither user HBM contents nor arbitrary
  writable mounts can be assumed to roll back automatically.
- The separate TP2 probe (run_tp2.sh, tp_worker.py) starts a new recipient after donor
  exit and imports each rank's KV into newly allocated blocks. It compares continuation
  output with a baseline and checks that only one token is scheduled on the first step.
  It exercises logical continuation across engine instances.

## Status and next experiment

Source location: `benchmark/npu_share/checkpoint_lab/`. The lab README reports earlier
successful hardware experiments. This review inspected the packaged scripts and ran
their offline check on host 118. End-to-end paired AReaL policy branches, Kuasar
recovery, arbitrary snapshot points and cross-host recovery remain unverified.

Choose an explicit L01 decision boundary and account for trainer state, sampling RNG,
in-flight requests, consumed answers, per-rank KV, weight versions and writable external
state. First restore two same-policy branches and check request and update accounting
before comparing switch versus keep. Measure snapshot and restore overhead separately.
This tool is independent of default sharing.

## Docker checkpoint evidence on host 118

The implementation uses a private Docker daemon, runc, CRIU and the Ascend plugin
without gVisor. CANN handles device snapshot operations. The probe explicitly preserves
training parameters, optimizer state and declared external files. The tool is in
`benchmark/npu_share/checkpoint_lab/` in the full-unified-18f5af11-l01a4-118 worktree on
118\.

The single-card RL probe restored the same published generation twice and ran the same
policy. Its consistency check passed (SAME_POLICY_PASS in
`/mnt/nvme2/r034-aa-lzg7yjvq/driver.log`). Full AReaL job equivalence remains
unverified.

The single-card vLLM experiment checkpointed Qwen2.5-1.5B-Instruct after warmup and
before its first request. The initial CRIU dump failed on an io_uring mapping. The
revised warm_ttft.py, warm_probe.py and criu_compat.py restrict new io_uring creation
before imports, shadow 311 parameter and buffer entries, initialize the device on
restore and refill weights. Host timestamps give 23.896 s from cold start to first
token, 152.930 s to write the checkpoint and 113.955 s from restore start to first token
(excluding the write). Both paths returned token 12095. This checks first-token
agreement for one model, request and device configuration. Restoration took longer than
cold startup. Evidence: `/mnt/nvme2/warm-ttft-6r_30aq4/{host-times,events}`. R034 is an
experimental tool excluded from the 41-case performance gains.

## Porting the Docker runtime to a second host

The Kuasar proposal and the implemented Docker path have different prerequisites. The
Docker prototype uses runc, CRIU, the Ascend CRIU plugin and application-level CANN
snapshot calls. It requires no gVisor runtime.

On host 200 (Ascend 910B2, cards 6 and 7), Docker 24.0.7 had experimental checkpointing
enabled, but its runtime could not find CRIU. The C01 image did export the four CANN
process-snapshot calls. A CRIU binary copied from 118 required glibc 2.38 on a glibc
2.34 host. The host-local CRIU 3.19 build ran with private copies of libbsd and libmd.
Keep these libraries and the plugin scoped to the experimental runtime.

Use a separate dockerd and containerd with their own socket, data and state roots, and a
private mount namespace for the CRIU configuration and device view. The plugin
enumerates device nodes, so restrict both its view and the devices passed to each
container to the allocated physical NPUs and required management devices. Disable bridge
and firewall management on the private daemon. Host 200 passed a CPU container
checkpoint/restore with this setup. This checks the container layer only.

The deployment root on 200 is `/mnt/nvme2/r034-native-67/`, with `d.sock` for the client
and `logs/` for evidence. Use fresh per-branch copies of mutable external state when
replaying a training job. Graph-mode trainer and rollout workers, weight versions and
in-flight answers require a full-job acceptance test at the intended boundary.

```sh
docker -H unix:///mnt/nvme2/r034-native-67/d.sock info
docker -H unix:///mnt/nvme2/r034-native-67/d.sock image ls
```

### Two-device acceptance on host 200

The probe used a flattened filesystem from the C01 image (source ID `6deffddcf7fe`), an
isolated device tree with real character nodes for cards 6 and 7, the three Ascend
management devices, and the driver libraries. With device flags alone, opening either
card returned EBUSY. The private daemon's privileged container could open both. It used
`ASCEND_RT_VISIBLE_DEVICES=6,7` and verified the two visible device nodes before
allocating. This setup is intended for trusted experimental workloads. Flattening an
image requires supplying the entrypoint and environment explicitly.

A single PyTorch process allocated a different tensor on each physical card, verified
the two sums and retained host copies. CANN Lock and Backup succeeded once. Two
sequential starts from the same Docker checkpoint each used an in-container helper to
initialize both devices. Each restored process passed CANN Restore and Unlock, copied
the host values back to the devices, verified sums of 78 and 90 after another operation
and exited zero. The driver recorded PASS_TWO_RESTORES. Evidence in the deployment root:
`probe/test.py`, `logs/npu-test-v2`, `logs/first.log` and `logs/second.log`. This
validates the two-device runtime; a C01 batch-three fork still needs application-level
state capture and separate branch outputs.
