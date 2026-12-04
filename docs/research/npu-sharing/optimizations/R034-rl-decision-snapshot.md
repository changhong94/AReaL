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
