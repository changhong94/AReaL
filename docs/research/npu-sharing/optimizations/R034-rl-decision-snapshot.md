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
validates the two-device runtime. The C01 application-level test is described below.

## C01 fork after the third batch on host 200

In `r034-c01-fast-44b_b6p0`, branches A and B resumed sequentially from the same
checkpoint. Each branch preserved the original three-batch prefix of `phases.jsonl` byte
for byte (SHA-256 `65ca19808cd199eb83652a927f8094cdf9a8a5c19d61988fe07ec24896d59614`),
completed six updates in total, reached `train.end` and `closed`, recorded 192 submitted
entries, and exited with status zero. The driver checked both engine exits and recorded
CLEAN SHUTDOWN PASS for each branch. The prefix check covers phase records. Evidence is
in `restore-verified.py`, `restore-verified.log` and the two `branch-hccl-v1-*/latest/`
directories under that run.

A separate trial, `r034-c01-pipeline-v25qze6e`, failed its initial A restore in
`repair-host-blocks.py` (`restore-verified.log`). Its later `ab-request-audit.log`
records A2 and B2 passing with status zero and 192 entries each. These checks address
restoration correctness and are excluded from the 41-case performance results.

## Evaluating two-engine routing from a pre-dispatch snapshot

Proposed experiment. Capture a request after arrival and before dispatch, for example
when busy engine A has a prefix hit and idle engine B has a miss. Align both engines'
queues, active requests and KV state with the router's observations. Account for each
sent but unacknowledged request exactly once. Record subsequent arrivals and their
relative times.

Start with A/A. Route to A in both the original execution and restored branches, verify
output and cache hits, and repeat restores to distinguish systematic latency bias from
run-to-run variation. Then alternate A/B branches from the same snapshot, changing only
the target request's first destination. Replay the same arrivals and let the same policy
respond to each branch's evolving state. Measure target TTFT, TPOT and completion time,
incumbent token gaps and SLO violations, and aggregate output tokens/s over a fixed
window. Report restore time separately and treat differences within A/A variability as
inconclusive.

## Forecasting request completion from intermediate generation states

Proposed offline study. At a point during generation, estimate both remaining output
tokens and the probability of finishing within the next K tokens, where K reflects the
scheduler's waiting budget. Earlier prediction experiments highlighted the risk of
underestimating long answers.

Log each token step and inexpensive signals such as EOS probability and the probability
gap between leading tokens where available. Distinguish natural EOS, stop strings and
length-limit truncation. At an example observation point of 100 generated tokens,
compare requests that have reached the same progress but later finish at different
lengths. Inspect completed traces backwards to discover signals, then evaluate those
signals forwards with all future tokens hidden.

Use lightweight per-token traces and take container and device snapshots only at
selected observation points. For stochastic decoding, first verify reproducibility with
the same random state. Then branch from the same prefix and KV state with identical
sampling settings and independent future random draws to estimate the conditional
distribution of remaining length. For greedy decoding, retain greedy settings and
compare across requests. Keep each prompt and all its branches in one data split.
Compare with the earlier predictor on the unchanged test set. Report underestimation
risk on long answers, calibration of the probability of finishing within the window, and
the fraction of wait decisions that exceed the budget at matched prediction coverage.
Retain conservative scheduling when evidence is insufficient. This study contributes no
measured gain to the 41-case benchmark.
