# R035: Runtime feedback for adaptive accelerator sharing across RL batches

Candidate paper theme; prototype under evaluation, stable benefit unproven.

Can a controller identify changing bottlenecks without a live dedicated baseline?
Optimize full RL time and steady-state slow batches, not utilization alone. L01 is a
stress test, not a selector input. Do not assume the first batch represents steady
state.

At each boundary use only observed workload, token distribution, admission and scoring
delays, last-answer arrival, training/publication overlap, in-flight versions and
progress, utilization and memory headroom. Record signal timestamps and uncertainty.
Candidate outputs include publication timing, inference admission (R025), card return
and subsequent intake (R027), and borrowing idle inference devices for training (R030).
Report action size, effective boundary, evaluation horizon and rollback conditions.
Returning cards early can improve sampling while increasing the next publication drain.
Joint control is proposed; only publication timing has been prototyped.

Match adjacent workloads and include next-batch readiness. Count each reference batch
once per decision; extend observation or hold when evidence is weak. Bound exploration,
vary one action at a time initially, and preserve version, answer integrity,
configuration and memory constraints.

On 200, 50 L01 batches with eight answers: always early 1181.720 s, always unified
1185.000 s, initial adaptive 1200.761 s, workload-matched adaptive 1197.763 s. Neither
adaptive run beat the static alternatives. Keep the 100-batch four-arm evaluation
separate. Repeat paired trials with identical instrumentation and rotated order; report
token counts, whole-run and steady-state time, slow-batch quantiles and integrity.
Compare with dedicated allocation and the best static strategy; check L03 and held-out
configurations for regressions. Ablate signals, actions and extensions. R034 may support
same-state counterfactual evaluation if validated; it is not an online dependency.

## Scene cards v1: observational replay

Sample immediately before publication and 0.5 seconds earlier. Require agreement at both
samples and fewer than half a batch of completed, unconsumed questions. Low supply:
fewer than one batch submitted but not consumed, active questions \<=70% of routing
target and no unadmitted new question waiting >=250 ms. Candidate: earlier card return
with bounded intake. Old pressure: active questions >=90% of target, at least half on a
version older than the current one, and a new question waiting. Candidate: bounded
resumption versus reserved new-question admission. Leases proxy routing occupancy, not
device slots; thresholds are hypotheses. Across three 50-batch eight-answer runs and one
50-batch four-answer run on 200 plus a 100-batch four-answer run on 118, all 295
nonterminal boundaries abstained. This does not establish absence of pressure.
Distinguish long-resident current-version requests from cross-version leases and observe
earlier training boundaries before testing actions. No scheduler change. Replay and
evidence (`r035-scenes-v1/`).

## Scene attribute: favorable, adverse, or undetermined

Separate the observed mechanism from its effect on RL progress. Queuing may be useful
prefetch if the learner still receives a complete batch on time. Favorable means healthy
operation, not proven superiority to dedicated allocation.

- Favorable: sustained timely batches and stable handoffs at comparable workloads,
  without shifting waits downstream. Keep the current configuration; no intervention
  policy is required.
- Adverse: repeated exposed loss with evidence of which dependency blocks progress.
  Specify a target state, candidate intervention, safe boundary, validation horizon and
  rollback rule. If no safe validated action exists, hold and record the policy gap.
- Undetermined: insufficient references, conflicting signals or missing observations.
  Hold and gather evidence; holding does not imply favorable conditions. Use only
  contemporaneous signals for classification and subsequent waits for evaluation. The
  295 abstentions in v1 were not a favorable-state evaluation.

Scene-level replay v5: complete-group supply, routing capacity and exposed training
wait; no task-ID decisions. (`r035-scenes-v5/`)

## Post-training supply deficit with a saturated dedicated inference route and no card return (candidate adverse scene)

L01 eight-answer run on 200, target batches 4–8: deficits 46.9/34.4/28.1/31.3/34.4
percent; dedicated route saturation before decision 97.9/98.1/97.6/97.4/94.3 percent;
execution sequence saturation 60.5/55.4/55.9/57.0/56.4 percent. All five decisions kept
the card, with zero return-cost samples. Prioritize batch 4 for evaluation. Charge
exposed recovery, next reclaim and incremental publication costs once across boundaries.
Observed wait 33.399 s, direct capacity overlap 10.323 s; neither identifies
counterfactual gains. No policy change.

## Evidence location and status

Replay material for scene versions v1, v2, v3 and v5 is archived on host 200 under
`/mnt/nvme2/areal-development/r035-docs-preserved-dec04/docs/research/npu-sharing/experiments/evidence/`.
The design selects predefined parameter profiles when a scene warrants intervention and
retains the current policy when evidence is insufficient. R035 is research in progress
and is excluded from the 41-case performance gains.
