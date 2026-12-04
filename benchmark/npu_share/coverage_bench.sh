#!/usr/bin/env bash
# Run selected representative comparisons sequentially.
set -euo pipefail

output_override=""
arms=three
mode=prepare
suite=core
inference_mode=""
selected=""
shuffle=0
shuffle_seed=""
profile="${HOME}/.config/areal-benchmark/profile.json"
reporter="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/coverage_summary.py"
runner="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_bench.py"
usage() {
    cat <<'HELP'
Usage: coverage_bench.sh [--suite NAME] [--mode plan|prepare|run]
                         [--cases 'C01 C02 ...'] [--profile FILE]
                         [--inference-mode graph|eager] [--shuffle] [--shuffle-seed INTEGER]
--arms three|colocated selects all comparison arms or just the colocated baseline.
--output DIR reuses a coverage directory and preserves prior attempts.
Suites: core (default), load, boundary, topology, ratio, execution, workload, long, all
Inference defaults to graph; execution suite also includes eager controls.
--inference-mode overrides the mode for every selected case.
--shuffle randomizes case order once. --shuffle-seed also enables shuffling and reproduces the order.
Default mode: prepare (no NPU training or sandbox creation).
--cases selects explicit IDs instead of a suite. Cases run sequentially and continue after individual failures.
The suite exits nonzero if any case fails. Each run_bench invocation compares independent fixed, colocated (when available), and shared modes.
HELP
}
while (($#)); do
    case "$1" in
        --suite|--mode|--cases|--profile|--inference-mode|--shuffle-seed|--output|--arms)
            (($# >= 2)) || { usage >&2; exit 2; }
            case "$1" in
                --arms) arms="$2";;
                --output) output_override="$2";;
                --suite) suite="$2";; --mode) mode="$2";;
                --cases) selected="$2";; --profile) profile="$2";;
                --inference-mode) inference_mode="$2";;
                --shuffle-seed) shuffle_seed="$2"; shuffle=1;;
            esac
            shift 2;;
        --shuffle) shuffle=1; shift;;
        -h|--help) usage; exit 0;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2;;
    esac
done
case "$arms" in three|colocated) ;; *) echo "Invalid arms: $arms" >&2; exit 2;; esac
case "$mode" in plan|prepare|run) ;; *) echo "Invalid mode: $mode" >&2; exit 2;; esac
case "$inference_mode" in ""|graph|eager) ;; *) echo "Invalid inference mode" >&2; exit 2;; esac
case "$suite" in
    core) defaults="C01 C02 C03 C04";;
    load) defaults="C05 C06 C07";;
    boundary) defaults="E00 E01 E02 E03 E04 E05 E06 E07 E08";;
    topology) defaults="T01 T02 T03 T04 T05 T06";;
    ratio) defaults="R01 R02 R03 R04 R05";;
    execution) defaults="C01 C02 G01 G02 G03";;
    workload) defaults="C01 W01 W02 W03 W04 W05 W06 W07 W08";;
    long) defaults="L01 L02 L03";;
    all) defaults="C01 C02 C03 C04 C05 C06 E00 E01 E02 E03 E04 T01 T02 T03 T04 R01 R02 R03 R04 G01 G02 W01 W02 W03 W04 W05 L01 L02 C07 E05 E06 E07 E08 T05 T06 R05 G03 W06 W07 W08 L03";;
    *) echo "Invalid suite: $suite" >&2; exit 2;;
esac
selected="${selected:-$defaults}"
declare -A matrix=(
    [C01]="math fsdp     16 6   2 1 2 4096 0.4 2048 64"
    [C02]="math megatron 16 6   2 1 2 4096 0.4 2048 64"
    [C03]="code fsdp     16 3   2 1 2 4096 0.3 4096 64"
    [C04]="code megatron 16 3   2 1 2 4096 0.4 2048 64"
    [C05]="math fsdp     32 6   2 1 2 4096 0.4 2048 64"
    [C06]="math megatron 32 6   2 1 2 4096 0.4 2048 64"
    [E00]="math fsdp     16 6   2 1 0 4096 0.4 4096 64"
    [E04]="math megatron 16 3   2 1 0 2048 0.3 4096 64"
    [E01]="math fsdp      1 1   2 1 1 2048 0.3 2048 64"
    [E02]="math fsdp     16 6   2 1 1 2048 0.4 2048 64"
    [E03]="math fsdp     16 6   2 1 3 2048 0.4 2048 64"
    [T01]="math fsdp     16 3   4 1 2 2048 0.4 4096 64"
    [T02]="math fsdp     16 3   4 2 2 2048 0.4 2048 128"
    [T03]="math megatron 32 3   8 1 2 4096 0.4 4096 64"
    [T04]="math megatron 32 3   8 2 2 4096 0.4 4096 128"
    [R01]="math fsdp     16 3   3 1 2 4096 0.4 4096 64 2:1"
    [R02]="math fsdp     16 3   4 1 2 4096 0.4 4096 64 3:1"
    [R03]="math megatron 16 3   6 2 2 4096 0.4 4096 128 2:1 graph 48 8"
    [R04]="math megatron 16 3   8 2 2 4096 0.4 2048 128 3:1"
    [G01]="math fsdp     16 6   2 1 2 4096 0.4 4096 64 1:1 eager"
    [G02]="math megatron 16 6   2 1 2 4096 0.4 2048 64 1:1 eager"
    [W01]="math fsdp     16 6   2 1 2 4096 0.4 4096 64 1:1 graph 16 8"
    [W02]="math fsdp     16 6   2 1 2 4096 0.4 4096 64 1:1 graph 64 8"
    [W03]="math fsdp     16 6   2 1 2 4096 0.4 4096 64 1:1 graph 32 4"
    [W04]="math fsdp     16 6   2 1 2 2048 0.4 2048 64 1:1 graph 32 16"
    [W05]="math fsdp     16 6   2 1 2 4096 0.4 4096 64 1:1 graph 64 16"
    [L01]="math fsdp     16 100 2 1 2 4096 0.4 4096 64 1:1 graph 32 4"
    [L02]="math megatron 32 100 2 1 2 2048 0.4 2048 64 1:1"
    [L03]="code megatron 16 100 2 1 2 4096 0.4 4096 64 1:1"
    [C07]="code fsdp     32 3   2 1 2 2048 0.4 2048 64"
    [E05]="code fsdp     16 3   2 1 0 4096 0.4 4096 64"
    [E06]="code megatron 16 3   2 1 1 4096 0.4 4096 64"
    [E07]="math megatron 16 6   2 1 1 4096 0.4 4096 64"
    [E08]="math megatron 16 6   2 1 3 4096 0.4 2048 64"
    [T05]="code fsdp     16 3   4 1 2 4096 0.4 4096 64"
    [T06]="code fsdp     16 3   4 2 2 4096 0.4 4096 128"
    [R05]="code megatron 16 3   6 2 2 4096 0.4 2048 128 2:1 graph 48 8"
    [G03]="code megatron 16 3   2 1 2 4096 0.4 2048 64 1:1 eager"
    [W06]="code megatron 16 3   2 1 2 4096 0.3 2048 64 1:1 graph 32 4"
    [W07]="math megatron 16 6   2 1 2 4096 0.4 2048 64 1:1 graph 16 8"
    [W08]="math megatron 16 6   2 1 2 4096 0.4 2048 64 1:1 graph 32 16"
)
declare -A sleep_modes=(
    [C02]=wait
    [C04]=wait
    [C06]=abort
    [E04]=abort
    [E06]=abort
    [E07]=wait
    [E08]=abort
    [G02]=wait
    [G03]=wait
    [L02]=abort
    [L03]=wait
    [R03]=wait
    [R04]=abort
    [R05]=abort
    [T03]=wait
    [T04]=wait
    [W06]=wait
    [W07]=abort
    [W08]=abort
)
read -r -a ids <<< "$selected"
declare -A seen=()
for id in "${ids[@]}"; do
    [[ "$id" =~ ^[CETLRGW][0-9]{2}$ ]] || { echo "Invalid case ID: $id" >&2; exit 2; }
    [[ -v "matrix[$id]" && ! -v "seen[$id]" ]] || {
        echo "Unknown or duplicate case ID: $id" >&2; exit 2;
    }
    seen[$id]=1
done
if [[ "$shuffle" == 1 ]]; then
    if [[ -z "$shuffle_seed" ]]; then
        shuffle_seed="$(python3 -c 'import secrets; print(secrets.randbits(32))')"
    fi
    [[ "$shuffle_seed" =~ ^[0-9]+$ ]] || { echo "Shuffle seed must be a nonnegative integer" >&2; exit 2; }
    selected="$(python3 - "$shuffle_seed" "${ids[@]}" <<'PY'
import random
import sys
ids = sys.argv[2:]
random.Random(int(sys.argv[1])).shuffle(ids)
print(" ".join(ids))
PY
)"
    read -r -a ids <<< "$selected"
    echo "Coverage shuffle seed=$shuffle_seed; order=$selected"
fi
output="${output_override:-$(python3 - "$profile" <<'PY'
import datetime
import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo
p = json.loads(Path(sys.argv[1]).read_text())
stamp = datetime.datetime.now(ZoneInfo(p.get("timezone", "UTC"))).strftime("%Y%m%d-%H%M%S%z")
print(Path(p["workspace_root"]).resolve() / ("coverage-" + stamp))
PY
)}"
reuse=0
[[ ! -f "$output/cases.tsv" ]] || reuse=1
if [[ "$mode" != plan ]]; then
    mkdir -p -- "$output"
    if [[ "$reuse" == 0 ]]; then
    python3 - "$output" "$shuffle" "$shuffle_seed" "${ids[@]}" <<'PY'
import json
import sys
from pathlib import Path
(Path(sys.argv[1]) / "case-order.json").write_text(json.dumps({
    "shuffled": sys.argv[2] == "1",
    "seed": int(sys.argv[3]) if sys.argv[3] else None,
    "cases": sys.argv[4:],
}, indent=2) + "\n")
PY
    printf 'case\trl\tengine\tconcurrency\tbatches\tnpu_count\ttp\toffpolicy\tinference_training_ratio\tadaptive_concurrency\tinference_mode\tbatch_size\tanswers\texit_code\tcolocated_inference_mode\tmax_tokens_per_mb\tgpu_memory_utilization\tmax_model_len\tmax_num_seqs\n' > "$output/cases.tsv"
    fi
fi
write_case_row() {
    local file="$1" rc="$2"
    shift 2
    printf '%s\t' "$@" >> "$file"
    printf '%s' "$rc" >> "$file"
    local header
    header="$(head -1 "$file")"
    if [[ "$header" == *$'\tcolocated_inference_mode'* ]]; then printf '\t%s' "$sleep_mode" >> "$file"; fi
    if [[ "$header" == *$'\tmax_tokens_per_mb'* ]]; then printf '\t%s' "$max_tokens_per_mb" >> "$file"; fi
    if [[ "$header" == *$'\tgpu_memory_utilization'* ]]; then printf '\t%s' "$gpu_memory_utilization" >> "$file"; fi
    if [[ "$header" == *$'\tmax_model_len'* ]]; then printf '\t%s' "$max_model_len" >> "$file"; fi
    if [[ "$header" == *$'\tmax_num_seqs' ]]; then printf '\t%s' "$max_num_seqs" >> "$file"; fi
    printf '\n' >> "$file"
}
case_parameters() {
    read -r rl engine concurrency batches npus tp offpolicy max_tokens_per_mb gpu_memory_utilization max_model_len max_num_seqs ratio case_mode batch_size answers <<< "${matrix[$id]}"
    batch_size="${batch_size:-32}"
    answers="${answers:-8}"
    ratio="${ratio:-1:1}"
    case_mode="${inference_mode:-${case_mode:-graph}}"
    sleep_mode="${sleep_modes[$id]:-N/A}"
    if [[ "$engine" == megatron && "$sleep_mode" == N/A ]]; then echo "Missing sleep mode for $id" >&2; exit 2; fi
}
if [[ "$mode" != plan ]]; then
    if [[ "$reuse" == 0 ]]; then
    head -1 "$output/cases.tsv" > "$output/planned-cases.tsv"
    for id in "${ids[@]}"; do
        case_parameters
        write_case_row "$output/planned-cases.tsv" '' "$id" "$rl" "$engine" "$concurrency" "$batches" "$npus" "$tp" "$offpolicy" "$ratio" "capacity" "$case_mode" "$batch_size" "$answers"
    done
    fi
    report_on_exit() {
        local rc=$?
        trap - EXIT
        python3 "$reporter" "$output" --final || { echo "Coverage summary generation failed" >&2; rc=1; }
        echo "Coverage summary: $output/index.html (English), $output/index.zh.html (Chinese)"
        exit "$rc"
    }
    trap report_on_exit EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    python3 "$reporter" "$output"
fi
failed=0
echo "Coverage mode=$mode; cases=$selected; output=$output"
for id in "${ids[@]}"; do
    case_parameters
    cmd=(python3 "$runner" --no-synchronized-device-trace --profile "$profile" --workspace-root "$output" --arms "$arms"
         --rl "$rl" --engine "$engine" --concurrency "$concurrency"
         --batches "$batches" --npu-count "$npus" --inference-tp "$tp"
         --max-head-offpolicyness "$offpolicy"
         --inference-training-ratio "$ratio" --adaptive-concurrency capacity
         --inference-mode "$case_mode" --batch-size "$batch_size" --answers "$answers"
         --max-tokens-per-mb "$max_tokens_per_mb" --gpu-memory-utilization "$gpu_memory_utilization"
         --max-model-len "$max_model_len" --max-num-seqs "$max_num_seqs")
    if [[ "$sleep_mode" != N/A ]]; then cmd+=(--colocated-inference-mode "$sleep_mode"); elif [[ "$arms" == colocated ]]; then echo "Unavailable colocated case: $id" >&2; exit 2; fi
    [[ "$mode" != prepare ]] || cmd+=(--prepare-only)
    echo "[$id] $rl / $engine; c=$concurrency b=$batches NPU=$npus TP=$tp offpolicy=$offpolicy inference:training=$ratio adaptive=capacity inference=$case_mode batch-size=$batch_size answers=$answers colocated-inference=$sleep_mode"
    printf '%q ' "${cmd[@]}"; printf '\n'
    [[ "$mode" != plan ]] || continue
    if [[ -f "$output/$id.log" ]]; then
        history="$output/attempts/$id/$(date -u +%Y%m%dT%H%M%S)-$$"
        mkdir -p "$history"
        cp "$output/$id.log" "$history/attempt.log"
        cp "$output/cases.tsv" "$history/cases.tsv"
    fi
    # The last row represents the new attempt; prior rows remain as history.
    write_case_row "$output/cases.tsv" '' "$id" "$rl" "$engine" "$concurrency" "$batches" "$npus" "$tp" "$offpolicy" "$ratio" "capacity" "$case_mode" "$batch_size" "$answers"
    : > "$output/$id.log"
    python3 "$reporter" "$output"
    set +e
    AREAL_COVERAGE_CASE="$id" "${cmd[@]}" 2>&1 | tee "$output/$id.log"
    statuses=("${PIPESTATUS[@]}")
    set -e
    rc="${statuses[0]}"
    [[ "${statuses[1]}" == 0 ]] || rc=1
    write_case_row "$output/cases.tsv" "$rc" "$id" "$rl" "$engine" "$concurrency" "$batches" "$npus" "$tp" "$offpolicy" "$ratio" "capacity" "$case_mode" "$batch_size" "$answers"
    python3 "$reporter" "$output"
    if [[ "$rc" != 0 ]]; then
        failed=$((failed + 1))
        echo "[$id] Failed; continuing to the next case. See $output/$id.log" >&2
    fi
done
echo "Coverage finished: $output; failed cases=$failed"
[[ "$failed" == 0 ]] || exit 1
