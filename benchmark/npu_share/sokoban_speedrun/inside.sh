#!/bin/bash
source /job/container-env.sh
export VLLM_ASCEND_ENABLE_NZ=0
set -eo pipefail
cd /job/seeded-reserve42/v1
export PYTHONPATH=/job/seeded-reserve42/v1:/job/native-v1-015dfdb0/source:$PYTHONPATH
out="/job/seeded-reserve42/v1/runs/$1"
test "$(cat /job/model.verified)" = cdbee75f17c01a7cc42f958dc650907174af0554
python3 - <<'PY'
import torch, torch_npu
assert torch.npu.device_count() == 8, torch.npu.device_count()
print("Eight NPUs visible", [torch.npu.get_device_name(i) for i in range(8)], flush=True)
PY
for seed in 42; do
  printf 'TRAIN seed=%s time=%s\n' "$seed" "$(date -Iseconds)"
  PYTORCH_NPU_ALLOC_CONF=expandable_segments:True torchrun --standalone --nproc-per-node=4 -m -- speedrun --model /job/model --run "seed$seed" --output-dir "$out" --seed "$seed" --device-batch-size 1 --attn-implementation sdpa --vllm-kv-cache-dtype auto --max-steps 3 --no-save-final --save-rollouts --rollout-flush-every 1
done
