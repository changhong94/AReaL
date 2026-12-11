# S1 six-batch snapshot

This branch preserves two completed arms from separate runs on eight Ascend 910B2 devices. The shared source and benchmark harness are at the regular project paths. Treat their memory behavior and matrix settings as experimental.

| Arm | Run ID | RL seconds | Source |
| --- | --- | ---: | --- |
| Fixed | 20261209-004806-0700_math_fsdp_c32_b6_516eed | 27969.611 | b1f7893a9026fde67de822871f3e6102f5d10837 plus fixed.patch |
| Shared v8 | 20261209-155041-0700_math_fsdp_c32_b6_4be54c | 18699.645 | f0d87b7f61183ea8428ed3e1e8667383d3b3e50a plus the runtime changes on this branch |

The original two-arm job completed its fixed arm only. The successful shared retry ran separately. To reconstruct the fixed source, apply `fixed.patch` at the root of a separate checkout of its base. For the earlier harness, apply `fixed-harness.patch` from inside `benchmark/npu_share` of a separate copy of this archive using `patch -p1`. This restores the original train-cache parking setting. Keep the shared harness as checked in.

Both runs used Qwen3-4B with thinking enabled, seed 1, 16,384 maximum new tokens, matrix_math_reward.grade, and the frozen S1 math input order. The model, data, local profile paths, container images and machine resource hooks are external. The recorded argument lists in `run-args.json` follow the host-specific profile argument. The timings describe this pair only.
