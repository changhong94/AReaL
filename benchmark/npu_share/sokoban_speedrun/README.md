# Sokoban Speedrun shared accelerator experiment

This directory preserves the seed 42 three-step candidate from run `20261211T182621Z` on Ascend 910B. The adapter admits a bounded number of later puzzle groups to borrowed inference engines when dedicated routing slots are full and the next batch lacks complete groups. The run log records route, generation completion and device withdrawal timestamps.

## Reconstruct the tested source

Start with the native Speedrun entry point `llm/speedrun.py` at revision `d6ede2c`, SHA-256 `7da94fcf605e8f57c47bc24aed46981ccf31e1b32e2b695842bf0a8bde6fe1db`. From a directory containing that file as `speedrun.py`, run `git apply /path/to/speedrun.patch`. The tested result has SHA-256 `a0684bb7f94a81eafbcdf3390ab0d1eac4b1993aec39d9a3a16e4dc769f39c1e`.

The launcher scripts preserve the layout of the 118 experiment. Place the reconstructed entry point and the files here under `/job/seeded-reserve42/v1` inside the mounted experiment workspace. The scripts use the existing Speedrun model, datasets, reward package, environment setup and verified image on the host. The AReaL source in `/job/native-v1-015dfdb0/source` corresponds to commit `015dfdb0`.

## Measured results

| Seed 42, three steps | RL seconds | Step 3 result queue wait, seconds |
|---|---:|---:|
| Dedicated | 518.395 | 0.000 |
| Shared with supply and cost feedback | 487.215 | 103.562 |
| Shared with bounded advance dispatch | 471.428 | 89.441 |

The four additional groups finished before the first withdrawal, which took 0.956 seconds. Accepted training token counts differed between runs. These measurements cover one seed and three training steps.
