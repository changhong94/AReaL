"""One-process Qwen2 single-NPU snapshot/restore proof."""
import json
import os
import time
from pathlib import Path

START = time.monotonic()
TRIAL = Path("/trial")
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")


def event(name, **fields):
    row = {"event": name, "time": time.time(), "monotonic": time.monotonic(),
           "pid": os.getpid(), **fields}
    with (TRIAL / "engine-events.jsonl").open("a") as out:
        out.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(json.dumps(row, ensure_ascii=True), flush=True)


def run():
    # Avoid faulting unused parts of anonymous huge pages into CRIU images.
    if os.environ.get("MINI_DISABLE_THP") == "1":
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        PR_SET_THP_DISABLE, PR_GET_THP_DISABLE = 41, 42
        if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_THP_DISABLE failed")
        if libc.prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) != 1:
            raise RuntimeError("engine THP disable was not confirmed")
        event("process_start", thp_disabled=True)
    else:
        event("process_start")
    from vllm import LLM, SamplingParams
    from mini_state import cycle
    event("imported", seconds=time.monotonic() - START)
    import torch, torch_npu
    physical = Path("/dev/davinci6").stat().st_rdev
    accessible = sorted(x.name for x in Path("/dev").glob("davinci[0-9]*") if
                        os.major(x.stat().st_rdev)==os.major(physical))
    assert accessible==["davinci6"] and torch.npu.device_count()==1, (accessible,torch.npu.device_count())
    event("single_device_visible", devices=accessible)
    boot = time.monotonic()
    engine = LLM(
        model=os.environ.get("MINI_MODEL", "/model"), dtype="bfloat16", seed=1,
        tensor_parallel_size=1, distributed_executor_backend="uni", enforce_eager=True,
        max_model_len=128, max_num_seqs=1, max_num_batched_tokens=128,
        block_size=16, kv_cache_memory_bytes=16 * 1024**2, num_gpu_blocks_override=32,
        enable_prefix_caching=False, disable_log_stats=True,
    )
    try:
        inner = engine.llm_engine
        client = inner.engine_core
        event("engine_ready", seconds=time.monotonic() - boot,
              core_type=type(client).__name__, executor_type=type(inner).__name__)
        if "inproc" not in type(client).__name__.lower():
            raise RuntimeError("single-process checkpoint requires an in-process EngineCore")

        prompt = "The capital of France is"
        def generate(phase, count):
            params = SamplingParams(temperature=0, max_tokens=count, ignore_eos=True)
            t = time.monotonic()
            result = engine.generate([prompt], params, use_tqdm=False)[0]
            at = time.monotonic()
            ids = list(result.outputs[0].token_ids)
            if not result.finished or len(ids) != count:
                raise RuntimeError(f"incomplete {phase} output: {ids}")
            event(phase, seconds=at-t, token_ids=ids, text=result.outputs[0].text,
                  prompt_ids=list(result.prompt_token_ids), prompt=prompt)
            return ids

        cold_first = generate("cold_first_token", 1)
        cold = generate("cold_reference", 8)
        if cold[:1] != cold_first:
            raise RuntimeError("cold deterministic requests disagreed on first token")
        event("cold_verified")
        cycle(engine)
        event("state_restored")
        first = generate("restored_first_token", 1)
        generated = generate("restored_reference", 8)
        if first != cold_first or generated != cold:
            raise RuntimeError(f"restore changed outputs: cold={cold} restored={generated}")
        event("tokens_verified", n=len(cold))
    finally:
        event("shutdown_begin")
        shutdown = getattr(engine.llm_engine, "shutdown", None)
        if not callable(shutdown):
            shutdown = engine.llm_engine.engine_core.shutdown
        shutdown()
        event("shutdown_returned")
    event("PASS")
    (TRIAL / "PASS").write_text("PASS\n")


if __name__ == "__main__":
    try:
        run()
    except BaseException as exc:
        event("FAIL", error=repr(exc))
        raise
