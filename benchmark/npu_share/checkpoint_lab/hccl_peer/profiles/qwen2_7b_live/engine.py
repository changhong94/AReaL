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
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    PR_SET_THP_DISABLE = 41
    PR_GET_THP_DISABLE = 42
    if libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) or libc.prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0) != 1:
        raise OSError(ctypes.get_errno(), "cannot disable THP in test engine")
    event("process_start", thp_disabled=True)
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
        max_model_len=2048, max_num_seqs=1, max_num_batched_tokens=128,
        block_size=16, kv_cache_memory_bytes=128 * 1024**2, num_gpu_blocks_override=128,
        enable_prefix_caching=False, disable_log_stats=True,
    )
    try:
        inner = engine.llm_engine
        client = inner.engine_core
        event("engine_ready", seconds=time.monotonic() - boot,
              core_type=type(client).__name__, executor_type=type(inner).__name__)
        if "inproc" not in type(client).__name__.lower():
            raise RuntimeError("single-process checkpoint requires an in-process EngineCore")

        prompt = ("A city grows beside a river. " * 120) + "Describe the city."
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

        cold = generate("cold_reference", 24)
        rid = "across-checkpoint"
        inner.add_request(rid,prompt,SamplingParams(temperature=0,max_tokens=24,ignore_eos=True))
        ids=[]
        def advance():
            for _ in range(128):
                for out in inner.step():
                    if out.request_id == rid:
                        seq=list(out.outputs[0].token_ids)
                        if len(seq)>len(ids):
                            assert seq[:len(ids)]==ids and seq==cold[:len(seq)]
                            return seq
            raise RuntimeError("live request did not advance")
        while len(ids)<16:
            ids=advance()
        assert len(ids)==16
        core=client.engine_core
        runner=core.model_executor.driver_worker.worker.model_runner
        assert len(runner.input_batch.req_id_to_index)==1
        internal=next(iter(runner.input_batch.req_id_to_index))
        req=runner.requests[internal]
        blocks=[list(g) for g in req.block_ids]
        computed=int(req.num_computed_tokens)
        assert computed>=len(req.prompt_token_ids) and blocks and all(blocks)
        event("live_cut",request=internal,output=ids,prompt_tokens=len(req.prompt_token_ids),computed=computed,blocks=blocks)
        cycle(engine)
        from mini_state import repair_runtime
        repair_runtime(engine)
        assert [list(g) for g in runner.requests[internal].block_ids]==blocks
        ids=advance()
        assert len(ids)==17
        event("restored_first_token",token_ids=ids[-1:])
        while len(ids)<24:
            ids=advance()
        assert ids==cold and not inner.has_unfinished_requests()
        event("restored_reference",token_ids=ids)
        event("tokens_verified",n=8)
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

