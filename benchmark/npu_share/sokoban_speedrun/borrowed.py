import time
import asyncio
import json
import os
from pathlib import Path

def event(kind, **info):
    print(json.dumps(dict(shared_event=kind, **info)), flush=True)

async def serve(cfg, prompts, results, controls, status):
    import speedrun as s
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from areal.engine.vllm_ext.kv_slab_adapter import install_scheduler_slab
    install_scheduler_slab()
    card = int(cfg["visible_gpus"])
    tune = {k: cfg[k] for k in s.VLLM_TUNE_KEYS if cfg.get(k) is not None}
    tune.update(enable_prefix_caching=False, compilation_config={"cudagraph_mode":"FULL_DECODE_ONLY"})
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=cfg["model"], dtype=cfg["dtype"], max_model_len=cfg["max_model_len"], seed=cfg["seed"], logprobs_mode=cfg["logprobs_mode"], gpu_memory_utilization=.4, additional_config={"weight_nz_mode":0}, worker_extension_cls="borrowed_ext.SokobanWorker", **tune))
    state = dict(version=0, frozen=False, stop=False)
    active = {}
    async def generate(req):
        pid = req["puzzle_id"]
        v = state["version"]
        try:
            samples = await s.generate_group(engine, req["prompt_token_ids"], req["num_samples"], req["sampling"])
            if len(samples) != req["num_samples"] or v != state["version"]:
                raise RuntimeError("Partial group or crossed publication")
            print(f"GEN_DONE pid={pid} ts={time.monotonic():.6f} version={v} engine=borrowed-{card}",flush=True)
            results.put(dict(type=s.MSG_ROLLOUT, puzzle_id=pid, weight_version=v, borrowed_card=card, samples=samples))
            if v == 1:
                event("v1_generated", card=card, puzzle_id=pid, samples=len(samples))
        except Exception as exc:
            results.put(dict(type=s.MSG_ERROR, msg=repr(exc)))
            raise
        finally:
            active.pop(pid,None)
    async def dispatch():
        held = None
        while not state["stop"]:
            if state["frozen"]:
                await asyncio.sleep(.01)
                continue
            req = held if held is not None else await asyncio.to_thread(s._safe_get, prompts)
            held = None
            if req is None:
                continue
            if state["frozen"]:
                held = req
                continue
            if req["type"]=="v1_fence":
                await asyncio.sleep(0)
                status.put(dict(type="fenced"))
                continue
            active[req["puzzle_id"]] = asyncio.create_task(generate(req))
    async def memory(action,*args):
        return (await engine.collective_rpc("areal_colocation_memory",args=(action,True,*args)))[0]
    async def control():
        while True:
            msg = await asyncio.to_thread(s._safe_get, controls)
            if msg is None:
                continue
            op=msg["type"]
            if op == s.MSG_SHUTDOWN:
                state["stop"]=True
                return
            if op == "withdraw":
                state["frozen"]=True
                await engine.pause_generation(mode="keep",clear_cache=False)
                before=await memory("pause_preserved")
                after=await memory("reclaim",48*1024**3)
                proof=dict(card=card, version=state["version"], requests=sorted(active),live_blocks=before["dynamic_kv"]["live_blocks"], free_bytes=after["free_bytes"])
                event("withdraw_ack",**proof)
                status.put(dict(type="withdrawn",**proof))
            elif op == "publish":
                budget=await memory("status")
                event("restore_budget",card=card,free=budget["free_bytes"],restore_bytes=budget["restore_bytes"])
                if budget["free_bytes"] < budget["restore_bytes"]:
                    raise RuntimeError(f"Insufficient restore memory on card {card}: {budget}")
                await memory("restore")
                await memory("resume_preserved")
                await engine.resume_generation()
                if active:
                    await asyncio.wait_for(asyncio.gather(*list(active.values())),900)
                await engine.pause_generation(mode="keep",clear_cache=False)
                ack=await engine.collective_rpc("publish_sokoban",args=(msg["path"],msg["version"]))
                if ack[0]["version"] != msg["version"]:
                    raise RuntimeError("Missing version ACK")
                state["version"]=msg["version"]
                await engine.resume_generation()
                event("published",card=card,**ack[0])
                state["frozen"]=False
                status.put(dict(type="published",version=state["version"]))
    try:
        status.put(dict(type=s.MSG_ENGINE_READY))
        await asyncio.gather(dispatch(),control())
    finally:
        engine.shutdown()
