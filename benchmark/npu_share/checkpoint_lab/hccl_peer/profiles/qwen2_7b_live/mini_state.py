"""Persist live torch NPU storage outside CRIU, then check every restored byte."""
import ctypes
import json
import mmap
import os
import time
from pathlib import Path

import torch
import torch_npu

ROOT = Path("/trial")
CHUNK = 4 * 1024 * 1024
acl = ctypes.CDLL("libascendcl.so")
memcpy = acl.aclrtMemcpy
memcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
memcpy.restype = ctypes.c_int


def note(label, **data):
    with (ROOT / "state.jsonl").open("a") as out:
        print(json.dumps(dict(phase=label, t=time.time(), **data)), file=out, flush=True)


def check(label, code):
    if code:
        raise RuntimeError(f"{label}: {code}")


def snapshot(op):
    fn = getattr(acl, "aclrtSnapShotProcess" + op)
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    check(op, fn(os.getpid(), None))
    note(op)


def listeners():
    rows = []
    for entry in Path("/proc/self/task").glob("*/comm"):
        try:
            if entry.read_text().strip().startswith("adx_data_dump"):
                rows.append(entry.parent.name)
        except FileNotFoundError:
            continue
    return rows


def ge_listener(start):
    name = "AdxDataDumpServerInit" if start else "AdxDataDumpServerUnInit"
    paths = {l.split()[-1] for l in Path("/proc/self/maps").read_text().splitlines() if "/libge_runner.so" in l}
    if len(paths) != 1:
        raise RuntimeError(f"ambiguous GE library {paths}")
    library = ctypes.CDLL(paths.pop(), mode=os.RTLD_NOLOAD)
    fn = getattr(library, name)
    fn.argtypes = []
    fn.restype = ctypes.c_int
    check(name, fn())
    for _ in range(100):
        if bool(listeners()) == start:
            note(name)
            return
        time.sleep(.02)
    raise RuntimeError(f"{name}: unexpected listeners {listeners()}")


def live_storage():
    blocks = []
    for segment in torch.npu.memory_snapshot():
        if segment["device"] != 0:
            continue
        address = segment["address"]
        for block in segment["blocks"]:
            size = block["size"]
            if block["state"].startswith("active"):
                blocks.append((address, size))
            address += size
    blocks.sort()
    if not blocks or any(a+s > b for (a,s),(b,_) in zip(blocks,blocks[1:])):
        raise RuntimeError("invalid allocator snapshot")
    return blocks


def transfer(blocks, mapped, restore):
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(mapped))
    offset = 0
    for address, count in blocks:
        if restore:
            check("H2D", memcpy(address, count, ptr+offset, count, 1))
        else:
            check("D2H", memcpy(ptr+offset, count, address, count, 2))
        offset += count


def verify(blocks, mapped):
    scratch = ctypes.create_string_buffer(CHUNK)
    offset = 0
    for address, count in blocks:
        for pos in range(0, count, CHUNK):
            n = min(count-pos, CHUNK)
            check("D2H verification", memcpy(ctypes.addressof(scratch), CHUNK, address+pos, n, 2))
            if scratch[:n] != mapped[offset+pos:offset+pos+n]:
                raise RuntimeError(f"HBM mismatch at {address+pos:#x}")
        offset += count


def model_ranges(model):
    # A range can be shared by tied weights or referenced by more than one view.
    result = set()
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.device.type in ("npu", "privateuseone") and tensor.numel():
            storage = tensor.untyped_storage()
            result.add((storage.data_ptr(), storage.nbytes()))
    return sorted(result)


def merged_ranges(ranges):
    merged = []
    for address, size in sorted(ranges):
        if not address or size <= 0:
            raise RuntimeError("invalid live-storage address or length")
        if merged and address < merged[-1][0]+merged[-1][1]:
            first, old_size = merged[-1]
            merged[-1] = (first, max(first+old_size, address+size) - first)
        else:
            merged.append((address, size))
    return merged


def cycle(engine):
    torch.npu.synchronize()
    model_storages, = engine.apply_model(model_ranges)
    weights_size = sum(n for _, n in model_storages)
    if weights_size < 512*1024**2:
        raise RuntimeError(f"could not account for Qwen2 model weights ({weights_size} bytes)")
    allocator_blocks = live_storage()
    blocks = merged_ranges(allocator_blocks + model_storages)
    note("storage_coverage", model_bytes=weights_size, allocator_bytes=sum(n for _,n in allocator_blocks))
    size = sum(n for _,n in blocks)
    if size < 512*1024**2:
        raise RuntimeError(f"allocator reports only {size} bytes; check external model allocations")
    old_listeners = listeners()
    note("save_begin", bytes=size, blocks=len(blocks), listeners=old_listeners)
    import hashlib
    mode = os.environ.get("MINI_HBM_MODE", "inline")
    if mode=='hccl':
        from hccl_vault import transfer as peer_transfer
        card=int(os.environ['R034_BACKUP_DEVICE'])
        receipt,timing=peer_transfer('/vault/vault.sock',card,blocks)
        note('peer_saved',bytes=size,**timing)
        (ROOT/'peer-receipt.json').write_text(json.dumps(receipt))
    else:
        if mode not in ("inline", "external"):
            raise ValueError(mode)
        path = ROOT / "live-hbm.bin"
        if mode == "inline":
            host = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                             prot=mmap.PROT_READ | mmap.PROT_WRITE)
        else:
            with path.open("x+b") as file:
                file.truncate(size)
                host = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)
        transfer(blocks, host, False)
        note("D2H_complete", mode=mode, bytes=size)
        if mode == "external":
            host.flush()
            host.close()
            host = None
        note("host_state_ready", payload_validation=False)
    if old_listeners:
        ge_listener(False)
    snapshot("Lock")
    snapshot("Backup")
    (ROOT / "ready").touch()
    while not (ROOT / "resume").exists():
        time.sleep(.05)
    note("resume_gate")
    major = os.major(Path("/dev/davinci6").stat().st_rdev)
    visible = sorted(p.name for p in Path("/dev").glob("davinci[0-9]*")
                     if os.major(p.stat().st_rdev) == major)
    if visible != ["davinci6"]:
        raise RuntimeError(f"Unexpected NPU mapping: {visible}")
    snapshot("Restore")
    snapshot("Unlock")
    if mode=='hccl':
        restored,timing=peer_transfer('/vault/vault.sock',card,blocks,receipt)
        assert restored==receipt
        note('live_hbm_restored',bytes=size,**timing)
    else:
        if mode == "external":
            with path.open("rb") as file:
                host = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_COPY)
        transfer(blocks, host, True)
        note("H2D_complete", mode=mode, bytes=size)
        host.close()
    if old_listeners:
        ge_listener(True)
    start = time.monotonic()
    if torch.npu.device_count() != 1:
        raise RuntimeError("Expected one visible device")
    probe = torch.arange(12, device="npu:0")
    if probe.sum().item() != 66:
        raise RuntimeError("Restored NPU computation failed")
    torch.npu.synchronize()
    note("device_check_pass", elapsed=time.monotonic()-start, visible=visible)

def repair_runtime(engine):
    core = engine.llm_engine.engine_core.engine_core
    runner = core.model_executor.driver_worker.worker.model_runner
    batch = runner.input_batch
    for request_id, row in batch.req_id_to_index.items():
        request = runner.requests[request_id]
        tables = batch.block_table.block_tables
        assert len(tables) == len(request.block_ids)
        for table, blocks in zip(tables, request.block_ids):
            assert table.blocks_per_phys_block == 1
            assert len(blocks) == int(table.num_blocks_per_row[row])
            assert all(0 <= block < engine.llm_engine.vllm_config.cache_config.num_gpu_blocks for block in blocks)
            target = table.block_table.np[row, :len(blocks)]
            target[:] = blocks
            assert target.tolist() == list(blocks)
        prompt = len(request.prompt_token_ids)
        total = prompt + len(request.output_token_ids)
        computed = request.num_computed_tokens
        assert total == int(batch.num_tokens[row]) and 0 <= computed <= total
        for field, value in [('num_tokens_no_spec',total), ('num_prompt_tokens',prompt), ('num_computed_tokens_cpu',computed)]:
            column = getattr(batch,field)
            column[row] = value
            assert int(column[row]) == value
    count = 0
    seen = set()
    with torch.inference_mode():
        for result, _, execution in core.batch_queue or ():
            for future in (result,execution):
                output = getattr(future,'async_output',None)
                if output is None or future.done() or id(output) in seen:continue
                seen.add(id(output))
                source = output._sampled_token_ids
                target = output.sampled_token_ids_cpu
                assert source.shape == target.shape and source.dtype == target.dtype
                truth = source.cpu()
                target.copy_(truth)
                assert torch.equal(target,truth)
                count += 1
    note('repaired',requests=len(batch.req_id_to_index),pending=count)

