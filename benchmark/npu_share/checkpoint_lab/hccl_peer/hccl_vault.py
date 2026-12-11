"""Local, volatile HCCL checkpoint store. Control metadata travels over a private Unix socket."""
import array
import contextlib
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import time
import uuid

import torch
import torch_npu

SLAB = 128 << 20
WINDOW = 16
U8 = 7
ROOT_BYTES = 4108  # HcclRootInfo in CANN 9.1
P = C.c_void_p
U = C.c_uint32
L = C.c_uint64
acl = C.CDLL("libascendcl.so")
hccl = C.CDLL("libhccl.so")
def call(lib, name, types, *args):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = C.c_int
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{name} returned {rc}")

def recv_all(s, length):
    buf = bytearray()
    while len(buf) < length:
        part = s.recv(length - len(buf))
        if not part:
            raise EOFError("checkpoint peer disconnected")
        buf.extend(part)
    return bytes(buf)

def send_msg(s, **fields):
    raw = json.dumps(fields).encode()
    s.sendall(struct.pack("!I", len(raw)) + raw)

def message(s):
    n, = struct.unpack("!I", recv_all(s, 4))
    if n > 20000:
        raise ValueError("oversized control message")
    m = json.loads(recv_all(s, n))
    if "error" in m:
        raise RuntimeError(m["error"])
    return m

@contextlib.contextmanager
def group(s, rank):
    info = C.create_string_buffer(ROOT_BYTES)
    if rank == 0:
        call(hccl, "HcclGetRootInfo", [P], info)
        s.sendall(info.raw)
    else:
        info.raw = recv_all(s, ROOT_BYTES)
    comm = P()
    stream = P()
    call(acl, "aclrtCreateStream", [C.POINTER(P)], C.byref(stream))
    try:
        call(hccl, "HcclCommInitRootInfo", [U,P,U,C.POINTER(P)], 2,info,rank,C.byref(comm))
        def exchange(regions, sender):
            operation = 'HcclSend' if rank == sender else 'HcclRecv'
            for index, (address, length) in enumerate(regions, 1):
                call(hccl, operation, [P, L, C.c_int, U, P, P],
                     address, length, U8, 1 - rank, comm, stream)
                if index % WINDOW == 0:
                    call(acl, 'aclrtSynchronizeStream', [P], stream)
            call(acl, 'aclrtSynchronizeStream', [P], stream)
        yield exchange
    finally:
        try:
            if comm:call(hccl,"HcclCommDestroy",[P],comm)
        finally:
            call(acl,"aclrtDestroyStream",[P],stream)

def netfd(s):
    fd = os.open('/proc/self/ns/net',os.O_RDONLY)
    try:
        s.sendmsg([b'N'],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array('i',[fd]))])
    finally:os.close(fd)

@contextlib.contextmanager
def peer_network(s):
    data,anc,flags,_ = s.recvmsg(1,socket.CMSG_SPACE(4))
    if data!=b'N' or len(anc)!=1 or anc[0][:2]!=(socket.SOL_SOCKET,socket.SCM_RIGHTS) or len(anc[0][2])!=4:
        raise ValueError("missing peer network namespace")
    peer,=struct.unpack('i',anc[0][2])
    local=os.open('/proc/self/ns/net',os.O_RDONLY)
    libc=C.CDLL(None,use_errno=True)
    def enter(fd):
        if libc.setns(fd,0x40000000):raise OSError(C.get_errno(),"setns")
    try:
        if os.fstat(peer).st_ino==os.fstat(local).st_ino:yield
        else:
            enter(peer)
            try:yield
            finally:enter(local)
    finally:os.close(peer);os.close(local)

def direct_regions(blocks):
    # Join adjacent allocations only. Never transfer a gap in the allocator.
    ranges = []
    for address, length in blocks:
        if address <= 0 or length <= 0:
            raise ValueError('invalid device region')
        if ranges:
            start, previous = ranges[-1]
            end = start + previous
            if address < end:
                raise ValueError('overlapping device ranges')
            if address == end:
                ranges[-1] = (start, previous + length)
                continue
        ranges.append((address, length))
    return [(address + offset, min(SLAB, size - offset))
            for address, size in ranges for offset in range(0, size, SLAB)]

def layout_hash(blocks):
    return hashlib.sha256(json.dumps(blocks,separators=(',',':')).encode()).hexdigest()

def transfer(sock, card, blocks, receipt=None):
    op='save' if receipt is None else 'restore'
    size=sum(n for _,n in blocks)
    meta=dict(key=uuid.uuid4().hex if receipt is None else receipt['key'],size=size,layout=layout_hash(blocks),card=card)
    if receipt is not None and receipt!=meta:raise ValueError('snapshot layout or keeper card changed')
    begin=time.monotonic()
    with socket.socket(socket.AF_UNIX) as s:
        regions = direct_regions(blocks)
        lengths = [length for _, length in regions]
        s.settimeout(180)
        s.connect(str(sock))
        netfd(s)
        send_msg(s, op=op, lengths=lengths, **meta)
        if message(s)!=dict(ready=True,protocol=3):raise RuntimeError('keeper refused transfer')
        torch.npu.synchronize()
        with group(s, 0) as exchange:
            connected = time.monotonic()
            exchange(regions, 0 if op == 'save' else 1)
            completed = time.monotonic()
        send_msg(s,completed=True)
        if message(s)!=dict(committed=meta['key']):raise IOError('keeper did not confirm snapshot')
    return meta,dict(regions=len(regions),total_s=time.monotonic()-begin,setup_s=connected-begin,transfer_s=completed-connected)

def serve(sock,card):
    if os.environ.get('ASCEND_RT_VISIBLE_DEVICES')!=str(card) or torch.npu.device_count()!=1:
        raise RuntimeError('keeper requires one explicitly mapped physical card')
    torch.npu.set_device(0)
    states={}
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(sock));os.chmod(sock,0o600);server.listen(1)
        while True:
            conn,_=server.accept()
            with conn:
                try:
                    conn.settimeout(180)
                    with peer_network(conn):
                        req=message(conn);op=req.pop('op');key=req['key'];size=req['size']
                        if req['card']!=card or size<=0 or op not in ('restore','save'):raise ValueError('invalid transfer')
                        lengths = req['lengths']
                        if (not lengths or any(type(n) is not int or not 0 < n <= SLAB for n in lengths)
                                or sum(lengths) != size):
                            raise ValueError('invalid region lengths')
                        if op=='save':
                            if key in states:raise ValueError('duplicate key')
                            free,_=torch.npu.mem_get_info()
                            if size+(1<<30)>free:raise MemoryError('insufficient backup HBM for payload and reserve')
                            data = [torch.empty(n, dtype=torch.uint8, device='npu') for n in lengths]
                        else:
                            saved,data=states[key]
                            if saved!=req:raise ValueError('keeper receipt mismatch')
                        send_msg(conn,ready=True,protocol=3)
                        with group(conn, 1) as exchange:
                            regions = [(x.data_ptr(), x.numel()) for x in data]
                            exchange(regions, 0 if op == 'save' else 1)
                        if message(conn)!=dict(completed=True):raise IOError('source did not confirm transfer completion')
                        if op=='save':states[key]=(req,data)
                        send_msg(conn,committed=key)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    try:send_msg(conn,error=str(e))
                    except OSError:pass

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--listen',type=Path,required=True);p.add_argument('--device',type=int,required=True)
    args=p.parse_args();serve(args.listen,args.device)
