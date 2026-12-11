# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from areal.engine.vllm_ext import launch_ports as ports


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux abstract sockets"
)
def test_simultaneous_engines(monkeypatch):
    candidates = ports.find_free_ports(9)

    def choose(count, exclude_ports):
        return [next(p for p in candidates if p not in exclude_ports)]

    monkeypatch.setattr(ports, "find_free_ports", choose)
    barrier = Barrier(8, timeout=10)

    def launch(_):
        with ports.rendezvous_lease(candidates[0]) as (port, fd):
            os.fstat(fd)
            barrier.wait()
            return port

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(launch, range(8))) == set(candidates[1:])


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux abstract sockets"
)
def test_lease_survives_exec(monkeypatch):
    candidates = ports.find_free_ports(3)
    monkeypatch.setattr(
        ports,
        "find_free_ports",
        lambda count, exclude_ports: [
            next(p for p in candidates if p not in exclude_ports)
        ],
    )
    with ports.rendezvous_lease(candidates[0]) as (first, fd):
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys;sys.stdin.read()"],
            stdin=subprocess.PIPE,
            pass_fds=(fd,),
        )
    try:
        with ports.rendezvous_lease(candidates[0]) as (second, _):
            assert second != first
    finally:
        child.communicate(timeout=10)
    with ports.rendezvous_lease(candidates[0]) as (again, _):
        assert again == first


@pytest.mark.parametrize("explicit", [True, False])
def test_launch_env(monkeypatch, explicit):
    from areal.engine import vllm_remote as remote

    monkeypatch.setenv("AREAL_AUTO_MEMORY", "1")
    monkeypatch.delenv("VLLM_PORT", raising=False)
    if explicit:
        monkeypatch.setenv("VLLM_PORT", "29090")
    args = {"port": 29091}
    monkeypatch.setattr(
        remote.vLLMConfig, "build_cmd_from_args", lambda x: ["server", str(x["port"])]
    )
    monkeypatch.setattr(remote.subprocess, "Popen", lambda cmd, **kw: (cmd, kw))
    cmd, kw = remote.VLLMBackend().launch_server(args)
    assert cmd == ["server", "29091"]
    if explicit:
        assert kw["env"]["VLLM_PORT"] == "29090"
        assert "pass_fds" not in kw
    else:
        assert int(kw["env"]["VLLM_PORT"]) != args["port"]
        assert len(kw["pass_fds"]) == 1
