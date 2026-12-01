import json
import os
from concurrent.futures import ThreadPoolExecutor

from areal.utils import request_trace as trace


def test_immediate_concurrent_records_and_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("AREAL_REQUEST_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("AREAL_REUSE_TRACE_FD", "1")
    trace.emit("ready", value=2)
    path = tmp_path / f"events-{os.getpid()}.jsonl"
    assert json.loads(path.read_text())["value"] == 2
    with ThreadPoolExecutor(4) as workers:
        list(workers.map(lambda i: trace.emit("work", value=i), range(400)))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert sorted(r["value"] for r in rows[1:]) == list(range(400))
    path.rename(tmp_path / "rotated")
    trace.emit("new", text="测试")
    assert json.loads(path.read_text())["text"] == "测试"
    monkeypatch.setenv("AREAL_REQUEST_TRACE_DIR", str(tmp_path / "other"))
    trace.emit("reopened")
    assert (
        json.loads((tmp_path / "other" / path.name).read_text())["event"] == "reopened"
    )
    trace._close_stream()


def test_fork_owns_an_independent_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AREAL_REQUEST_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("AREAL_REUSE_TRACE_FD", "1")
    trace.emit("parent")
    pid = os.fork()
    if pid == 0:
        try:
            trace.emit("child")
        except BaseException:
            os._exit(1)
        os._exit(0)
    assert os.waitpid(pid, 0) == (pid, 0)
    trace.emit("parent-again")
    assert json.loads((tmp_path / f"events-{pid}.jsonl").read_text())["pid"] == pid
    assert len((tmp_path / f"events-{os.getpid()}.jsonl").read_text().splitlines()) == 2
    trace._close_stream()
