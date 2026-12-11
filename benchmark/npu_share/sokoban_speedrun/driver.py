import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

root = Path(__file__).resolve().parents[2]
os.chdir(root)
lock = (root / "queue.lock").open("a+")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
image = "sha256:6deffddcf7fec443c62c27863432120e3a194a447d57a9a748ec232724865be3"
busy = ("make-npu-busy-7cards", "make-npu-busy-card1")

def check(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)

def state(status, **kwargs):
    message = dict(status=status, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **kwargs)
    tmp = root / "seeded-reserve42/v1/state.tmp"
    tmp.write_text(json.dumps(message, ensure_ascii=False))
    tmp.replace(root / "seeded-reserve42/v1/state.json")
    print(message, flush=True)

def active_npupids():
    raw = check("npu-smi", "info")
    if "Process id" not in raw:
        raise RuntimeError("Unrecognized npu-smi process table")
    table = raw.split("Process id", 1)[1]
    rows = {int(p) for p in re.findall(r"(?m)^\|\s*\d+\s+\d+\s*\|\s*(\d+)\s*\|", table)}
    if not rows and not re.search("No running process", table, re.I):
        raise RuntimeError("No parseable NPU process state")
    return rows

def owned_stress():
    names = check("docker", "ps", "--format", "{{.Names}}").splitlines()
    current = {}
    pids = set()
    for name in busy:
        if name in names:
            cid = check("docker", "inspect", "--format", "{{.Id}}", name).strip()
            rows = check("docker", "top", cid, "-eo", "pid,args").splitlines()
            owned = {int(row.split()[0]) for row in rows[1:] if '/home/stress_npu.py' in row and row.split()[0].isdigit()}
            if not owned:
                raise RuntimeError("Stress container changed: " + name)
            pids.update(owned)
            current[name] = cid
    return current, pids

def run():
    state("waiting-for-verified-model", revision="cdbee75f17c01a7cc42f958dc650907174af0554")
    while not (root / "model.verified").exists():
        time.sleep(60)
    if not (root / "preflight.ready").exists():
        raise RuntimeError("CPU preflight has not completed")
    if (root / "model.verified").read_text().strip() != "cdbee75f17c01a7cc42f958dc650907174af0554":
        raise RuntimeError("Wrong model revision")
    while True:
        names, pids = owned_stress()
        foreign = active_npupids() - pids
        if not foreign:
            break
        state("waiting-for-free-cards", occupied_pids=sorted(foreign))
        time.sleep(60)
    label = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / "seeded-reserve42/v1/runs" / label
    run_dir.mkdir(parents=True)
    stopped = []
    container = "sokoban-d6ede2c-" + label.lower()
    try:
        for name, cid in names.items():
            subprocess.run(["docker", "stop", cid], check=True)
            stopped.append((name, cid))
        if active_npupids():
            raise RuntimeError("NPUs still busy after pausing stress")
        state("running", run=label, container=container)
        devices = [f"--device=/dev/davinci{i}" for i in range(8)]
        devices.extend(f"--device=/dev/{name}" for name in ("davinci_manager", "devmm_svm", "hisi_hdc"))
        command = ["docker", "run", "--rm", "--name", container, "--network", "host", "--shm-size", "32g",
                   *devices, "-v", f"{root}:/job", "-v", "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
                   "-v", "/usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro",
                   "-v", "/usr/local/dcmi:/usr/local/dcmi:ro", "--entrypoint", "/bin/bash", image,
                   "/job/seeded-reserve42/v1/inside.sh", label]
        with (run_dir/"console.log").open("w") as out:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
        results=[json.loads(x) for x in (run_dir/"seed42/metrics.jsonl").read_text().splitlines()]
        assert len(results)==3 and all(x["groups/used"]==16 and x["seqs"]==128 for x in results)
    finally:
        # Only clean up our own uniquely named job container before resuming the stress load.
        if container in check("docker", "ps", "--format", "{{.Names}}").splitlines():
            subprocess.run(["docker", "stop", container], check=True)
        failed = []
        for name, cid in stopped:
            if subprocess.run(["docker", "start", cid]).returncode:
                failed.append(name)
        if failed:
            raise RuntimeError(f"Could not restore {failed}")
        print("Restored", [name for name, _ in stopped], flush=True)
    state("finished", run=label, seconds=results[-1]["record_time_s"])

if __name__ == "__main__":
    def terminate(signum, frame):
        raise SystemExit(signum)
    signal.signal(signal.SIGTERM, terminate)
    try:
        run()
    except BaseException as exc:
        state("error", error=repr(exc))
        raise
