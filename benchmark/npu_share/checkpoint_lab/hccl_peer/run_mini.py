import experiment as ex
#!/usr/bin/env python3
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import tempfile
import time

ROOT = Path(__file__).resolve().parent
WORK = Path('/mnt/nvme2/r034-peer-trials')
DAEMON = 'unix:///mnt/nvme2/r034-native-67/d.sock'
MODEL = Path('/mnt/nvme0/LLMs/qwen2-500M')
IMAGE = 'r034/c01-flat:200'
CARD = 6

ENTRY = """#!/usr/bin/env bash
exec </dev/null >>"/trial/$1.log" 2>&1
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -eu
export PATH=/usr/local/python3.11.10/bin:$PATH
export PYTHONPATH=/opt/areal-runtime/vllm:/opt/areal-runtime/vllm-ascend:${PYTHONPATH:-}
export LD_LIBRARY_PATH=/usr/local/python3.11.10/lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
cd /trial
exec python3 -u /trial/engine.py
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--backup-device', type=int, help='use the peer HBM keeper on this physical card instead of disk')
    parser.add_argument('--keeper-dir',type=Path,help='Reuse an existing owner-only peer keeper directory')
    parser.add_argument('--keep-backup',action='store_true',help='Leave the volatile HBM keeper alive after successful validation')
    parser.add_argument('--ram-image', action='store_true',
                        help='Use a temporary private tmpfs CRIU image for a single HCCL restore')
    from numa_audit import arguments
    parser.add_argument("--profile", choices=("mini", "qwen2-7b-live"), default="mini")
    args = arguments(parser)
    global MODEL
    payload = ROOT
    if args.profile == "qwen2-7b-live":
        payload = ROOT / "profiles/qwen2_7b_live"
        MODEL = Path("/mnt/nvme0/LLMs/Qwen2-7B")
    if args.ram_image and (args.backup_device is None or args.keep_backup):
        parser.error('--ram-image needs a one-shot peer backup')
    if args.ram_image:
        if sp.check_output(['findmnt','-no','FSTYPE','-T','/dev/shm'],text=True).strip() != 'tmpfs':
            parser.error('/dev/shm must be tmpfs for --ram-image')
        if shutil.disk_usage('/dev/shm').free < 8 * 2**30:
            parser.error('insufficient tmpfs space')
    if (args.keeper_dir or args.keep_backup) and args.backup_device is None:
        parser.error('Keeper options require --backup-device')
    if args.ram_image:
        for name in ('docker.pid', 'ct.pid'):
            pid = (ex.D / name).read_text().strip()
            if not os.path.samefile('/dev/shm', Path('/proc') / pid / 'root/dev/shm'):
                parser.error('tmpfs is not shared with ' + name)
    requested = {}
    for item in args.env:
        key, sep, value = item.partition('=')
        if not sep or not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*', key):
            parser.error('Expected --env KEY=VALUE')
        if key in ('ASCEND_RT_VISIBLE_DEVICES', 'ASCEND_VISIBLE_DEVICES', 'DOCKER_HOST', 'LD_PRELOAD'):
            parser.error('Device selection and daemon are fixed')
        requested[key] = value

    if args.backup_device is not None:
        if args.backup_device < 0 or args.backup_device == CARD:parser.error('backup device must differ from the engine device')
        requested.update(MINI_HBM_MODE='hccl',R034_BACKUP_DEVICE=str(args.backup_device))
    else:
        requested['MINI_HBM_MODE']='external'
    for file in (payload/'engine.py', payload/'mini_state.py', MODEL/'config.json'):
        if not file.is_file():
            raise FileNotFoundError(file)
    with open(Path('/mnt/nvme2/r034-vllm-mini-dec09/card6.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ex.pid=int((ex.D/'docker.pid').read_text())
        ex.original=ex.last=ex.CFG.read_bytes()
        assert ex.ALIAS not in json.loads(ex.original).get('runtimes',{})
        ex.config()
        try:
            if args.backup_device is None:run(args.timeout,requested,policy=args,payload=payload)
            else:
                from keeper import keeper
                with keeper(DAEMON,IMAGE,args.backup_device,args.keeper_dir,args.keep_backup) as directory:
                    run(args.timeout,requested,directory,ram_image=args.ram_image,policy=args,payload=payload)
        finally:
            original=ex.original
            opts=json.loads(original);opts.setdefault('runtimes',{})
            ex.original=json.dumps(opts).encode();ex.config(remove=True)
            ex.original=original;ex.config(remove=True)

def run(timeout, requested, keeper_dir=None, ram_image=False, *, policy, payload):
    env = dict(os.environ, DOCKER_HOST=DAEMON)
    args = ['docker', '--host', DAEMON]
    def docker(*argv, seconds=600):
        return sp.check_output([*args, *argv], env=env, text=True, timeout=seconds).strip()

    cards = sp.check_output(['npu-smi','info'], text=True, timeout=20)
    if not re.search(r'No running processes found in NPU\s+6\b',cards):
        raise RuntimeError('Card 6 is occupied or its idleness could not be verified')
    for path in ('/tmp','/mnt/nvme2'):
        if shutil.disk_usage(path).free < 20*2**30:
            raise RuntimeError(f'Checkpoint space under {path} is below 20 GiB')
    WORK.mkdir(exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%SZ')
    trial = Path(tempfile.mkdtemp(prefix=f'run-{stamp}-',dir=WORK))
    name = 'r034-vmini-' + trial.name
    print(f'TRIAL={trial}\nCONTAINER={name}',flush=True)
    for file in ['engine.py','mini_state.py','hccl_vault.py']:
        shutil.copy2((ROOT if file == "hccl_vault.py" else payload) / file, trial/file)
    (trial/'entry.sh').write_text(ENTRY)
    (trial/'plog').mkdir()
    (trial/'npu-before.log').write_text(cards)
    time0 = time.monotonic()
    def mark(event, **fields):
        record = dict(event=event, wall_ns=time.time_ns(), elapsed_s=round(time.monotonic()-time0,6), **fields)
        with open(trial/'host.jsonl','a') as out:
            print(json.dumps(record),file=out)
        print(event, record['elapsed_s'], fields, flush=True)
    def timed(event, fn):
        mark(event+'_begin')
        begin = time.monotonic()
        value=fn()
        mark(event+'_end', duration_s=round(time.monotonic()-begin,6), result=value)
        return value
    def wait_file(filename):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if (trial/filename).is_file(): return
            if (trial/'FAIL').exists() or docker('inspect','-f','{{.State.Running}}',name)!='true':
                raise RuntimeError(f'Exited before {filename}, inspect {trial}/engine.log')
            time.sleep(.25)
        raise TimeoutError(f'Waiting for {filename}')
    opts = ['create','--name',name,'--network','none','--shm-size','1g',
            '--runtime',ex.ALIAS,'--privileged','--volume','/dev/null:/dev/davinci7:ro']
    for node in ['/dev/davinci6','/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc']:
        opts += ['--device', node]
    for source, target, mode in [(trial,'/trial','rw'),(MODEL,'/model','ro'),
              ('/usr/local/Ascend/driver','/usr/local/Ascend/driver','ro'),
              ('/usr/local/dcmi','/usr/local/dcmi','ro'), ('/usr/local/sbin/npu-smi','/usr/local/bin/npu-smi','ro')]:
        opts += ['--volume', f'{source}:{target}:{mode}']
    environment = {'ASCEND_RT_VISIBLE_DEVICES':'6','ASCEND_VISIBLE_DEVICES':'6',
                   'ASCEND_PROCESS_LOG_PATH':'/trial/plog','VLLM_HOST_IP':'127.0.0.1',
                   'GLOO_SOCKET_IFNAME':'lo','HCCL_SOCKET_IFNAME':'lo','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1', **requested}
    if requested.get('MINI_HBM_MODE')=='hccl':
        opts+=['-v',str(keeper_dir)+':/vault:ro']
        environment.update(HCCL_CONNECT_TIMEOUT='120',HCCL_EXEC_TIMEOUT='300',HCCL_IF_IP='127.0.0.1')
    for key,val in environment.items(): opts += ['-e',f'{key}={val}']
    from numa_audit import Audit
    audit = None
    try:
        image_id = docker('image','inspect','-f','{{.Id}}',IMAGE)
        audit = Audit(policy,trial,CARD,image_id,MODEL,environment,ex.pid)
        if audit.node is not None:
            opts += ['--cpuset-mems',str(audit.node)]
        mark('numa_plan',policy=audit.policy,node=audit.node,source=audit.reason,pci_node=audit.device_node)
    except Exception as exc:
        if policy.numa_policy == 'bind':
            raise
        print('WARN NUMA_AUDIT unavailable',str(exc),file=__import__('sys').stderr)
    success = False
    opts += ['--entrypoint','bash',IMAGE,'/trial/entry.sh','engine']
    created=False
    try:
        container_id = timed('create',lambda:docker(*opts, seconds=timeout))
        created = True
        docker_root = docker('info','-f','{{.DockerRootDir}}')
        mark('parameters', image_id=docker('inspect','-f','{{.Image}}',name),
             dev=6,model=str(MODEL),env=environment)
        timed('cold_start',lambda:docker('start',name))
        wait_file('ready');mark('engine_snapshot_ready')
        if audit: audit.sample('pre_checkpoint',docker,name)
        if ram_image:
            checkdir = Path(tempfile.mkdtemp(prefix=trial.name+'-image-', dir='/dev/shm'))
        else:
            checkdir = WORK / (trial.name+'-image')
            checkdir.mkdir()
        work=WORK/(trial.name+'-criu-work');work.mkdir()
        timed('checkpoint',lambda:sp.check_call(['ctr','-a',str(ex.D/'ct.sock'),'-n','r034-67','tasks','checkpoint','--exit','--image-path',str(checkdir),'--work-path',str(work),container_id],timeout=timeout))
        if docker('inspect','-f','{{.State.Running}}',name)!='false':
            raise RuntimeError('Container is still running after checkpoint')
        assert (checkdir/'inventory.img').exists()
        if checkdir.is_dir():
            items=[(p, p.stat()) for p in checkdir.rglob('*') if p.is_file()]
            mark('checkpoint_size', directory=str(checkdir),
                 logical_bytes=sum(s.st_size for p,s in items),
                 allocated_bytes=sum(s.st_blocks*512 for p,s in items))
        ex.config(checkdir)
        timed('restore',lambda:docker('start',name,seconds=timeout))
        timed('restore_single_device_mask',lambda:docker('exec',name,'sh','-c',(ROOT/'post-restore-single-device.sh').read_text()))
        if audit: audit.sample('pre_resume',docker,name)
        (trial/'resume').touch();mark('resume_released')
        rc = timed('wait_exit',lambda:docker('wait',name,seconds=timeout))
        if rc!='0' or not (trial/'PASS').is_file():
            raise RuntimeError(f'Exit={rc}, PASS={(trial/"PASS").is_file()}. Inspect engine.log')
        checks = [json.loads(line)['phase'] for line in (trial/'state.jsonl').read_text().splitlines()]
        if 'device_check_pass' not in checks:
            raise RuntimeError('Missing restored-engine NPU probe')
        if ram_image:
            shutil.rmtree(checkdir)
            mark('ram_image_released')
        success = True
        mark('PASS')
    except BaseException as exc:
        mark('FAILED',error=str(exc))
        if created:
            try:
                if docker('inspect','-f','{{.State.Running}}',name)=='true':
                    docker('stop','--time','10',name,seconds=30)
            except Exception as stop_error:
                mark('cleanup_error',error=str(stop_error))
        raise

    finally:
        if audit:
            try:
                audit.finish(success)
            except Exception as exc:
                print('WARN NUMA_AUDIT write failed',str(exc),file=__import__('sys').stderr)

if __name__=='__main__': main()
