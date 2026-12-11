"""NUMA policy and end-of-trial placement audit for the single-engine harness."""
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path('/sys/devices/system/node')


def expand(text):
    result = set()
    for r in text.strip().split(','):
        lo, _, hi = r.partition('-')
        result.update(range(int(lo), int(hi or lo) + 1))
    return result


def status(pid, field):
    s = Path(f'/proc/{pid}/status').read_text()
    return expand(re.search(rf'^{field}:\s*(.+)$', s, re.M)[1])


def pages(text):
    counts = collections.Counter()
    for line in text.splitlines():
        if 'anon=' in line and 'file=' not in line:
            for node, n in re.findall(r'N(\d+)=(\d+)', line):
                counts[int(node)] += int(n)
    return dict(counts)


def verdict(selected, cpu_nodes, mems, counts):
    if len(cpu_nodes) != 1:
        return 'WARN', 'CPU placement ambiguous'
    local = cpu_nodes[0]
    if selected is not None and selected != local:
        return 'ERROR', 'selected node differs from engine CPU node'
    if local not in mems:
        return 'ERROR', 'local memory excluded by cpuset'
    if not sum(counts.values()):
        return 'WARN', 'anonymous memory unavailable'
    if counts.get(local, 0) * 2 < sum(counts.values()):
        return 'ERROR', 'majority of anonymous pages remote'
    if counts.get(local, 0) < sum(counts.values()):
        return 'WARN', 'mixed placement'
    return 'OK', 'local'


def arguments(parser):
    parser.add_argument('--numa-policy', choices=['auto','bind','default'])
    parser.add_argument('--numa-node', '--engine-mem-node', type=int, dest='engine_mem_node')
    parser.add_argument('--numa-min-free-mib', type=int, default=8192)
    args = parser.parse_args()
    args.numa_policy = args.numa_policy or ('bind' if args.engine_mem_node is not None else 'default')
    if (args.numa_policy == 'bind') != (args.engine_mem_node is not None):
        parser.error('Only bind takes and requires --numa-node')
    if args.numa_min_free_mib < 1:
        parser.error('Expected positive memory floor')
    return args


class Audit:
    def __init__(self, args, trial, card, image, model, env, daemon_pid):
        self.trial = trial
        self.samples = []
        self.policy = args.numa_policy
        self.node = args.engine_mem_node
        self.reason = self.policy
        self.topo = {int(p.name[4:]): expand((p/'cpulist').read_text())
                     for p in ROOT.glob('node[0-9]*')}
        board = subprocess.check_output(['npu-smi','info','-t','board','-i',str(card),'-c','0'],
                                        text=True, timeout=15)
        self.pci = re.search(r'PCIe Bus Info\s*:\s*([0-9a-fA-F:.]+)',board)[1].lower()
        self.device_node = int((Path('/sys/bus/pci/devices')/self.pci/'numa_node').read_text())
        allowed = status(daemon_pid,'Mems_allowed_list')
        cpus = status(daemon_pid,'Cpus_allowed_list')
        key = [os.uname().nodename,card,self.pci,image,str(model),env,
               sorted(allowed),sorted(cpus),{n:sorted(v) for n,v in self.topo.items()}]
        self.key = hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
        self.cache = trial.parent/('numa-'+self.key+'.json')
        if self.policy == 'auto':
            self.reason = 'no matching engine observation; observe without binding'
            if self.cache.is_file():
                data = json.loads(self.cache.read_text())
                if data['key'] == self.key and data['cpus'] and set(data['cpus']) <= cpus:
                    nodes = self.nodes(data['cpus'])
                    if len(nodes) == 1:
                        self.node = nodes[0]
                        self.reason = 'observed engine affinity'
        if self.node is not None:
            valid = self.node in allowed and self.node in self.topo and bool(cpus & self.topo[self.node])
            if valid:
                info = (ROOT/f'node{self.node}'/'meminfo').read_text()
                valid = int(re.search(r'MemFree:\s+(\d+)',info)[1]) >= args.numa_min_free_mib*1024
            if not valid:
                if self.policy == 'bind':
                    raise ValueError('Requested node unavailable or below memory floor')
                self.node = None
                self.reason = 'node unavailable or below memory floor'

    def nodes(self, cpus):
        return sorted(n for n, group in self.topo.items() if group.intersection(cpus))

    def sample(self, stage, docker, name):
        try:
            pid = int(docker('inspect','-f','{{.State.Pid}}',name,seconds=10))
            if pid <= 0:
                raise ValueError('inactive engine')
            current = os.sched_getaffinity(pid)
            before = sorted(current)
            if stage == 'pre_resume' and self.policy in ('auto', 'bind') and self.samples:
                prior = set(self.samples[0].get('cpus', []))
                if prior and prior < current and len(self.nodes(prior)) == 1:
                    # Same container on the same host. Never expand the restored mask.
                    os.sched_setaffinity(pid, prior)
                    current = os.sched_getaffinity(pid)
            cpus = sorted(current)
            mems = sorted(status(pid,'Mems_allowed_list'))
            nodes = self.nodes(cpus)
            counts = pages(Path(f'/proc/{pid}/numa_maps').read_text())
            level, reason = verdict(self.node,nodes,mems,counts)
            self.samples.append(dict(stage=stage,pid=pid,original_cpus=before,cpus=cpus,cpu_nodes=nodes,
                                     allowed_mems=mems,anon_pages=counts,level=level,reason=reason))
        except Exception as exc:
            self.samples.append(dict(stage=stage,level='WARN',reason=str(exc)))

    def finish(self, success):
        levels = [s['level'] for s in self.samples]
        level = 'ERROR' if 'ERROR' in levels else 'WARN' if 'WARN' in levels or len(levels)!=2 else 'OK'
        result = dict(level=level,policy=self.policy,selected=self.node,source=self.reason,
                      pci=self.pci,pci_node=self.device_node,samples=self.samples,engine_pass=success)
        print(level,'NUMA_AUDIT',json.dumps(result),file=sys.stderr,flush=True)
        (self.trial/'numa-audit.json').write_text(json.dumps(result,indent=2))
        if success and len(levels)==2:
            a,b = self.samples
            if len(a.get('cpu_nodes',[]))==1 and a.get('cpus')==b.get('cpus'):
                tmp = self.trial/'observed.json'
                tmp.write_text(json.dumps(dict(key=self.key,cpus=a['cpus'],trial=str(self.trial))))
                os.replace(tmp,self.cache)
            elif self.cache.exists():
                self.cache.unlink()
