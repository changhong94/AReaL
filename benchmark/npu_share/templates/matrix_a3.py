import re
def parse(raw):
    devices={}
    processes=[]
    header=None
    proc=False
    for line in raw.splitlines():
        p=[c.strip() for c in line.split('|')]
        if 'Process id' in line:
            proc=True
        if len(p)<5:
            continue
        if not proc and re.fullmatch(r'\d+\s+Ascend910\S*',p[1]):
            n,name=p[1].split()
            power,temp,*_=p[3].split()
            header=(int(n),name,p[2],float(power) if power!='-' else None,float(temp))
        elif header and not proc and re.fullmatch(r'\d+\s+\d+',p[1]) and ':' in p[2]:
            chip,phy=map(int,p[1].split());n,name,health,power,temp=header
            assert 2*n+chip==phy
            nums=re.findall(r'\d+(?:\.\d+)?',p[3])
            assert len(nums)==5
            util,used,total=map(float,(nums[0],nums[3],nums[4]))
            devices[str(phy)]=dict(health=health,name=name,power_w=power,temperature_c=temp,aicore=util,hbm_used_mb=used,hbm_total_mb=total,hbm_used_pct=100*used/total,bus_id=p[2],memory_raw=p[3],module=n,chip=chip)
            header=None
        elif proc and p[2].isdigit():
            n,chip=map(int,p[1].split())
            processes.append(dict(device=str(2*n+chip),chip=str(chip),pid=int(p[2]),name=p[3],memory_mb=float(p[4])))
    return devices,processes

def validate_idle(raw,devices,processes,selected):
    chosen={str(x) for x in selected}
    idle=set()
    for m in re.finditer(r'No running processes found in NPU\s+(\d+)(?:\s*[,/:]?\s*(?:Chip|chip)\s*[:=]?\s*(\d+))?',raw,re.I):
        n=int(m[1]);chips=[int(m[2])] if m[2] is not None else [0,1]
        idle.update(str(2*n+c) for c in chips)
    if 'Process id' not in raw or not chosen or not chosen<=idle or any(devices.get(k,{}).get('health')!='OK' for k in chosen) or any(p['device'] in chosen for p in processes):
        raise RuntimeError(f'Idle/health evidence incomplete for {chosen-idle}; devices={len(devices)}; owners={len(processes)}')
