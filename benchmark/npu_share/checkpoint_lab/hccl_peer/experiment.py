from pathlib import Path
import contextlib,fcntl,hashlib,json,os,re,shutil,signal,subprocess as sp,sys,time,uuid,threading
from concurrent.futures import ThreadPoolExecutor
Q=Path(__file__).resolve().parent; B=Q.parent
D=Path('/mnt/nvme2/r034-native-67');CFG=D/'daemon.json';ALIAS='r034-local-'+Q.name.rsplit('-',1)[-1]
def docker(*args,timeout=600):return sp.check_output(['docker','-H','unix://'+str(D/'d.sock'),*args],text=True,timeout=timeout).strip()
def atomic(p,data):
 tmp=p.with_name(p.name+'.'+ALIAS)
 with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def config(path=None,remove=False):
 global last
 assert CFG.read_bytes()==last, 'private daemon config changed externally'
 opts={'BinaryName':'runc','Root':str(D/'exec/runtime-runc')}
 if path:opts['CriuImagePath']=str(path)
 work=json.loads(original)
 if not remove:work.setdefault('runtimes',{})[ALIAS]={'runtimeType':'io.containerd.runc.v2','options':opts}
 nextval=original if remove else (json.dumps(work)+'\n').encode()
 if last!=nextval:atomic(CFG,nextval);last=nextval
 os.kill(pid,signal.SIGHUP)
 for _ in range(100):
  runtimes=json.loads(docker('info','-f','{{json .Runtimes}}'));rt=runtimes.get(ALIAS)
  if (remove and rt is None) or (not remove and rt and rt.get('options')==opts):return
  time.sleep(.15)
 raise RuntimeError('reload not confirmed: '+repr(rt))
