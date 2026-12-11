"""Manage the optional, single-card HCCL keeper for the isolated 200 test runtime."""
import contextlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid

@contextlib.contextmanager
def keeper(daemon, image, card, directory=None, retain=False):
    if directory is not None:
        directory = directory.resolve(strict=True)
        entry = directory.stat()
        if entry.st_uid != os.geteuid() or stat.S_IMODE(entry.st_mode) & 0o077 or not (directory/'vault.sock').is_socket():
            raise ValueError('Expected an owner-only keeper directory with a live socket')
        yield directory
        return

    cards = subprocess.check_output(['npu-smi', 'info'], text=True)
    if not re.search(r'No running processes found in NPU\s+'+str(card)+r'\b', cards):
        raise RuntimeError(f'NPU {card} is occupied or unavailable')
    node = Path('/dev') / f'davinci{card}'
    if not node.is_char_device():
        raise FileNotFoundError(node)
    directory = Path(tempfile.mkdtemp(prefix='r034-hbm-keeper-',dir='/mnt/nvme2'))
    shutil.copy2(Path(__file__).with_name('hccl_vault.py'), directory/'hccl_vault.py')
    name = 'r034-hbm-' + uuid.uuid4().hex[:12]
    docker = ['docker','--host',daemon]
    spec = ['--name',name,'--privileged','--network','none','--shm-size','1g',
            '-v',f'{directory}:/lab','-v','/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro',
            '-v','/usr/local/dcmi:/usr/local/dcmi:ro','--device',str(node)]
    for other in Path('/dev').glob('davinci[0-9]*'):
        if other!=node:spec.extend(['-v',f'/dev/null:{other}:ro'])
    for env in [f'ASCEND_RT_VISIBLE_DEVICES={card}',f'ASCEND_VISIBLE_DEVICES={card}',
                'HCCL_SOCKET_IFNAME=lo','HCCL_IF_IP=127.0.0.1','HCCL_CONNECT_TIMEOUT=120','HCCL_EXEC_TIMEOUT=300']:
        spec.extend(['-e',env])
    cmd = ('source /usr/local/Ascend/cann-9.1.0/set_env.sh; '
           'export LD_LIBRARY_PATH=/usr/local/python3.11.10/lib:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH; '
           'exec /usr/local/python3.11.10/bin/python3 -u /lab/hccl_vault.py --listen /lab/vault.sock --device "$1"')
    started=time.monotonic()
    created=False
    success=False
    try:
        subprocess.run(docker+['create',*spec,'--entrypoint','bash',image,'-lc',cmd,'keeper',str(card)],check=True)
        created=True
        subprocess.run(docker+['start',name],check=True)
        deadline=time.monotonic()+180
        while not (directory/'vault.sock').is_socket():
            if time.monotonic()>=deadline or subprocess.check_output(docker+['inspect','-f','{{.State.Running}}',name],text=True).strip()!='true':
                raise RuntimeError(f'Keeper failed to initialize: {name}')
            time.sleep(.5)
        print(f'KEEPER={name}  DIRECTORY={directory}  NPU={card}  KEEPER_READY_S={time.monotonic()-started:.3f}',flush=True)
        yield directory
        success=True
    finally:
        if created and not (retain and success):
            with (directory/'keeper.log').open('w') as dest:
                subprocess.run(docker+['logs',name],stdout=dest,stderr=subprocess.STDOUT)
            subprocess.run(docker+['rm','-f',name],check=True)
            (directory/'vault.sock').unlink(missing_ok=True)
