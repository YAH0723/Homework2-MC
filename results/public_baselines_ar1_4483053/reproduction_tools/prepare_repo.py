#!/usr/bin/env python3
"""Create a separate lightweight checkout; never alter an existing project."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile
from baselines import source_check
from doctor import PIN

SNAPSHOT = Path(__file__).resolve().with_name('repo_snapshot.tar.gz')
SNAPSHOT_SHA256 = '450193bd643c37f67ce0d29c0baae9d9042c4a770e4e82f4e8f386b7735a6259'

def unpack_snapshot(stage):
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != SNAPSHOT_SHA256:
        raise RuntimeError('附带源码压缩包校验失败，请重新下载完整工具包。')
    with tarfile.open(str(SNAPSHOT), 'r:gz') as archive:
        for member in archive.getmembers():
            path = Path(member.name)
            if (path.is_absolute() or '..' in path.parts or
                    not path.parts or path.parts[0] != 'repo' or
                    not (member.isfile() or member.isdir())):
                raise RuntimeError('附带源码压缩包包含不支持的路径或文件类型。')
        archive.extractall(str(stage))

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo',default=str(Path.home()/'projects/Homework2-MC-baselines'))
a=p.parse_args();dest=Path(a.repo).expanduser().resolve()
if dest.exists():
    source_check(dest)
    print('复用已校验的独立基线仓库：'+str(dest))
else:
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=dest.name+'.prepare-',dir=str(dest.parent)))
    work=stage/'repo'
    commands=[
        ['git','-c','http.version=HTTP/1.1','clone','--filter=blob:none','--no-checkout','--depth','1','https://github.com/YAH0723/Homework2-MC.git',str(work)],
        ['git','-C',str(work),'sparse-checkout','set','--no-cone','/*','!/runs/','!/weights/'],
        ['git','-C',str(work),'-c','http.version=HTTP/1.1','fetch','--depth','1','origin',PIN],
        ['git','-C',str(work),'checkout','--detach',PIN],
    ]
    try:
        if SNAPSHOT.is_file():
            print('使用工具包内已核验的固定版本源码，无需连接GitHub。', flush=True)
            unpack_snapshot(stage)
        else:
            for cmd in commands:subprocess.run(cmd,check=True)
        source_check(work)
        work.rename(dest);stage.rmdir()
    except Exception:
        print('准备失败；诊断文件保留在：'+str(stage))
        raise
    print('SOURCE_CHECK_OK '+str(dest))
