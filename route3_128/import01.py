"""Optional read-only intake of matching pre-screening recordings; never rewrite a summary."""
import argparse, fcntl, os, shutil, tempfile
from pathlib import Path
from team import HERE, LEGACY, folder, read, resume, roster, inventory

def main():
    p=argparse.ArgumentParser()
    p.add_argument('machine',choices=['A','B','C'])
    p.add_argument('old_results',type=Path,help='旧 results/字母 目录。先停采集。')
    a=p.parse_args()
    if not __debug__:p.error('禁止跳过校验')
    old=a.old_results.resolve()
    if not (old/'jobs.json').exists():p.error('找不到原 jobs.json')
    if (old/'batch.state').exists() and (old/'batch.state').read_text().strip()=='running':
        p.error('请先在旧版暂停')
    new=HERE/'results'/a.machine
    if old==new.resolve():p.error('请先使用新目录，勿覆盖原始目录')
    original=read(old/'jobs.json')
    if not all(j['snapshot']==LEGACY and j['machine']==a.machine for j in original):
        p.error('仅支持来自同一教师版本的首版 64e15d714b6d 清单')
    jobs=roster(a.machine)
    with (HERE/'.team.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (new/'demo').mkdir(parents=True,exist_ok=True)
        for j in jobs:
            orig=dict(j,snapshot=LEGACY)
            src=folder(old,orig);dst=folder(new,j)
            if orig not in original or not (src/'ready.json').is_file():continue
            if dst.exists():
                if not resume(dst,j,True):p.error('已有不完整目标目录 '+str(dst))
                continue
            assert resume(src,j,True)
            with tempfile.TemporaryDirectory(dir=new) as tmp:
                stage=Path(tmp)/dst.name
                shutil.copytree(src,stage)
                assert resume(stage,j,True)
                stage.rename(dst)
            print('已复用原始单局',j['task'],j['seed'])
        inventory(new,jobs)
if __name__=='__main__':main()
