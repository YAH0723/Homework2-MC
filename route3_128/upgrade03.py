"""Read-only import of the verified prefix of a released 03 queue, into a new 04 directory."""
import argparse
import fcntl
import hashlib
import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

OLD = 'c8bd282e27788bf5efcd5625171a4a2227dff58b21a19c43b5690469e07ad3d2'
OLD_SOURCE = '44967244ac350c76567822c6c7306ca5368d68bfac02a05eb2649ae7f4787182'
OLD_PACKAGE = '195f7e7419c937c5f8287cddab0e4e43022a8c28d20c6b66ebce123e8c57ed83'
OLD_SHIFT = 'fe6bfe9c6c324207f1c847b975f2ad68f093847cc3c399011d9483b122ad02e4'


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def previous(jobs):
    if 'teacher_snapshot' in jobs[0]:
        return [dict(j, teacher_snapshot=OLD, snapshot=OLD_SHIFT) for j in jobs]
    return [dict(j, snapshot=OLD, batch=f"Team01-{j['machine']}-canopy03") for j in jobs]


def version03(jobs):
    batch = jobs[0]['batch']
    if 'teacher_snapshot' in jobs[0]:
        return dict(batch=batch, teacher=OLD, manifest=OLD_SHIFT, training_enabled=False)
    return dict(batch=batch, snapshot=OLD, source=OLD_SOURCE, package=OLD_PACKAGE)


def hashes(p):
    out = {}
    for f in sorted(p.rglob('*')):
        require(not f.is_symlink(), f'原片中含符号链接 {f}')
        if f.is_file():
            h = hashlib.sha256()
            with f.open('rb') as fp:
                for block in iter(lambda: fp.read(1024*1024), b''):
                    h.update(block)
            out[str(f.relative_to(p))] = h.hexdigest()
    return out


def effective(run, jobs):
    """Never hand an old identity to capture. A missing or changed import is fatal."""
    from team import folder, resume
    receipt = run/'import03.json'
    if not receipt.exists():
        return jobs
    record = read(receipt)
    old = previous(jobs)
    n = record['count']
    require(0 < n <= len(jobs) and record['source'] == version03(old)
            and record['target'] == jobs[0]['snapshot'] and len(record['files']) == n,
            '03 版接续清单不匹配')
    combined = old[:n] + jobs[n:]
    require(read(run/'jobs.json') == combined, '接续任务或版本不一致')
    for j in old[:n]:
        p = folder(run, j)
        require(resume(p, j) and hashes(p) == record['files'][p.name], f'已导入原片缺失或改变 {p}')
    return combined


def transfer(source, run, jobs, expected, api):
    from team import folder, resume, store
    old = previous(jobs)
    require(not run.exists(), f'{run} 已存在。请勿覆盖。已接续过请直接用正常启动命令。')
    require(source.is_dir() and source.name == run.name, '请指向旧包的 results/本组字母 目录')
    require(read(source/'jobs.json') == old, '旧版任务、组别或快照不匹配')
    meta = version03(old)
    if (source/'version.json').exists():
        require(read(source/'version.json') == meta, '旧包版本校验失败')
    else:
        # Only the original Team01 A reference runner had no version.json.
        require(run.name == 'A' and 'teacher_snapshot' not in old[0]
                and hashlib.sha256((source.parent.parent/'frozen.sha256').read_bytes()).hexdigest() == OLD,
                '缺少 03 版本记录')
    completed = []
    for j in old:
        p = folder(source, j)
        if (p/'ready.json').exists():
            require(j['round'] == len(completed)+1, '已完成记录不连续，请核对原目录')
            require(not p.is_symlink(), '不能导入链接目录')
            completed.append(j)
        else:
            require(not (p/'summary.json').exists(), f'{p} 已结算但未核验，先在原包完成核验')
    n = len(completed)
    require(n > 0 and (expected is None or n == expected),
            f'已有完整局 {n}，与预期 {expected} 不符，未开始采集')
    combined = completed + jobs[n:]
    records = {}
    with tempfile.TemporaryDirectory(dir=run.parent, prefix='.import03-') as tmp:
        dest = Path(tmp)/run.name
        (dest/'demo').mkdir(parents=True)
        for j in completed:
            src, p = folder(source, j), folder(dest, j)
            records[p.name] = hashes(src)
            shutil.copytree(src, p)
            require(hashes(p) == records[p.name] and resume(p, j, deep=True), f'原片校验失败 {p}')
            if 'teacher_snapshot' in j:
                api.check_position(p, j)
        store(dest/'jobs.json', combined)
        store(dest/'import03.json', dict(count=n, source=meta, target=jobs[0]['snapshot'], files=records))
        store(dest/'version.json', api.release(jobs, n))
        api.inventory(dest, combined)
        require(not run.exists(), '目标已存在')
        dest.rename(run)
    print(f'已保留 {n} 局，旧目录不变。')
    if n < len(jobs):
        j = jobs[n]
        print('下一局', j['round'], j['task'], j['seed'])
    else:
        print('全组已完成，无需再采。')


def main():
    require(__debug__, '不能使用 Python -O')
    ap = argparse.ArgumentParser()
    ap.add_argument('batch', choices=['01','02'])
    ap.add_argument('group', choices=list('ABC'))
    ap.add_argument('source', type=Path)
    ap.add_argument('expected', type=int, nargs='?')
    args = ap.parse_args()
    if args.batch == '01':
        import team as api
    else:
        import run02 as api
    source = args.source.resolve()
    run = api.HERE/'results'/args.group
    run.parent.mkdir(exist_ok=True)
    with ExitStack() as stack:
        locks = [run.parent/'.batch.lock', source.parent/'.batch.lock']
        if args.batch == '01':
            locks += [api.HERE/'.team.lock', source.parent.parent/'.team.lock']
        for path in locks:
            if path.exists() or path.parent in (api.HERE, run.parent):
                lock = stack.enter_context(path.open('rb' if path.exists() else 'ab'))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit('采集尚未停止，请等本局结束后再操作')
        transfer(source, run, api.roster(args.group), args.expected, api)


if __name__ == '__main__':
    main()
