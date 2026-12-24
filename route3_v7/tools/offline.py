"""Prepare read-only audit inputs for audit.py. Use a new directory for the audit output."""
import os
import sys
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
if len(sys.argv)!=3 or not __debug__:
    raise SystemExit('python offline.py <unpacked-evidence-root> <new-output-dir>')
ev=Path(sys.argv[1]).resolve()
work=Path(sys.argv[2]).resolve()
assert all((ev/n/'validation/results.json').is_file() for n in ('v7_bc01','v7_decode01'))
work.mkdir(parents=True,exist_ok=False)
(work/'eval').mkdir()
for f in ('V7.pt','reference.json','exclude_seeds.json','eval/plan.json'):
    (work/f).symlink_to(root/f)
# audit.py writes verification receipts into dest; only the original validation directory is linked.
(work/'validation').symlink_to(ev/'v7_decode01/validation',target_is_directory=True)
(work/'v7_bc01').mkdir()
(work/'v7_bc01'/'V7.pt').symlink_to(root/'V7.pt')
(work/'v7_bc01'/'validation').symlink_to(ev/'v7_bc01'/'validation',target_is_directory=True)
env=dict(os.environ, dest=str(work),baseline=str(work/'v7_bc01'),PYTHONPATH=str(root/'src'),PYTHONDONTWRITEBYTECODE='1')
subprocess.run([sys.executable,str(root/'audit.py')],env=env,cwd=work,check=True)
import json
v=json.loads((work/'verified.json').read_text())
assert v==json.loads((ev/'v7_decode01/verified.json').read_text()) and len(v)==39
print('OK',sum(d['n'] for d in v),'decisions')
