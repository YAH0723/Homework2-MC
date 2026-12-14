"""Only the teacher navigation changes on top of the local development state."""
from pathlib import Path
import difflib
import subprocess

folder = Path(__file__).resolve().parent
before = folder.parent / 'day-nav-01/before'
old = {str(p.relative_to(before)): p for p in before.rglob('*') if p.is_file()}
old.update({'tests/test_route3_capture.py':folder/'reconstructed/tests/test_route3_capture.py',
            'mc_rl/teacher_navigation.py':None,'tests/test_teacher_navigation.py':None})
chunks = []
for name, prior in sorted(old.items()):
    content = prior.read_text() if prior else ''
    current = Path(name).read_text()
    if content == current:
        continue
    chunks.append(f'diff --git a/{name} b/{name}\n')
    if not prior:
        chunks.append('new file mode 100644\n')
    chunks.extend(difflib.unified_diff(content.splitlines(True),current.splitlines(True),
                                       'a/'+name if prior else '/dev/null', 'b/'+name))
out=folder/'changes.patch'
out.write_text(''.join(chunks))
subprocess.run(['git','apply','--check','--reverse',str(out)],check=True)
subprocess.run(['git','apply','--stat',str(out)],check=True)
