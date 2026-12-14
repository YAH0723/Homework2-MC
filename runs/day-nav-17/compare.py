import mc_rl,sys,runpy
from pathlib import Path
base=Path(__file__).resolve().parent
if sys.argv[1]=='before':
    mc_rl.__path__.insert(0,str(base/'before/mc_rl'))
import mc_rl.teacher_navigation as navigation
print('source',navigation.__file__)
runpy.run_path(str(base/sys.argv[2]))
