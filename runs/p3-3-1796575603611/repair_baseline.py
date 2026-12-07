from pathlib import Path
import json
import shutil

root=Path(__file__).resolve().parent
baseline=root/"baseline"
summary=baseline/"summary.json"
orig=baseline/"first-launch-summary.json"
if not orig.exists():
    shutil.copyfile(summary,orig)
old=json.loads(orig.read_text(encoding="utf-8"))
source=baseline/"start-2031/full-result.json"
r=json.loads(source.read_text(encoding="utf-8"))
a=[{**r,"role":"start","checkpoint":"runs/p3-2-1796567629077/dagger/bc.pt"}]
cont=root/"baseline-cont/summary.json"
wall=old["wall_s"]
if cont.exists():
    new=json.loads(cont.read_text(encoding="utf-8"))
    a.extend(new["attempts"])
    wall+=new["wall_s"]
patched=dict(wall_s=round(wall,2),attempts=a,first_launch_reporting_error=True,
             raw_summaries=["baseline/first-launch-summary.json","baseline-cont/summary.json"])
summary.write_text(json.dumps(patched,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

