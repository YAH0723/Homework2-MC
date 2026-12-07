from pathlib import Path
from time import monotonic,sleep
import json
import psutil

root=Path(__file__).resolve().parent
cpu=psutil.cpu_percent()
start=monotonic()
with (root/"resources-retry.jsonl").open("x",buffering=1) as f:
    while monotonic()-start<1230 and not (root/"finished").exists():
        a=psutil.virtual_memory()
        java=[p.info["pid"] for p in psutil.process_iter(["pid","name","status"])
              if p.info["name"]=="java" and p.info["status"]!="zombie"]
        f.write(json.dumps(dict(elapsed=round(monotonic()-start,1),memory_mib=round((a.total-a.available)/2**20,2),
                                cpu_pct=psutil.cpu_percent(),java_processes=java))+"\n")
        sleep(20)
