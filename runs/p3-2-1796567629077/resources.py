from pathlib import Path
from time import sleep,monotonic
import json
import psutil

root=Path(__file__).resolve().parent
start=monotonic()
cpu=psutil.cpu_percent()
with (root/"wsl-resource-samples.jsonl").open("x",buffering=1) as f:
    while monotonic()-start<5420 and not (root/"eval-done").exists():
        m=psutil.virtual_memory()
        java=sum(p.info["name"]=="java" and p.info["status"]!="zombie"
                 for p in psutil.process_iter(["name","status"]))
        f.write(json.dumps(dict(offset=round(monotonic()-start,1),wsl_total_mib=round(m.total/2**20,1),
                                wsl_used_mib=round((m.total-m.available)/2**20,1),
                                wsl_available_mib=round(m.available/2**20,1),
                                cpu_pct=psutil.cpu_percent(),java=java))+"\n")
        sleep(12)
