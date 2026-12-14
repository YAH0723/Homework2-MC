"""Rebuild the two-track offline viewer from the local developer runs."""
import json, math, hashlib
from pathlib import Path

root = Path(__file__).resolve().parent

def read_trace(name):
    p = root.parent / name / "run/000-survive_day-86243"
    raw = (p/"trace.jsonl").read_bytes()
    result = json.loads((p/"result.json").read_text())
    assert hashlib.sha256(raw).hexdigest()==result["trace_sha"]
    rs = [json.loads(line) for line in raw.splitlines()]
    # Compare from the first surface search after food is in stock, not the
    # brief interleaved searches between two prey sightings.
    start = next((i for i,r in enumerate(rs) if r["before"]["meat"]>=2
                  and r["audit"]["day_reason"] in ("scout_surface","approach_stone","probe_stone","exposed_ore")),None)
    if start is None:
        start = next(i for i,r in enumerate(rs) if r["audit"]["day_reason"]=="scout_surface")
    points = []
    for r in rs[start:]:
        a = r["audit"]
        n = a["navigation"]
        b,c = r["before"],r["after"]
        if a["day_stage"] in ("shelter","lighting","wait") or b["coal"]>0 or b["torch"]>0:
            break
        if not points:
            points.append([int(b["ticks"]),b["x"],b["z"],r["row"],""])
        flag = n.get("coal_redirect","")
        if flag:
            points[-1][-1]=flag
        if r["executed"]=="mine_hold" and a["day_reason"]=="probe_stone":
            points[-1][-1]="stone"
        points.append([int(c["ticks"]),c["x"],c["z"],r["row"]+1,""])
    points[-1][3]-=1
    assert len(points)>1
    return dict(name=name,points=points,seed=result["episode"]["seed"],
                spawn=[rs[0]["before"][k] for k in ("x","y","z")],
                meat=result["episode"]["collected"].get("meat",0),
                coal=result["episode"]["collected"].get("coal",0),
                ticks=result["episode"]["survival_steps"])

def stats(pts):
    path=0.
    regions=set()
    entries=0
    last=None
    back=total=0
    for i,(_,x,z,_,_) in enumerate(pts):
        area=(math.floor(x/8),math.floor(z/8))
        if area!=last:
            entries+=1
            regions.add(area)
            last=area
        if not i:
            continue
        path+=math.dist((x,z),pts[i-1][1:3])
        if i>=80:
            seg=pts[i-80:i+1]
            travel=sum(math.dist(a[1:3],b[1:3]) for a,b in zip(seg,seg[1:]))
            if travel>=24:
                total+=1
                back+=math.dist(seg[0][1:3],seg[-1][1:3])<=travel*.25
    return dict(first=pts[0][0],last=pts[-1][0],decisions=len(pts)-1,walk=round(path,1),
                net=round(math.dist(pts[0][1:3],pts[-1][1:3]),1),areas=len(regions),
                entries=entries,revisits=entries-len(regions),loop_windows=back,moving_windows=total,
                redirects=sum(p[4].startswith("coal_") for p in pts),stone_hits=sum(p[4]=="stone" for p in pts))

tracks=[read_trace("day-nav-11"),read_trace("day-nav-12")]
joint = min(t["points"][-1][0]-t["points"][0][0] for t in tracks)
report={}
for t in tracks:
    pts=t["points"]
    report[t["name"]] = dict(full=stats(pts),matched=stats([p for p in pts if p[0]<=pts[0][0]+joint]),
                             spawn=t["spawn"],coal=t["coal"],meat=t["meat"],ticks=t["ticks"])
    print(t["name"],report[t["name"]])
(root/"route_stats.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
page=(root/"routes_template.html").read_text().replace("/*TRACKS*/",json.dumps(tracks,separators=(",",":")))
(root/"ROUTES.html").write_text(page)
