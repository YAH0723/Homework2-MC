"""Compare two non-independent dev runs of the full-day teacher. No gameplay."""
from collections import Counter
from pathlib import Path
from itertools import groupby
import hashlib
import json
import math
from mc_rl.features import HORIZONTAL_MOVES
from survive_day.constants import DAY_COMPLETION_STEPS

root = Path(__file__).resolve().parent

def distance(r):
    return math.hypot(*(r['after'][k]-r['before'][k] for k in 'xz'))

def time(r):
    return int(r["after"]["ticks"]-r["before"]["ticks"])

def longest(rows, flag):
    groups = (list(g) for ok,g in groupby(rows,flag) if ok)
    run = max(groups,key=len,default=[])
    return dict(n=len(run),rows=[run[0]['row'],run[-1]['row']] if run else [],
                ticks=sum(map(time,run)))

def trapped(rows):
    # Longest contiguous interval inside a 0.6 x 0.6 box with at least four
    # movement attempts. Stop on a resource gain, an attack, or planned rest.
    best = dict(n=0,steps=0,ticks=0,rows=[])
    for i, r in enumerate(rows):
        if r["executed"] not in HORIZONTAL_MOVES:
            continue
        x0=x1=r["before"]["x"]
        z0=z1=r["before"]["z"]
        attempts=0
        for j in range(i,len(rows)):
            q = rows[j]
            a,b=q["before"], q["after"]
            if q['executed'] in ('sneak','eat','attack','dig_down','place_table') or any(
                    b[k]>a[k] for k in ('log','meat','coal','planks','torch','cobblestone','dirt')):
                break
            x0,x1=min(x0,b['x']),max(x1,b['x'])
            z0,z1=min(z0,b['z']),max(z1,b['z'])
            if x1-x0>.6 or z1-z0>.6:
                break
            attempts += q["executed"] in HORIZONTAL_MOVES
            if attempts>=4 and j-i+1>best['n']:
                best=dict(n=j-i+1,steps=attempts,ticks=int(b['ticks']-r['before']['ticks']),rows=[i,j])
    return best

def cycling(day):
    """Lower bound on exact movement loops, regardless of per-action displacement."""
    def signature(r):
        b = r["before"]
        return (r["executed"], round(b["x"],1), round(b["z"],1), round(b["y"],1),
                round(b["yaw"] % 360), round(b["pitch"]), b["meat"], b["log"], b["coal"])
    seq = list(map(signature,day))
    best = dict(n=0,ticks=0,period=0,rows=[])
    for p in range(2,17):
        hits=0
        for i in range(p,len(day)):
            hits = hits+1 if seq[i] == seq[i-p] else 0
            if hits < 2*p or hits+p <= best["n"]:
                continue
            start = i-hits-p+1
            if not any(k[0] in HORIZONTAL_MOVES for k in seq[start:start+p]):
                continue
            best = dict(n=hits+p, period=p, rows=[start,i],
                        ticks=int(day[i]["after"]["ticks"]-day[start]["before"]["ticks"]))
    return best


def recovery(day):
    # Movement resumed does not prove that the original goal was reached.
    out = []
    for i,r in enumerate(day):
        nav = r['audit'].get('navigation',{})
        tag=nav.get('replan')
        if not i or tag not in ('route_cycle','blocked_edge','no_progress','no_walkable_exit'):
            continue
        b=r['before']
        span=day[i:i+8]
        d=max(math.hypot(q['after']['x']-b['x'],q['after']['z']-b['z']) for q in span)
        out.append(dict(row=i,reason=tag,prior=round(distance(day[i-1]),3),window=len(span),
                        resumed=d>=1.,max_dist=round(d,3)))
    return out


def stats(name, live=False):
    folder, = (root.parent/name/'run').glob('0*-survive_day-*')
    trace=folder/'trace.jsonl'
    rows=[json.loads(x) for x in trace.open() if x.endswith('\n')]
    if not rows:
        return {}
    start = rows[0]['before']
    end = rows[-1]['after']
    day = [r for r in rows if r['before']['ticks'] < 10500]
    wood = [r for r in day if r['audit']['day_reason']=='tool_materials']
    opening = rows[:next((r['row'] for r in rows if r['executed']=='craft_planks'), len(day))]
    moves = [r for r in day if r['executed'] in HORIZONTAL_MOVES]
    tr = lambda r:r['executed'].startswith("turn_")
    report = dict(seed=json.load((folder/'job.json').open())['seed'],
        spawn=[start[k] for k in 'xyz'], steps=len(rows),ticks=int(end['ticks']),
        health=end['life'],food=end['food'],alive=bool(end['alive']),
        completed=bool(end['alive'] and end['ticks']>=DAY_COMPLETION_STEPS),
        opening_steps=len(opening),opening_turns=sum(tr(r) for r in opening),
        opening_yaw=sum(abs((r['after']['yaw']-r['before']['yaw']+180)%360-180) for r in opening if tr(r)),
        opening_streak=longest(opening,tr), day_streak=longest(day,tr),
        moves=len(moves),blocked=sum(distance(r)<.15 for r in moves),
        cycle=cycling(day),obstacle_window=trapped(day),day_wait=longest(day,lambda r:r['executed']=='sneak'),
        day_sneak=sum(r['executed']=='sneak' for r in day),
        day_wait_open=longest(day,lambda r:r["executed"]=="sneak" and not r["before"]["sealed"]),
        supply_wait=sum(r["executed"]=="sneak" and r["audit"]["day_reason"] in (
                    "supplies_ready", "coal_search_exhausted", "coal_water_limit") for r in day),
        seal_moves=[r["row"] for r in rows if r["after"]["sealed"]>r["before"]["sealed"]],
        corners=sum(bool(r["audit"].get("navigation",{}).get("corner")) for r in day),
        first_dig=next((r["before"]["ticks"] for r in rows if r["executed"]=="dig_down"),None),
        min_life=min(r["after"]["life"] for r in rows),
        min_food=min(r["after"]["food"] for r in rows),
        failed_log_jump=sum((r['audit']['ray'] or {}).get('type')=='log'
                  and r['executed'] in ('forward_jump','sprint_jump') and distance(r)<.15 for r in moves),
        turnbacks=sum(r['executed']=='turn_right_big' and nxt['executed']=='turn_left_big'
                      for r,nxt in zip(day,day[1:])),
        events={event:[r['row'],int(r['after']['ticks'])] for r in rows for event in r['milestones']},
        eating=[r['row'] for r in rows if r['executed']=='eat' and r['after']['meat']<r['before']['meat']
                and r['after']['food']>r['before']['food']],
        actions=Counter(r['executed'] for r in rows),
        invalid=sum(not r['legal'] for r in rows),
        recovery=recovery(day),
        day_cells=len({(math.floor(r["before"]["x"]),math.floor(r["before"]["z"])) for r in day}),
        day_distance=round(sum(distance(r) for r in day), 1),
        placed_table=[r["row"] for r in rows if r["executed"]=="place_table" and r["before"]["crafting_table"]>r["after"]["crafting_table"]],
        first_planks=next((int(r['after']['ticks']) for r in day if r['after']['planks']>0),None),
        light=[(r["row"],r["before"]["light"],r["after"]["light"],r["after"]["torch"])
                for r in rows if r["executed"]=="place_torch"],
        final_light=end["light"],
        final_sealed=end["sealed"],
        meat_gain=sum(max(0, r["after"]["meat"]-r["before"]["meat"]) for r in rows),
        stages=Counter(r['audit']['day_reason'] for r in rows),
        plans=Counter(r['audit']['navigation'].get("kind") for r in rows
                   if r['audit'].get("navigation",{}).get("length",0)>0),
        replans=Counter(r['audit']['navigation']['replan'] for r in rows
                     if r['audit'].get("navigation",{}).get("replan")))
    result = folder/'result.json'
    if result.exists():
        meta=json.loads(result.read_text())
        assert hashlib.sha256(trace.read_bytes()).hexdigest() == meta['trace_sha']
        assert len(rows)==meta['rows'] and meta['episode']['survival_steps']==end['ticks']
        report.update(collected=meta['episode']['collected'],elapsed_s=meta['elapsed_s'],
                      reset_s=meta['reset_s'],stop=meta['stop'],death=meta['episode']['death_cause'])
    elif not live:
        raise ValueError("No final result")
    return report

if __name__=='__main__':
    names = ["day-refine-01", "day-nav-01"]
    if root.name in ("day-nav-02","day-nav-03"):
        names.append("day-nav-02")
    if root.name == "day-nav-03":
        names.append(root.name)
    reports = [stats(n) for n in names]
    (root/"comparison.json").write_text(json.dumps(reports, ensure_ascii=False,indent=2))
    for v in reports:
        print({k:t for k,t in v.items() if k not in ('stages','actions')})
