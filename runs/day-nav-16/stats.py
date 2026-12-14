from pathlib import Path
import itertools,json,math,collections
d=Path(__file__).resolve().parent
p=d/'run/000-survive_day-86243'
R=[json.loads(line) for line in (p/'trace.jsonl').open() if line.endswith('\n')]
b,a=R[0]['before'],R[-1]['after']
def nav(r):return r['audit']['navigation']
def tick(r):return int(r['before']['ticks'])
def groups(key):
    for ok,grp in itertools.groupby(R,key):
        if ok:yield list(grp)
def span(g):
    b,a=g[0]['before'],g[-1]['after']
    return dict(begin=tick(g[0]),end=int(a['ticks']),decisions=len(g),x0=round(b['x'],2),y0=round(b['y'],2),z0=round(b['z'],2),x1=round(a['x'],2),y1=round(a['y'],2),z1=round(a['z'],2),
                horizontal=round(math.hypot(a["x"]-b["x"],a["z"]-b["z"]),2))
def wet(g):
    return dict(**span(g),actions=collections.Counter(r["executed"] for r in g),
       events=collections.Counter(nav(r).get('replan') or 'other' for r in g),
       min_air=min(r["after"]["air"] for r in g), confirmed=g[-1]['row']+1<len(R) and g[-1]["audit"]["dry_steps"]==1 and not R[g[-1]["row"]+1]["audit"]["water_escape"])
def food(g):
    return dict(**span(g), targets=collections.Counter(nav(r).get("entity") or "unknown" for r in g),
        meat_before=g[0]['before']['meat'],meat_after=g[-1]['after']['meat'],
        following=R[g[-1]['row']+1]['audit']['day_reason'] if g[-1]['row']+1<len(R) else None)
stats=dict(seed=86243,spawn=[b[k] for k in "xyz"],ticks=a["ticks"],decisions=len(R),end={k:a[k] for k in "food life meat log planks crafting_table torch coal sealed alive".split()},
   illegal=sum(not r["legal"] for r in R),actions=collections.Counter(r["executed"] for r in R),
   reasons=collections.Counter(r["audit"]["day_reason"] for r in R),
   turns=sorted((span(g) for g in groups(lambda r:r["executed"].startswith('turn_'))),key=lambda s:-s["decisions"])[:5],
   hunt=[food(g) for g in groups(lambda r:r['audit']['day_stage']=='food')],
   water=[wet(g) for g in groups(lambda r:r['audit']['water_escape'])],
   shore=[(tick(r),r["executed"],nav(r).get("replan"),nav(r).get("bank_block"),r["audit"]["bank"]) for r in R if nav(r).get('replan') in ('cross_water','cut_bank','climb_step','inspect_bank','inspect_support','aim_bank')],
   events=[(tick(r),int(r["after"]["ticks"]),r["executed"],{k:[r["before"][k],r["after"][k]] for k in "mutton beef rabbit chicken porkchop crafting_table coal torch wooden_sword wooden_pickaxe sealed food".split() if r["before"][k]!=r["after"][k]}) for r in R if any(r["before"][k]!=r["after"][k] for k in "meat crafting_table coal torch wooden_sword wooden_pickaxe sealed food".split())])
def sample_times(rows):
    return dict(rows=len(rows),turns=sum(r["executed"].startswith("turn_") for r in rows),
                hunt=sum(r['audit']['day_stage']=='food' for r in rows))
stats['interval_5000_7000']=sample_times([r for r in R if 5000<=tick(r)<7000])
stats['hunt_log']=[dict(tick=tick(r),reason=r["audit"]["day_reason"],lost=nav(r).get("hunt_lost"),meat=nav(r).get("hunt_collected")) for r in R if nav(r).get("hunt_lost") or nav(r).get("hunt_collected")]
stats['shelter_checks']=[dict(tick=tick(r),action=r["executed"],why=r["audit"]["day_reason"],depth=nav(r).get("shaft_depth"),walls=len(nav(r)['shaft_walls']) if 'shaft_walls' in nav(r) else None,unsafe=nav(r).get("unsafe_shaft"),roof=nav(r).get("roof_checked"),height=[r["before"]["y"],r["after"]["y"]]) for r in R if nav(r).get("unsafe_shaft") or nav(r).get("roof_checked") or (r['audit']['day_stage']=='shelter' and 'shaft_depth' in nav(r)) or r["executed"] in ("dig_down","seal_above")]
stats['damage']=[(tick(r),r["before"]["life"],r["after"]["life"]) for r in R if r["before"]["life"]>r["after"]["life"]]
if R[-1]["done"]:
    (d/'observed.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
print(a["ticks"],len(R),stats['end'],stats["illegal"])
print('longest',stats["turns"][0])
print(stats['reasons'])
print('water',len(stats['water']),stats['water'][:4])
print('bank',len(stats['shore']),stats['shore'][:4])
print('hunts',len(stats['hunt']))
print('events',stats['events'][-5:])
