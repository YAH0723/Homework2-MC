from pathlib import Path
import json

root=Path(__file__).resolve().parent
path=root/"official.py"
src=path.read_text(encoding="utf-8")
backup=root/"official-before-replay-fix.py"
if not backup.exists():
    backup.write_text(src,encoding="utf-8")
def replace(before,after):
    global src
    if src.count(before)!=1:
        raise RuntimeError(before)
    src=src.replace(before,after,1)
replace("from mc_rl.features import pov_array,snapshot","from mc_rl.features import EpisodeMemory,pov_array,snapshot")
replace("def dump(p,obj):\n    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item())+\"\\n\",encoding=\"utf-8\")",'''def to_plain(obj):
    return json.loads(json.dumps(obj,default=lambda v:v.item()))


def dump(p,obj):
    p.write_text(json.dumps(to_plain(obj),indent=2,ensure_ascii=False)+"\\n",encoding="utf-8")''')
replace('        s=snapshot(x,agent.mem)\n        tracker=TaskTracker(get_task("survive_day"))\n        tracker.start(s,agent.mem)', '''        tracking_memory=EpisodeMemory()
        s=snapshot(x,tracking_memory)
        tracker=TaskTracker(get_task("survive_day"))
        tracker.start(s,tracking_memory)''')
replace('                        newly=tracker.update(s,prev_name,int(info["survival_steps"])-last_tick,None)[1]', '''                        tracking_memory.ticks=int(info["survival_steps"])
                        newly=tracker.update(s,prev_name,tracking_memory.ticks-last_tick,None)[1]''')
replace('        if beats:\n            records[-1]["newly"]=tracker.update(last_state,prev_name,int(info["survival_steps"])-last_tick,None,final=done)[1]', '''        if beats:
            tracking_memory.ticks=int(info["survival_steps"])
            records[-1]["newly"]=tracker.update(last_state,prev_name,tracking_memory.ticks-last_tick,None,final=done)[1]''')
replace('    save_replay(out,"official-interface",dict(frames=np.stack(frames),trace=records,episode=s,seed=SEED))\n    print("OFFICIAL",json.dumps(s),flush=True)', '''    replay_episode={**s,"task":"survive_day","died":not s["alive"],"success":s["completed_day"],
                    "score":tracker.summary()["score"]}
    save_replay(out,"official-interface",dict(frames=np.stack(frames),trace=to_plain(records),
                                              episode=to_plain(replay_episode),seed=SEED))
    print("OFFICIAL",json.dumps(to_plain(s)),flush=True)''')
path.write_text(src,encoding="utf-8")

result=json.loads((root/"official-interface/result.json").read_text(encoding="utf-8"))
expected_log=root/"official-retry.log"
assert "TypeError: Object of type ndarray is not JSON serializable" in expected_log.read_text(encoding="utf-8")
assert result["role"]=="dagger" and result["repeat"]==1 and result["survival_steps"]>18000
telemetry=root/"official-interface/low-level.jsonl"
decisions=0
markers={}
last=0
with telemetry.open(encoding="utf-8") as handle:
    for line in handle:
        x=json.loads(line)
        tick=x["tick"]
        assert tick==last+1
        decisions+=x["slot"]==1
        last=tick
        if tick in (6000,12000,18000,23800):
            markers[str(tick)]={"life":x["actual"]["life"],"food":x["actual"]["food"]}
assert last==result["survival_steps"] and decisions==result["decisions"]
out=dict(final_tick=last,decisions=decisions,survival_markers=markers,raw_trace_complete_through_cutoff=True,
         rendering_error="NumPy array in replay JSON metadata",
         pov_replay_recovered=False,cutoff="per_attempt_wall_time",original_command_exit=1)
(root/"official-interface/telemetry-audit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out))

