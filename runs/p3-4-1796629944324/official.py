"""Instrument the official restricted interface on a separate non-formal seed."""
import argparse
from collections import Counter,deque
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from mc_rl.agents import HIGH_LEVEL,TRAIN_REPEAT,MacroAgent,PolicyAgent
from mc_rl.features import EpisodeMemory,pov_array,snapshot
from mc_rl.macros import expand
from mc_rl.models import load_checkpoint
from mc_rl.render import render_replay,save_replay
from mc_rl.tasks import TaskTracker,classify_death,get_task
from survive_day.constants import DAY_COMPLETION_STEPS,EVAL_SEEDS
from survive_day.eval import AgentEnvView,agent_pov_size
from survive_day.survive_specs import make_env

R=Path(__file__).resolve().parent
INDEPENDENT=(2141,2142,2143)
MACRO_FIELDS=("life","food","saturation","air","yaw","pitch","x","y","z","log","planks","stick",
              "crafting_table","wooden_pickaxe","wooden_sword","meat","dirt","cobblestone","sealed","sky","ticks","hand")

def to_plain(obj):
    return json.loads(json.dumps(obj,default=lambda v:v.item()))


def dump(p,obj):
    p.write_text(json.dumps(to_plain(obj),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

def has_value(value):
    return value is not None and value not in ("none", 0, False)

def standard(s):
    return {k:s.get(k) for k in MACRO_FIELDS}

def action_view(action):
    return {"camera":[float(v) for v in action["camera"]],**{
        k:action[k] for k in ("forward","back","left","right","jump","sprint","sneak","attack","use",*HIGH_LEVEL)
        if k in action and has_value(action[k])}}

def directed_check():
    from mc_rl.mock_env import MockSurviveEnv
    test=MockSurviveEnv(seed=2042,action_repeat=1)
    obs=test.reset()
    memory=MacroAgent().mem
    memory.observe(snapshot(obs))
    s=snapshot(obs,memory)
    s.update(pitch=0,dirt=4,cobblestone=0)
    view=AgentEnvView(test)
    assert view.action_repeat==1 and not hasattr(view,"step") and not hasattr(view,"env")
    engine=MacroAgent()
    result={}
    for move in ("turn_right_big","chop","craft_planks","equip_sword","seal_above"):
        beats=expand(move,s,TRAIN_REPEAT)
        out=engine._emit(beats,1)
        assert len(out)==TRAIN_REPEAT*len(beats)
        expected=[(i,tuple(k for k in HIGH_LEVEL if k in beat)) for i,beat in enumerate(beats)]
        actual=[(i//TRAIN_REPEAT,tuple(k for k in HIGH_LEVEL if k in one)) for i,one in enumerate(out) if i%TRAIN_REPEAT==0]
        assert expected==actual
        assert all(k not in one for i,one in enumerate(out) if i%TRAIN_REPEAT for k in HIGH_LEVEL)
        turn=sum(float(x.get("camera",(0,0))[1]) for x in out)
        result[move]=dict(beats=len(beats),emitted=len(out),yaw_total=round(turn,3),
                          high_level_pulses={k:sum(k in y for y in out) for k in HIGH_LEVEL if any(k in y for y in out)})
    assert result["turn_right_big"]["yaw_total"]==60
    assert result["craft_planks"]["high_level_pulses"]=={"craft":1}
    assert result["equip_sword"]["high_level_pulses"]=={"equip":1}
    assert result["seal_above"]["high_level_pulses"]=={"place":1}
    dump(R/"protocol-directed.json",result)
    print("PROTOCOL",json.dumps(result),flush=True)

def live(seconds,seed):
    started=monotonic()
    choice=json.loads((R/"selection.json").read_text())
    weight=choice["selected_checkpoint"]
    model,_=load_checkpoint(weight,"cpu")
    assert model.zero_level_mask and seed in INDEPENDENT and seed not in EVAL_SEEDS
    agent=PolicyAgent(model,deterministic=True,pov_size=model.pov_size)
    out=R/f"independent-{seed}"
    out.mkdir()
    env=make_env(seed,action_repeat=1,strip_reward=True,resolution=agent_pov_size(agent))
    view=AgentEnvView(env)
    assert view.action_repeat==1 and not hasattr(view,"step")
    records=[]
    frames=[]
    history=deque(maxlen=8)
    activity=Counter()
    inv_max=Counter()
    illegal=bad_camera=repeat_errors=teacher_used=0
    info=dict(survival_steps=0,life=None,food=None,alive=True,survived_day=False)
    done=False
    slot=0
    beats=[]
    last_tick=0
    prev_name="noop"
    try:
        x=env.reset()
        tracking_memory=EpisodeMemory()
        s=snapshot(x,tracking_memory)
        tracker=TaskTracker(get_task("survive_day"))
        tracker.start(s,tracking_memory)
        frames.append(pov_array(x,64).copy())
        records.append(dict(macro="reset",**standard(s)))
        with (out/"low-level.jsonl").open("x",buffering=32*1024) as log:
            while not done and monotonic()-started<seconds-10:
                last=len(agent.macros)
                action=agent(x,view)
                if len(agent.macros)!=last:
                    s=agent.prev_state
                    if beats:
                        repeat_errors+=slot!=TRAIN_REPEAT*len(beats)
                        tracking_memory.ticks=int(info["survival_steps"])
                        tracking_memory.sealed=int(s["sealed"])
                        newly=tracker.update(s,prev_name,tracking_memory.ticks-last_tick,None)[1]
                        records[-1]["newly"]=newly
                    slot=0
                    last_tick=int(info["survival_steps"])
                    prev_name=agent.macros[-1]
                    assert not(s["pitch"]==0 and prev_name=="look_level")
                    beats=expand(prev_name,s,TRAIN_REPEAT)
                    frames.append(pov_array(x,64).copy())
                    records.append(dict(macro=prev_name,**standard(s)))
                expected=beats[slot//TRAIN_REPEAT]
                bad_camera+=not np.allclose(action["camera"],expected.get("camera",(0,0)),atol=1e-6)
                repeat_errors+=any(action.get(k,"none")!=
                                   (expected.get(k,"none") if slot%TRAIN_REPEAT==0 else "none") for k in HIGH_LEVEL)
                illegal+=not view.action_space.contains(action)
                used=action_view(action)
                activity.update(k for k in used if k!="camera")
                x,reward,done,info=env.step(action)
                assert reward==0
                slot+=1
                last_state=snapshot(x,agent.mem)
                last_state["ticks"]=int(info["survival_steps"])
                history.append(last_state)
                for k in ("log","planks","stick","crafting_table","wooden_pickaxe","wooden_sword","meat","sealed"):
                    inv_max[k]=max(inv_max[k],last_state[k])
                log.write(json.dumps(dict(tick=info["survival_steps"],macro=prev_name,slot=slot,emitted=used,
                                          actual=standard(last_state)),default=lambda x:x.item())+"\n")
        if beats:
            tracking_memory.ticks=int(info["survival_steps"])
            tracking_memory.sealed=int(last_state["sealed"])
            records[-1]["newly"]=tracker.update(last_state,prev_name,tracking_memory.ticks-last_tick,None,final=done)[1]
            frames.append(pov_array(x,64).copy())
            records.append(dict(macro="end",**standard(last_state)))
    finally:
        env.close()
    s=dict(seed=seed,role=choice["selected"],checkpoint=weight,env_view="AgentEnvView",repeat=1,
           decisions=len(agent.macros),survival_steps=int(info["survival_steps"]),env_end=done,
           alive=bool(info["alive"]),completed_day=bool(info["alive"] and info["survival_steps"]>=DAY_COMPLETION_STEPS),
           life=info["life"],food=info["food"],death_cause=classify_death(list(history)) if not info["alive"] else None,
           raw_rewards_zero=True,illegal_actions=illegal,camera_errors=bad_camera,repeat_errors=repeat_errors,
           teacher_steps=teacher_used,official_seeds_used=False,macro_hist=Counter(agent.macros),emitted_keys=activity,
           max_inventory=inv_max,milestones=tracker.summary()["milestones"],
           events=tracker.summary()["events"],achievements=tracker.summary()["achievements"],wall_s=round(monotonic()-started,2))
    dump(out/"result.json",s)
    replay_episode={**s,"task":"survive_day","died":not s["alive"],"success":s["completed_day"],
                    "score":tracker.summary()["score"]}
    replay_path=save_replay(out,"official-interface",dict(frames=np.stack(frames),trace=to_plain(records),
                                              episode=to_plain(replay_episode),seed=seed))
    render_replay(replay_path,max_frames=len(frames))
    print("OFFICIAL",json.dumps(to_plain(s)),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--directed",action="store_true")
    p.add_argument("--seconds",type=int,default=900)
    p.add_argument("--seed",type=int)
    args=p.parse_args()
    directed_check() if args.directed else live(args.seconds,args.seed)
