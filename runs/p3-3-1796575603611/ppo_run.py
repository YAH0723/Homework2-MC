"""Single-worker survive_day PPO with a historical replay anchor."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import psutil
import torch

import mc_rl.ppo as ppo
from mc_rl.features import task_of_vectors
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.tasks import TASK_INDEX
from mc_rl.vec_env import SubprocVecEnv
from survive_day.constants import DAY_COMPLETION_STEPS,EVAL_SEEDS

R=Path(__file__).resolve().parent
P32=R.parent/"p3-2-1796567629077"
SEEDS=(2011,2012,2013,2014,2015,2016,2017,2018)
OBS=("vec","pov","mask")
HISTORY=P32/"dagger/aggregated.npz"
ANCHORS=(1823,1905,1902,1904)

def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item())+"\n",encoding="utf-8")
def load_rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

class RecordingDayVec:
    num_envs=1

    def __init__(self,inner,model,out):
        self.inner=inner
        self.model=model
        self.out=out
        self.current=0
        self.count=0
        self.ticks=0
        self.prev_tick=0
        self.episodes=0
        self.real_done=0
        self.crashes=0
        self.sealed=0
        self.max_observed_tick=0
        self.peak=0
        self.rows=defaultdict(list)
        self.started=monotonic()
        self.parent=psutil.Process()
        self.record=(out/"real_labels.jsonl").open("x",buffering=1)

    def reset(self,tasks,seeds,records=None):
        x,y=self.inner.reset(["survive_day"],[SEEDS[self.current]],records)
        self.x,self.y=x[0],int(y[0])
        return x,y

    def step_one(self,index,action,next_task,next_seed,next_record=False):
        self.action=int(action)
        self.inner.step_one(index,action,"survive_day",SEEDS[(self.current+1)%len(SEEDS)],next_record)

    def poll(self,waiting,timeout=None):
        res=self.inner.poll(waiting,timeout)
        for _,(x,reward,done,info,label) in res:
            self.count+=1
            crash=bool(info.get("crash"))
            if not crash:
                assert info["task"]=="survive_day"
            mask=self.model.policy_mask(dict(vec=torch.from_numpy(self.x["vec"][None]),
                                             mask=torch.from_numpy(self.x["mask"][None])))[0]
            valid=0<=self.y<len(mask) and bool(mask[self.y])
            assert bool(mask[self.action])
            ticks=int(info.get("ticks",self.prev_tick))
            self.ticks+=max(0,ticks-self.prev_tick)
            self.prev_tick=ticks
            self.max_observed_tick=max(self.max_observed_tick,ticks)
            milestones=info.get("newly",[])
            self.sealed+=int("shelter" in milestones)
            episode=info.get("episode")
            self.episodes+=episode is not None and not crash
            self.crashes+=crash
            self.real_done+=bool(episode and not episode["died"] and episode["survival_steps"]>=DAY_COMPLETION_STEPS)
            self.record.write(json.dumps(dict(i=self.count,seed=SEEDS[self.current],task="survive_day",
                         action=MACROS[self.action],label=MACROS[self.y] if self.y>=0 else None,valid=valid,
                         ticks=ticks,cumulative_ticks=self.ticks,reward=reward,end=bool(episode),crash=crash,
                         milestones=milestones,wall=round(monotonic()-self.started,2)),
                         default=lambda x:x.item(),ensure_ascii=False)+"\n")
            if self.count%8==1 and not crash:
                for k in OBS:
                    self.rows[k].append(self.x[k].copy())
                self.rows["labels"].append(self.y if valid else -1)
                self.rows["groups"].append(SEEDS[self.current])
            if self.count%24==1:
                rss=0
                for proc in [self.parent,*self.parent.children(recursive=True)]:
                    try:
                        rss+=proc.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                self.peak=max(self.peak,rss/2**20)
            if done:
                self.current=(self.current+1)%len(SEEDS)
                self.prev_tick=0
            self.x,self.y=x,int(label)
        return res

    def close(self):
        try:
            self.inner.close()
        finally:
            self.record.close()
            if self.rows:
                np.savez_compressed(self.out/"sampled-states.npz",**{k:np.stack(v) for k,v in self.rows.items()})

def probes(historical,day):
    task=task_of_vectors(historical["vec"])
    selected={}
    for seed,skill in zip(ANCHORS,("shelter","shelter","wood","craft")):
        ids=np.flatnonzero((historical["groups"]==seed)&(task==TASK_INDEX[skill]))
        selected[f"{skill}-{seed}"]=(historical,ids)
    for seed in np.unique(day["groups"]):
        ids=np.flatnonzero(day["groups"]==seed)[:160]
        selected[f"survive_day-{seed}"]=(day,ids)
    return selected

def probe_model(net,tests):
    outcome={}
    for name,(d,ids) in tests.items():
        if not len(ids):
            continue
        ys=d["labels"][ids]
        with torch.no_grad():
            p=net(to_tensors({k:d[k][ids] for k in OBS},"cpu"))[0].softmax(-1).numpy()
        outcome[name]=dict(n=len(ys),p=float(p[np.arange(len(ys)),ys].mean()),agreement=int((p.argmax(1)==ys).sum()))
    hist=[v["p"] for k,v in outcome.items() if not k.startswith("survive_day-")]
    surv=[v["p"] for k,v in outcome.items() if k.startswith("survive_day-")]
    return dict(history=float(np.mean(hist)),survive_day=float(np.mean(surv)),cases=outcome)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,required=True)
    p.add_argument("--seconds",type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    assert not set(SEEDS)&set(EVAL_SEEDS)
    started=monotonic()
    out=R/"ppo"
    out.mkdir()
    snaps=out/"checkpoints"
    snaps.mkdir()
    init=R/"dagger/bc.pt"
    model,_=load_checkpoint(init,"cpu")
    assert model.zero_level_mask
    offline=json.loads((R/"offline.json").read_text())
    history=load_demos([HISTORY])
    stage=load_demos([R/"dagger/selected-new.npz"])
    tests=probes(history,stage)
    pre=probe_model(model,tests)
    anchors={"dagger":pre}
    weights={k:v.detach().clone() for k,v in model.pi.state_dict().items()}
    coef=offline["real_replay_coef"]
    cfg=dict(num_envs=1,pov_size=64,tasks="survive_day",train_seeds=",".join(map(str,SEEDS)),
             seed=27,staged=False,rollout_steps=64,epochs=2,minibatch=32,total_steps=args.steps,
             max_episodes=60,total_ticks=400000,save_every=8,replay_every=1,
             critic_warmup=1,lr=3e-5,bc_coef=.55,bc_decay=.98,bc_min=.40,
             replay_bc_coef=coef,replay_batch=16)
    manifest=dict(init=str(init),replay_data=str(HISTORY),seeds=SEEDS,config=cfg,clock_seconds=args.seconds,initial_probe=pre,
                  stop_rule="Two checkpoint probes lose at least 0.10 history probability and no shelter or completed day.")
    dump(out/"plan.json",manifest)
    save=ppo.save_checkpoint
    def keep_checkpoint(path,model,extra=None,state_dict=None):
        save(path,model,extra,state_dict)
        if Path(path).name=="last.pt":
            dest=snaps/f"step-{extra['decision_steps']:04}.pt"
            if not dest.exists():
                shutil.copyfile(path,dest)
    ppo.save_checkpoint=keep_checkpoint
    inner=SubprocVecEnv(1,dict(kind="minerl",privileged=True,pov_size=64,action_repeat=8))
    vec=RecordingDayVec(inner,model,out)
    stop_reason="decision_or_episode_ceiling"
    bad_runs=0
    def should_stop(row,net):
        nonlocal stop_reason,bad_runs
        decision=row["decision_steps"]
        if row["update"]%cfg["save_every"]==0 or decision==args.steps:
            key=f"step-{decision:04}"
            result=probe_model(net,tests)
            anchors[key]=result
            dump(out/"retention.json",anchors)
            bad_runs=bad_runs+1 if result["history"]<pre["history"]-.10 else 0
            print("ANCHORS",key,result["history"],result["survive_day"],"ticks",vec.max_observed_tick,flush=True)
            if bad_runs>=2 and not vec.sealed and not vec.real_done:
                stop_reason="repeated_large_anchor_drop_without_shelter_or_day"
                return True
        if monotonic()-started>=args.seconds-28:
            stop_reason="wall_reserve"
            return True
        return False
    error=None
    try:
        ppo.train_ppo(vec,cfg,str(out),init=model,device="cpu",replay_data=history if coef else None,should_stop=should_stop)
    except BaseException as exc:
        error=str(type(exc).__name__)+": "+str(exc)
        raise
    finally:
        vec.close()
        rows=load_rows(out/"real_labels.jsonl")
        metrics=load_rows(out/"metrics.jsonl") if (out/"metrics.jsonl").exists() else []
        if metrics and (out/"last.pt").exists():
            final_key=f"step-{metrics[-1]['decision_steps']:04}"
            if final_key not in anchors:
                anchors[final_key]=probe_model(model,tests)
        dump(out/"retention.json",anchors)
        result=dict(decisions=len(rows),ticks=vec.ticks,episodes=vec.episodes,complete_days=vec.real_done,
                    longest_episode_observed=vec.max_observed_tick,objective_updates=sum(not r["value_only"] for r in metrics),
                    surviving_checkpoints=sorted(k.name for k in snaps.iterdir()),stop_reason=stop_reason,error=error,
                    seconds=round(monotonic()-started,2),crashes=vec.crashes,peak_tree_rss_mib=round(vec.peak,2),
                    seeds=Counter(r["seed"] for r in rows),teacher=Counter(r["label"] for r in rows if r["valid"]),
                    valid=sum(r["valid"] for r in rows),milestones=Counter(k for r in rows for k in r["milestones"]),
                    actor_l2=sum((v-weights[k]).square().sum().item() for k,v in model.pi.state_dict().items())**.5,
                    replay_coef=coef,stable_budget=args.steps,total_raw_reward=sum(r["reward"] for r in rows))
        dump(out/"result.json",result)
        print("PPO",json.dumps(result),flush=True)
if __name__=="__main__":
    main()

