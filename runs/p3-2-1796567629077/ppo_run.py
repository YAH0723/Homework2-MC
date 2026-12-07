"""Single real worker with a balanced, reproducible block curriculum."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import psutil
import torch

import mc_rl.ppo as ppo
from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint
from mc_rl.vec_env import SubprocVecEnv
from survive_day.constants import EVAL_SEEDS

ROOT=Path(__file__).resolve().parent

class BalancedVec:
    num_envs=1

    def __init__(self, inner, model, plan, block_size, out):
        self.inner=inner
        self.model=model
        self.plan=plan
        self.block_size=block_size
        self.out=out
        self.count=0
        self.total_ticks=0
        self.episode_ticks=0
        self.obs=None
        self.label=-1
        self.records=defaultdict(list)
        self.peaks=[]
        self.host=psutil.Process()
        self.log=(out/"real_labels.jsonl").open("x",buffering=1)
        self.started=monotonic()

    def slot(self, decision):
        return self.plan[min(decision//self.block_size,len(self.plan)-1)]

    def reset(self, tasks, seeds, records=None):
        task,seed=self.slot(0)
        obs,labels=self.inner.reset([task],[seed],records)
        self.obs,self.label=obs[0],int(labels[0])
        return obs,labels

    def step_one(self, index, action, next_task, next_seed, next_record=False):
        self.action=int(action)
        task,seed=self.slot(self.count+1)
        self.inner.step_one(index,action,task,seed,next_record)

    def poll(self, waiting, timeout=None):
        replies=[]
        for index,(obs,reward,done,info,label) in self.inner.poll(waiting,timeout):
            task,seed=self.slot(self.count)
            following=self.slot(self.count+1)
            actual_end=bool(done and not info.get("crash"))
            forced=(task,seed)!=following and not done
            sampled=not info.get("crash")
            assert not sampled or info["task"]==task
            effective=self.model.policy_mask({
                "vec":torch.from_numpy(self.obs["vec"][None]),
                "mask":torch.from_numpy(self.obs["mask"][None]),
            })[0]
            valid=0<=self.label<len(effective) and bool(effective[self.label])
            if not bool(effective[self.action]):
                raise RuntimeError("Sampled policy action was excluded by its own mask")
            if self.count%4==0 and sampled:
                for k in ("vec","pov","mask"):
                    self.records[k].append(self.obs[k].copy())
                self.records["labels"].append(self.label if valid else -1)
                self.records["groups"].append(seed)
            if "ticks" in info:
                self.total_ticks+=max(0,int(info["ticks"])-self.episode_ticks)
                self.episode_ticks=int(info["ticks"])
            self.log.write(json.dumps(dict(i=self.count+1,task=task,seed=seed,action=MACROS[self.action],
                label=MACROS[self.label] if self.label>=0 else None,valid=valid,reward=float(reward),
                ticks=int(info["ticks"]) if "ticks" in info else None,wall=round(monotonic()-self.started,2),
                cumulative_ticks=self.total_ticks,natural_end=actual_end,boundary_truncated=bool(forced),
                crash=not sampled,milestones=info.get("newly",[])),default=lambda x:x.item())+"\n")
            if forced:
                terminal_obs=obs
                new_obs,new_labels=self.inner.reset([following[0]],[following[1]],[True])
                obs,label=new_obs[0],int(new_labels[0])
                info.update(truncated=True,final_obs=terminal_obs)
                done=True
            if done:
                self.episode_ticks=0
            self.obs,self.label=obs,int(label)
            self.count+=1
            if self.count%16==0:
                rss=0
                for child in [self.host,*self.host.children(recursive=True)]:
                    try:
                        rss+=child.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                self.peaks.append(rss/2**20)
            if self.count%self.block_size==0:
                print("BLOCK",self.count,task,seed,"ticks",self.total_ticks,flush=True)
            replies.append((index,(obs,reward,done,info,label)))
        return replies

    def close(self):
        try:
            self.inner.close()
        finally:
            self.log.close()
            if self.records:
                np.savez_compressed(self.out/"probe-sampled.npz",**{k:np.stack(v) for k,v in self.records.items()})

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--steps",type=int,required=True)
    cli.add_argument("--max-episodes",type=int,default=92)
    args=cli.parse_args()
    if not 2048<=args.steps<=4096:
        raise ValueError("Require a budget between 2048 and 4096 decisions")
    out=ROOT/"ppo"
    out.mkdir()
    checkpoints=out/"checkpoints"
    checkpoints.mkdir()
    init=ROOT/"dagger"/"bc.pt"
    model,_=load_checkpoint(init,"cpu")
    tasks=("wood","craft","shelter")
    block=192
    plan=[(tasks[j%len(tasks)],1911+j) for j in range((args.steps+block-1)//block)]
    assert not set(seed for _,seed in plan)&set(EVAL_SEEDS)
    manifest=dict(steps=args.steps,max_episodes=args.max_episodes,block=block,plan=plan,clock=monotonic(),
                  init=str(init),zero_level_mask=model.zero_level_mask)
    (out/"plan.json").write_text(json.dumps(manifest,indent=2)+"\n")
    torch.set_num_threads(1)
    cfg=dict(num_envs=1,pov_size=64,tasks=",".join(tasks),train_seeds=",".join(str(s) for _,s in plan),
             seed=27,staged=False,rollout_steps=64,epochs=2,minibatch=32,total_steps=args.steps,
             max_episodes=args.max_episodes,total_ticks=100000,save_every=6,replay_every=1,
             critic_warmup=1,lr=3e-5,bc_coef=.55,bc_decay=.98,bc_min=.40)
    save=ppo.save_checkpoint
    def preserve(path, model, extra=None, state_dict=None):
        save(path,model,extra,state_dict)
        if Path(path).name=="last.pt":
            target=checkpoints/f"step-{extra['decision_steps']:04d}.pt"
            if not target.exists():
                shutil.copyfile(path,target)
    ppo.save_checkpoint=preserve
    started=monotonic()
    cpu_start=psutil.cpu_times()
    spec=dict(kind="minerl",privileged=True,pov_size=64,action_repeat=8)
    vec=BalancedVec(SubprocVecEnv(1,spec),model,plan,block,out)
    try:
        ppo.train_ppo(vec,cfg,str(out),init=model,device="cpu")
    finally:
        vec.close()
        cpu_end=psutil.cpu_times()
        rows=[json.loads(line) for line in (out/"real_labels.jsonl").read_text().splitlines()]
        results=dict(decisions=len(rows),ticks=vec.total_ticks,seconds=round(monotonic()-started,2),
             natural_episodes=sum(r["natural_end"] for r in rows),planned_truncations=sum(r["boundary_truncated"] for r in rows),
             crashes=sum(r["crash"] for r in rows),decision_tasks=Counter(r["task"] for r in rows),
             episodes_tasks=Counter(r["task"] for r in rows if r["natural_end"]),valid=sum(r["valid"] for r in rows),
             teacher_hist=Counter(r["label"] for r in rows if r["valid"]),
             reward_totals={t:sum(r["reward"] for r in rows if r["task"]==t) for t in tasks},
             peak_tree_rss_mib=round(max(vec.peaks,default=0),2),
             mean_host_cpu_pct=round(100*(1-(cpu_end.idle-cpu_start.idle)/(sum(cpu_end)-sum(cpu_start))),2))
        (out/"result.json").write_text(json.dumps(results,indent=2)+"\n")
        print("RESULT",json.dumps(results),flush=True)

if __name__=="__main__":
    main()

