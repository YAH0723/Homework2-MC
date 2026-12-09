from collections import Counter,defaultdict
import json
from pathlib import Path
import shutil
import sys
from time import monotonic
from math import hypot

import numpy as np
import psutil
import torch

from mc_rl.expert import Expert
from mc_rl.imitation import bc_step,load_demos
from mc_rl.macros import MACROS,MACRO_INDEX,NUM_MACROS
from mc_rl.models import load_checkpoint,save_checkpoint,to_tensors
from mc_rl.render import save_replay
from mc_rl.task_env import TaskEnv,make_base_factory
from survive_day.constants import EVAL_SEEDS

R=Path(__file__).resolve().parent
P33=R.parent/"p3-3-1796575603611"
sys.path.insert(0,str(R.parent/"p3-1-1796564562293"))
from dagger_real import snapshot,effect

BASE=P33/"dagger/bc.pt"
HISTORY=P33/"dagger/aggregated.npz"
PLAN=((2121,896),(2122,256),(2123,256))
OBS=("pov","vec","mask")
DATA=(*OBS,"labels","groups")
TURN={n for n in MACROS if n.startswith("turn_")}
K=("ticks","dirt","table_near","saturation","wooden_pickaxe","wooden_sword","dist","sky")
def dump(p,o):
    p.write_text(json.dumps(o,ensure_ascii=False,indent=2,default=lambda x:x.item())+"\n",encoding="utf-8")
def state(env):
    return {**snapshot(env.state),**{k:env.state[k] for k in K}}
def stratify(s,student,prev,last):
    if s["sealed"]>0 and s["sky"]<.5:
        return "sealed_wait"
    if s["food"]<18:
        return "hungry"
    if s["ticks"]>=8500 or s["life"]<=8:
        return "shelter_entry"
    if prev in ("chop","attack") and last and not last["inventory"]:
        return "attack_recovery"
    if student in TURN and prev in TURN:
        return "turn_recovery"
    if s["log"] or s["planks"] or s["crafting_table"]:
        return "wood_craft"
    return "explore"
def resource():
    p=psutil.Process()
    sizes=[]
    for t in [p,*p.children(recursive=True)]:
        try:
            sizes.append(t.memory_info().rss)
        except psutil.NoSuchProcess:
            pass
    return sum(sizes)/2**20

def main():
    torch.set_num_threads(1)
    torch.manual_seed(34)
    rng=np.random.default_rng(34)
    started=monotonic()
    out=R/"dagger"
    out.mkdir()
    model,_=load_checkpoint(BASE,"cpu")
    assert model.zero_level_mask
    model.eval()
    shutil.copyfile(HISTORY,out/"retained-history.npz")
    old=load_demos([out/"retained-history.npz"])
    env=TaskEnv(make_base_factory("minerl",privileged=True),pov_size=64,action_repeat=8,record=True,
                record_every=3,expert=Expert(seed=34))
    kept_chunks=[]
    selected=[]
    bucket=Counter()
    rotation_wait_limit=Counter()
    reports=[]
    peak=0
    total=0
    try:
        for seed,num in PLAN:
            if monotonic()-started>1255:
                break
            assert seed not in EVAL_SEEDS
            seg_begin=monotonic()
            x=env.reset("survive_day",seed)
            ep=0
            ep_i=0
            oldtick=0
            prev=last=None
            arrays={k:[] for k in (*DATA,"logits")}
            kept=[]
            stats=Counter()
            label_hist=Counter()
            tags=Counter()
            milestones=Counter()
            peak_tick=0
            with (out/f"survive_day-{seed}.jsonl").open("x",buffering=1) as f:
                for i in range(num):
                    if monotonic()-started>1335:
                        break
                    before=state(env)
                    z=to_tensors({k:x[k][None] for k in OBS},"cpu")
                    with torch.no_grad():
                        logits=model(z)[0][0].numpy()
                        mask=model.policy_mask(z)[0].numpy()
                    a=int(logits.argmax())
                    teacher=MACRO_INDEX[env.expert.act(env.state,env.priv,env.mem,env.tracker)]
                    legal=bool(mask[teacher])
                    teacher_name=MACROS[teacher]
                    tag=stratify(before,MACROS[a],prev,last)
                    ray=(env.priv or {}).get("ray") or {}
                    distance=(env.priv or {}).get("nearest_log")
                    progress_action=(teacher_name.startswith(("craft_","equip_")) or
                                     teacher_name in {"place_table","seal_above","dig_down","equip_meat","eat"})
                    aimed_chop=teacher_name=="chop" and ray.get("type") in {"log","log2"}
                    if progress_action or aimed_chop:
                        tag="teacher_skill_transition"
                    elif distance is not None and distance<=8 and tag in ("explore","turn_recovery","attack_recovery"):
                        tag="tree_approach"
                    probability=.80 if progress_action or aimed_chop else .45
                    use_teacher=ep_i>=24 and legal and rng.random()<probability
                    disagreement=legal and a!=teacher
                    if legal:
                        label_hist[MACROS[teacher]]+=1
                    key=(seed,tag,teacher,int(before["ticks"])//1000,round(before["x"]/2),round(before["z"]/2),
                         round(before["yaw"]/25),round(before["pitch"]/10),before["log"],before["planks"],
                         before["crafting_table"],before["sealed"],int(before["food"])//2,
                         tuple(np.round(x["pov"].reshape(4,16,4,16,3).mean((1,3))/53).astype(int).ravel()))
                    plain_repeat=(teacher_name in TURN or teacher_name in {"sneak","attack","chop","look_level"}) and not aimed_chop
                    quota=(seed,tag,teacher_name)
                    quota_ok=not plain_repeat or rotation_wait_limit[quota] < (10 if teacher_name=="sneak" else 16)
                    keep=legal and bucket[key]<2 and quota_ok
                    if keep and plain_repeat:
                        rotation_wait_limit[quota]+=1
                    if keep:
                        kept.append(i)
                        bucket[key]+=1
                        selected.append((seed,tag,bool(disagreement),MACROS[teacher]))
                        tags[tag]+=1
                    for k in OBS:
                        arrays[k].append(x[k].copy())
                    arrays["labels"].append(teacher if legal else -1)
                    arrays["groups"].append(seed)
                    arrays["logits"].append(logits.copy())
                    x,reward,done,info=env.step(teacher if use_teacher else a)
                    after=state(env)
                    last=effect(before,after)
                    prev=info["macro"]
                    ticks=int(info["ticks"])
                    stats["actual_ticks"]+=ticks-oldtick
                    oldtick=ticks
                    peak_tick=max(peak_tick,ticks)
                    stats["student_executed"]+=not use_teacher
                    stats["teacher_executed"]+=use_teacher
                    stats["student_disagreements"]+=not use_teacher and disagreement
                    stats["valid"]+=legal
                    stats["ended"]+=bool(done)
                    stats["decisions"]+=1
                    total+=1
                    if i%24==0:
                        peak=max(peak,resource())
                    milestones.update(info["newly"])
                    f.write(json.dumps(dict(i=i+1,episode=ep,task="survive_day",seed=seed,student=MACROS[a],
                        teacher=MACROS[teacher],valid=legal,who="teacher" if use_teacher else "student",
                        executed=prev,tag=tag,keep=bool(keep),near_log=distance,ray_type=ray.get("type"),before=before,after=after,effect=last,
                        milestones=info["newly"],reward=reward,ticks=ticks,ended=bool(done)),
                        ensure_ascii=False,default=lambda x:x.item())+"\n")
                    if done:
                        save_replay(out,f"{seed}-{ep}",dict(frames=np.stack(env.frames),trace=env.trace,
                                                           episode=info["episode"],seed=seed))
                        if i+1<num and monotonic()-started<1335:
                            x=env.reset("survive_day",seed)
                        ep+=1
                        ep_i=0
                        oldtick=0
                        prev=last=None
                    else:
                        ep_i+=1
            if ep_i:
                save_replay(out,f"{seed}-{ep}-tail",dict(frames=np.stack(env.frames),trace=env.trace,
                                                       episode=env.episode_summary(False),seed=seed))
            a={k:np.stack(v) for k,v in arrays.items()}
            np.savez_compressed(out/f"survive_day-{seed}.npz",**a)
            kept_chunks.append({k:a[k][kept] for k in DATA})
            row=dict(seed=seed,kept=len(kept),labels=label_hist,tags=tags,milestones=milestones,max_episode_ticks=peak_tick,
                     seconds=round(monotonic()-seg_begin,2),**stats)
            reports.append(row)
            dump(out/"collection.json",reports)
            print("SEGMENT",json.dumps(row),flush=True)
    finally:
        env.close()
    collect_seconds=monotonic()-started
    new={k:np.concatenate([x[k] for x in kept_chunks]) for k in DATA}
    assert len(selected)==len(new["labels"])
    np.savez_compressed(out/"selected-new.npz",**new)
    combined={k:np.concatenate((old[k],new[k])) for k in DATA}
    np.savez_compressed(out/"aggregated.npz",**combined)
    dump(out/"selected-strata.json",selected)
    n=len(old["labels"])
    f=np.bincount(combined["labels"],minlength=NUM_MACROS)/len(combined["labels"])
    w=np.where(f>0,np.maximum(f,1e-8)**-.5,0)
    class_weights=torch.as_tensor(w/(f*w).sum(),dtype=torch.float32)
    strata=defaultdict(list)
    for i,(seed,tag,correction,_) in enumerate(selected):
        strata[seed,tag,correction].append(i)
    strata=list(strata.values())
    opt=torch.optim.Adam(model.parameters(),lr=.000075)
    actor={k:v.detach().clone() for k,v in model.pi.state_dict().items()}
    losses=[]
    for i in range(96):
        model.train()
        chosen=rng.choice(len(strata),20,replace=len(strata)<20)
        new_rows=np.asarray([rng.choice(strata[k]) for k in chosen])
        ids=np.r_[rng.choice(n,44,replace=False),n+new_rows]
        loss=bc_step(model,opt,to_tensors({k:combined[k][ids] for k in OBS},"cpu"),
                     torch.from_numpy(combined["labels"][ids]).long(),class_weights)
        assert np.isfinite(loss)
        losses.append(loss)
        if i in (47,95):
            save_checkpoint(out/("bc.pt" if i==95 else "update-048.pt"),model,dict(init=str(BASE),original=str(HISTORY),
                                                                                 stage="p34_dagger",updates=i+1))
    shift=sum((v-actor[k]).square().sum().item() for k,v in model.pi.state_dict().items())**.5
    result=dict(steps=total,real_seconds=round(collect_seconds,2),fit_seconds=round(monotonic()-started-collect_seconds,2),
                all_rows=len(combined["labels"]),retained_old=n,new_rows=len(new["labels"]),labels=Counter(MACROS[i] for i in new["labels"]),
                strata=len(strata),dedup_buckets=len(bucket),actor_l2=shift,fit_loss=losses,segments=reports,peak_tree_rss_mib=round(peak,2))
    dump(out/"result.json",result)
    print("DAGGER",json.dumps({k:v for k,v in result.items() if k not in {"fit_loss","segments"}}),flush=True)
if __name__=="__main__":
    main()
