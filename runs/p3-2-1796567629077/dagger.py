from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import shutil
import sys
from time import monotonic

import numpy as np
import psutil
import torch

from mc_rl.imitation import bc_step, load_demos
from mc_rl.macros import MACROS, MACRO_INDEX, NUM_MACROS
from mc_rl.models import load_checkpoint, save_checkpoint, to_tensors
from mc_rl.render import save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.expert import Expert
from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "p3-1-1796564562293"
sys.path.insert(0, str(PREVIOUS))
from dagger_real import snapshot, effect

PLAN = (("wood",1901),("craft",1903),("shelter",1905),
        ("wood",1902),("craft",1904),("shelter",1906))
OBS = ("vec","pov","mask")
FIELDS = (*OBS,"labels","groups")
LEVEL = MACRO_INDEX["look_level"]
TURN = {"turn_left","turn_right","turn_left_big","turn_right_big"}

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=lambda x:x.item())+"\n")

def key_image(pov):
    block = pov.reshape(4,16,4,16,3).mean((1,3))
    return tuple(np.round(block / 48).astype(int).ravel())

def quality_tag(task, action, before, prev, last):
    if action == "look_level" and before["pitch"] == 0:
        return "level_without_effect"
    if prev == "chop" and last and not last["inventory"]:
        return "chop_recovery"
    if action in TURN and prev in TURN:
        return "turn_recovery"
    if last and not last["meaningful"]:
        return "other_stall"
    if task == "shelter":
        return "shelter_sealed" if before["sealed"] else "shelter_dig_seal"
    if task == "craft":
        return "wood_to_craft" if before["log"] or before["planks"] or before["crafting_table"] else "craft_find_wood"
    return "wood_approach_align"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--retain-demos", type=Path, required=True)
    args=p.parse_args()
    out=ROOT/"dagger"
    out.mkdir()
    retain=out/"retained-original.npz"
    shutil.copyfile(args.retain_demos,retain)
    original=load_demos([retain])
    torch.set_num_threads(1)
    torch.manual_seed(32)
    rng=np.random.default_rng(32)
    model,_=load_checkpoint(args.init,"cpu")
    model.eval()
    fields={k:[] for k in FIELDS}
    selected=[]
    buckets=Counter()
    segments=[]
    max_rss=0
    cpu_start=psutil.cpu_times()
    proc=psutil.Process()
    started=monotonic()
    env=TaskEnv(make_base_factory("minerl",privileged=True),action_repeat=8,pov_size=64,
                record=True,record_every=4,expert=Expert(seed=32))
    try:
        for task,seed in PLAN:
            assert seed not in EVAL_SEEDS
            if monotonic()-started>750:
                break
            tag=f"{task}-{seed}"
            obs=env.reset(task,seed)
            seg_started=monotonic()
            raw={k:[] for k in (*FIELDS,"logits")}
            counts=Counter()
            labels=Counter()
            failures=Counter()
            gained=Counter()
            histories=Counter()
            last=None
            previous=None
            ticks=0
            keep=[]
            with (out/f"{tag}.jsonl").open("x",buffering=1) as log:
                for i in range(112):
                    if monotonic()-started>790 and sum(s["decisions"] for s in segments)+i>=512:
                        break
                    before=snapshot(env.state)
                    with torch.no_grad():
                        tensors=to_tensors({k:obs[k][None] for k in OBS},"cpu")
                        logits=model(tensors)[0][0].numpy()
                        policy_mask=model.policy_mask(tensors)[0].numpy()
                    a=int(logits.argmax())
                    t=MACRO_INDEX[env.expert.act(env.state,env.priv,env.mem,env.tracker)]
                    compatible=bool(policy_mask[t])
                    failure=quality_tag(task,MACROS[a],before,previous,last)
                    correction=compatible and t!=a
                    use_teacher=bool(i>=44 and compatible and rng.random()<.40)
                    issued=t if use_teacher else a
                    labels[MACROS[t]]+=1
                    histories[MACROS[a]]+=1
                    counts["teacher_executed" if use_teacher else "student_executed"]+=1
                    counts["valid"]+=compatible
                    counts["student_disagreements"]+=correction and not use_teacher
                    counts["teacher_disagreements_executed"]+=correction and use_teacher
                    if correction:
                        failures[failure]+=1
                    for k in OBS:
                        raw[k].append(obs[k].copy())
                    raw["labels"].append(t if compatible else -1)
                    raw["groups"].append(seed)
                    raw["logits"].append(logits.copy())
                    key=(task,seed,failure,t,round(before["x"]/1.5),round(before["z"]/1.5),
                         round(before["yaw"]/30),round(before["pitch"]/15),
                         *(before[k] for k in ("log","planks","crafting_table","sealed","hand")),
                         key_image(obs["pov"]))
                    kept=compatible and buckets[key]<2
                    if kept:
                        buckets[key]+=1
                        keep.append(i)
                        selected.append((task,seed,failure,MACROS[t],bool(correction),bool(use_teacher)))
                    next_obs,reward,done,info=env.step(issued)
                    after=snapshot(env.state)
                    last=effect(before,after)
                    previous=info["macro"]
                    gained.update(info["newly"])
                    dt=int(info["ticks"])-ticks
                    ticks=int(info["ticks"])
                    counts["game_ticks"]+=max(dt,0)
                    counts["teacher_disagreements_with_effect"]+=correction and use_teacher and (last["meaningful"] or bool(info["newly"]))
                    counts["natural_episodes"]+=int(done)
                    row=dict(index=i,task=task,seed=seed,student=MACROS[a],teacher=MACROS[t],
                             teacher_legal=compatible,student_executed=not use_teacher,executed=previous,
                             before=before,after=after,effect=last,milestones=info["newly"],end=bool(done),
                             failure=failure,keep=bool(kept),reward=reward,ticks=ticks)
                    log.write(json.dumps(row,default=lambda x:x.item(),ensure_ascii=False)+"\n")
                    counts["decisions"]+=1
                    if i%12==0:
                        rss=0
                        for child in [proc,*proc.children(recursive=True)]:
                            try:
                                rss+=child.memory_info().rss
                            except psutil.NoSuchProcess:
                                pass
                        max_rss=max(max_rss,rss/2**20)
                    obs=next_obs
                    if done or i==111:
                        save_replay(out,f"{tag}-{i:03d}",dict(frames=np.stack(env.frames),trace=env.trace,
                                    episode=env.episode_summary(env.state["alive"]<=.5),seed=seed))
                    if done and i<111:
                        obs=env.reset(task,seed)
                        previous,last,ticks=None,None,0
            if not keep:
                continue
            batch={k:np.stack(v) for k,v in raw.items()}
            np.savez_compressed(out/f"{tag}.npz",**batch)
            for k in FIELDS:
                fields[k].append(batch[k][keep])
            segment=dict(task=task,seed=seed,kept=len(keep),label_hist=labels,failure_hist=failures,
                         student_hist=histories,milestones=gained,run_s=round(monotonic()-seg_started,2),**counts)
            segments.append(segment)
            write_json(out/"collection.json",dict(segments=segments,peak_tree_rss_mib=round(max_rss,2)))
            print("SEGMENT",json.dumps(segment),flush=True)
    finally:
        env.close()
    cpu_end=psutil.cpu_times()
    replay_wall=monotonic()-started
    new={k:np.concatenate(v) for k,v in fields.items()}
    np.savez_compressed(out/"selected-new.npz",**new)
    write_json(out/"selected-strata.json",selected)
    assert len(new["labels"])==len(selected)
    keep_old=[]
    with torch.no_grad():
        for indices in np.array_split(np.arange(len(original["labels"])),8):
            m=model.policy_mask(to_tensors({k:original[k][indices] for k in OBS},"cpu")).numpy()
            keep_old.extend(m[np.arange(len(indices)),original["labels"][indices]])
    preserved={k:original[k][keep_old] for k in FIELDS}
    n=len(preserved["labels"])
    combined={k:np.concatenate([preserved[k],new[k]]) for k in FIELDS}
    np.savez_compressed(out/"aggregated.npz",**combined)
    probs=np.bincount(combined["labels"],minlength=NUM_MACROS)/len(combined["labels"])
    weights=np.where(probs>0,np.maximum(probs,1e-8)**-.5,0)
    weights=torch.tensor(weights/(weights*probs).sum(),dtype=torch.float32)
    strata=defaultdict(list)
    for i,(task,seed,failure,_,different,_) in enumerate(selected):
        strata[task,seed,failure,different].append(i)
    strata=list(strata.values())
    opt=torch.optim.Adam(model.parameters(),lr=.00015)
    before_weights={k:v.detach().clone() for k,v in model.pi.state_dict().items()}
    losses=[]
    for step in range(96):
        model.train()
        i_old=rng.choice(n,32,replace=False)
        i_new=np.array([rng.choice(strata[j]) for j in rng.choice(len(strata),32,replace=len(strata)<32)])
        idx=np.r_[i_old,n+i_new]
        loss=bc_step(model,opt,to_tensors({k:combined[k][idx] for k in OBS},"cpu"),
                     torch.from_numpy(combined["labels"][idx]).long(),weights)
        assert np.isfinite(loss)
        losses.append(loss)
        if step in (47,95):
            save_checkpoint(out/(f"u{step+1}.pt" if step==47 else "bc.pt"),model,
                            dict(stage="p32_dagger",updates=step+1,init=str(args.init),retain=str(args.retain_demos)))
    actor_delta=sum((v-before_weights[k]).square().sum().item() for k,v in model.pi.state_dict().items())**.5
    final=dict(segments=segments,original_rows=len(original["labels"]),retained_rows=n,new_selected=len(selected),
               combined_rows=len(combined["labels"]),unique_buckets=len(buckets),optimization_strata=len(strata),
               label_hist=Counter(MACROS[x] for x in new["labels"]),kept_by_failure=Counter(x[2] for x in selected),
               fit_losses=losses,actor_delta=actor_delta,zero_level_mask=model.zero_level_mask,
               source=str(args.init),peak_tree_rss_mib=round(max_rss,2),real_seconds=round(replay_wall,2),
               total_seconds=round(monotonic()-started,2),mean_host_cpu_pct=round(
                    100*(1-(cpu_end.idle-cpu_start.idle)/(sum(cpu_end)-sum(cpu_start))),2))
    write_json(out/"result.json",final)
    print("RESULT",json.dumps({k:v for k,v in final.items() if k not in {"segments","fit_losses"}}),flush=True)

if __name__=="__main__":
    main()

