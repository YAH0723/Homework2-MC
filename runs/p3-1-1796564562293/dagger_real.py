"""One real DAgger round with on-policy failure prefixes and exact observability."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import psutil
import torch
from mc_rl.expert import Expert
from mc_rl.imitation import bc_step, load_demos
from mc_rl.macros import MACROS, MACRO_INDEX, NUM_MACROS
from mc_rl.models import load_checkpoint, save_checkpoint, to_tensors
from mc_rl.render import save_replay, render_all_replays
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS

ROOT=Path(__file__).resolve().parent
OBS=("vec","pov","mask")
PLAN=(("wood",1821,96,56),("shelter",1823,88,56),("wood",1861,100,50),("craft",1862,100,44))


def snapshot(s):
    return {k:s[k] for k in ("x","y","z","yaw","pitch","air","life","food","stuck","log","planks","stick",
                              "crafting_table","wooden_pickaxe","wooden_sword","meat","sealed","hand")}


def effect(before,after):
    pos=math.hypot(after["x"]-before["x"],after["z"]-before["z"])
    yaw=abs((after["yaw"]-before["yaw"]+180)%360-180)
    pitch=abs(after["pitch"]-before["pitch"])
    inventory=any(after[k]!=before[k] for k in ("log","planks","stick","crafting_table",
                                                "wooden_pickaxe","wooden_sword","meat","sealed","hand"))
    return dict(travel=pos, yaw=yaw, pitch=pitch, inventory=inventory,
                meaningful=bool(pos>=.20 or abs(after["y"]-before["y"])>=.35 or yaw>=3 or pitch>=3 or inventory))


def immutable(dst,source):
    dst.write_bytes(source.read_bytes())


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--init",type=Path,required=True)
    cli.add_argument("--retain-demos",type=Path,required=True)
    args=cli.parse_args()
    out=ROOT/"dagger"
    out.mkdir()
    started=monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(27)
    rng=np.random.default_rng(27)
    model,_=load_checkpoint(args.init,"cpu")
    immutable(out/"retained-original.npz",args.retain_demos)
    original=load_demos([out/"retained-original.npz"])
    assert np.all(original["mask"][np.arange(len(original["labels"])),original["labels"]])
    original_hash=hashlib.sha256(args.retain_demos.read_bytes()).hexdigest()
    arrays=[]
    segment_stats=[]
    valid_rows=[]
    model.eval()
    env=TaskEnv(make_base_factory("minerl",privileged=True),action_repeat=8,pov_size=64,
                record=True,record_every=2,expert=Expert(seed=27))
    proc=psutil.Process()
    peak_rss=0
    try:
        for task,seed,count,prefix in PLAN:
            assert seed not in EVAL_SEEDS
            obs=env.reset(task,seed)
            batch={k:[] for k in (*OBS,"labels","groups","logits")}
            records=[]
            completed=0
            episode_id=0
            started_segment=monotonic()
            tag=f"{task}-{seed}"
            with (out/f"{tag}.jsonl").open("x") as handle:
                for i in range(count):
                    if monotonic()-started>530:
                        break
                    before=snapshot(env.state)
                    with torch.no_grad():
                        logits,_=model(to_tensors({k:obs[k][None] for k in OBS},"cpu"))
                        logits=logits[0].numpy()
                    student=int(np.argmax(logits))
                    teacher_name=env.expert.act(env.state,env.priv,env.mem,env.tracker)
                    teacher=MACRO_INDEX[teacher_name]
                    valid=bool(obs["mask"][teacher])
                    use_teacher=bool(i>=prefix and valid and rng.random()<.40)
                    issued=teacher if use_teacher else student
                    level_state=MACROS[student]=="look_level" and abs(before["pitch"])<=.01
                    priv=env.priv or {}
                    for k in OBS:
                        batch[k].append(obs[k].copy())
                    batch["labels"].append(teacher if valid else -1)
                    batch["groups"].append(seed)
                    batch["logits"].append(logits.copy())
                    next_obs, r, done, info=env.step(issued)
                    after=snapshot(env.state)
                    delta=effect(before,after)
                    row=dict(row=i,episode=episode_id,who="teacher" if use_teacher else "student",
                             student=MACROS[student],teacher=teacher_name,teacher_legal=valid,
                             executed=info["macro"],zero_level_state=level_state, before=before,after=after,
                             ray=priv.get("ray"),nearest_log=priv.get("nearest_log"),
                             effect=delta, milestones=info["newly"], ticks=info["ticks"])
                    records.append(row)
                    handle.write(json.dumps(row,default=lambda x:x.item(),ensure_ascii=False)+"\n")
                    handle.flush()
                    if valid:
                        valid_rows.append(row)
                    obs=next_obs
                    if i%16==0:
                        peak_rss=max(peak_rss,sum(p.memory_info().rss for p in [proc,*proc.children(recursive=True)]
                                                 if p.is_running())/2**20)
                    if done:
                        completed+=1
                        save_replay(out,f"{tag}-{episode_id}",dict(frames=np.stack(env.frames),trace=env.trace,
                                    episode=info.get("episode"),seed=seed))
                        episode_id+=1
                        if i+1<count:
                            obs=env.reset(task,seed)
                if env.frames:
                    save_replay(out,f"{tag}-{episode_id}-tail",dict(frames=np.stack(env.frames),trace=env.trace,
                                episode=env.episode_summary(env.state["alive"]<=.5),seed=seed))
            if not records:
                continue
            arr={k:np.stack(value) for k,value in batch.items()}
            np.savez_compressed(out/f"{tag}.npz",**arr)
            keep=arr["labels"]>=0
            arrays.append({k:arr[k][keep] for k in (*OBS,"labels","groups")})
            segment=dict(task=task,seed=seed,decisions=len(records),complete_episodes=completed,
                         student_executed=sum(x["who"]=="student" for x in records),
                         teacher_executed=sum(x["who"]=="teacher" for x in records),valid=int(keep.sum()),
                         wall_s=round(monotonic()-started_segment,2))
            segment_stats.append(segment)
            print("DAgger segment",segment,flush=True)
    finally:
        env.close()
    new={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    assert len(new["labels"])==len(valid_rows)
    combined={k:np.concatenate([original[k],new[k]]) for k in original}
    np.savez_compressed(out/"aggregated.npz",**combined)
    correction=np.array([i for i,x in enumerate(valid_rows) if x["zero_level_state"] and x["teacher"]!="look_level"],
                        dtype=np.int64)
    probe=[x for x in valid_rows if x["zero_level_state"]]
    direct=[x for x in probe if x["who"]=="teacher" and x["teacher"]!="look_level"]
    assert sum(x["student_executed"] for x in segment_stats)>0
    assert len(new["labels"])>0
    with torch.no_grad():
        logits,_=model(to_tensors({k:new[k][correction] for k in OBS},"cpu")) if len(correction) else (None,None)
        pre=float(np.mean(logits.argmax(1).numpy()==new["labels"][correction])) if logits is not None else None
    before={key:t.detach().clone() for key,t in model.pi.state_dict().items()}
    counts=np.bincount(combined["labels"],minlength=NUM_MACROS)
    f=counts/len(combined["labels"])
    w=np.where(counts>0,1/np.sqrt(np.maximum(f,1e-7)),0.0)
    w=torch.as_tensor(w/(w*f).sum(),dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=.00015)
    losses=[]
    n=len(original["labels"])
    for i in range(80):
        model.train()
        focus=rng.choice(correction,8,replace=len(correction)<8) if len(correction) else np.zeros(0,dtype=int)
        idx=np.concatenate((rng.choice(n,32,replace=False),
                            n+rng.choice(len(new["labels"]),32-len(focus),replace=True),n+focus))
        loss=bc_step(model,opt,to_tensors({k:combined[k][idx] for k in OBS},"cpu"),
                     torch.from_numpy(combined["labels"][idx]),w)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite DAgger loss")
        losses.append(loss)
    save_checkpoint(out/"bc.pt",model,dict(stage="p31_dagger",round=1,updates=80,init=str(args.init)))
    model.eval()
    with torch.no_grad():
        logits,_=model(to_tensors({k:new[k][correction] for k in OBS},"cpu")) if len(correction) else (None,None)
        post=float(np.mean(logits.argmax(1).numpy()==new["labels"][correction])) if logits is not None else None
    actor_delta=math.sqrt(sum((t-before[k]).square().sum().item() for k,t in model.pi.state_dict().items()))
    result=dict(segments=segment_stats,original=str(args.retain_demos),original_sha256=original_hash,
                original_rows=n,valid_new=len(valid_rows),combined_rows=len(combined["labels"]),
                valid_student_disagreements=sum(x["who"]=="student" and x["student"]!=x["teacher"] for x in valid_rows),
                zero_level_states=len(probe),zero_level_student_executed=sum(x["who"]=="student" for x in probe),
                matched_correction_states=len(correction),zero_level_teacher_hist=Counter(x["teacher"] for x in probe),
                executed_corrections=len(direct),executed_corrections_with_effect=sum(x["effect"]["meaningful"] for x in direct),
                examples=direct[:8],correction_train_agreement_before=pre,correction_train_agreement_after=post,
                actor_delta=actor_delta,loss_first=losses[0],loss_last=losses[-1],updates=80,
                peak_rss_mib=round(peak_rss,2),runtime_s=round(monotonic()-started,2))
    (out/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    render_all_replays(out)
    print("DAgger",json.dumps({k:v for k,v in result.items() if k!="examples"}),flush=True)


if __name__=="__main__":
    main()

