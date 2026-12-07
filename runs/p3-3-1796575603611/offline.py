from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch

from mc_rl.features import core_vector_size,task_of_vectors
from mc_rl.imitation import load_demos
from mc_rl.macros import MACROS,MACRO_INDEX
from mc_rl.models import load_checkpoint,to_tensors,PITCH_INDEX
from mc_rl.ppo import DEFAULTS,ReplayBC,compute_gae,ppo_update
from mc_rl.tasks import TASKS,TASK_INDEX,ALL_TASK_NAMES

R=Path(__file__).resolve().parent
P32=R.parent/"p3-2-1796567629077"
P31=R.parent/"p3-1-1796564562293"
BASE=P32/"dagger/bc.pt"
OBS=("vec","pov","mask")
torch.set_num_threads(1)
rng=np.random.default_rng(33)

def jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines()]
def stats(values):
    a=np.asarray(values)
    return dict(n=len(a),q=np.quantile(a,[0,.05,.5,.95,1]).tolist(),mean=float(a.mean()),std=float(a.std()))

def prior(path):
    samples=[x for x in jsonl(path/"ppo/metrics.jsonl") if not x["value_only"]]
    episodes=jsonl(path/"ppo/episodes.jsonl")
    out=dict(updates=len(samples),metrics={k:stats([r[k] for r in samples]) for k in
        ("pg_loss","vf_loss","entropy","bc_loss","approx_kl","clip_frac","grad_norm","bc_acc","bc_valid_frac")},
        ends=Counter(e["task"] for e in episodes),episode_returns=stats([r["return_"] for r in episodes]),
        historical_logged_advantages=any("adv_quantiles" in r for r in samples))
    logs=path/"ppo/real_labels.jsonl"
    if logs.exists():
        rows=jsonl(logs)
        out["actual_rewards"]=stats([r["reward"] for r in rows])
        out["zero_reward"]=sum(r["reward"]==0 for r in rows)
        out["teacher_labels"]=Counter(r["label"] for r in rows if r["valid"])
        out["decisions_by_task"]=Counter(r["task"] for r in rows)
        out["reward_by_task"]={t:stats([r["reward"] for r in rows if r["task"]==t]) for t in out["decisions_by_task"]}
    return out

archive=load_demos([P32/"dagger/aggregated.npz"])
raw=jsonl(P32/"ppo/real_labels.jsonl")
actual=load_demos([P32/"ppo/probe-sampled.npz"])
chosen_ticks=[r for r in raw if (r["i"]-1)%4==0 and not r["crash"]]
assert len(chosen_ticks)==len(actual["vec"])
actions=np.array([MACRO_INDEX[r["action"]] for r in chosen_ticks])
assert np.all(actual["groups"]==np.array([r["seed"] for r in chosen_ticks]))
assert np.all(actual["labels"]==np.array([MACRO_INDEX[r["label"]] if r["valid"] else -1 for r in chosen_ticks]))
eval_groups=(1823,1905)
task=task_of_vectors(archive["vec"])
a0,_=load_checkpoint(BASE,"cpu")
a0.eval()
held={}
for seed in eval_groups:
    take=(archive["groups"]==seed) & (task==TASK_INDEX["shelter"])
    assert take.any()
    held[seed]={k:archive[k][take] for k in (*OBS,"labels")}
# Reserve a held-out map for wood/craft in each case as well.
for name,seed in (("wood",1902),("craft",1904)):
    take=(archive["groups"]==seed)&(task==TASK_INDEX[name])
    assert take.any()
    held[seed]={k:archive[k][take] for k in (*OBS,"labels")}
observed={k:actual[k] for k in OBS}
with torch.no_grad():
    init_logits,init_value=a0(to_tensors(observed,"cpu"))
    initial_logp=torch.distributions.Categorical(logits=init_logits).log_prob(torch.from_numpy(actions)).numpy()
assert np.isfinite(initial_logp).all() and initial_logp.min()>-1000
# This reconstructs a matched probe, not the historical on-policy GAE.
# Four original rewards are aggregated between stored observations; initial values are re-estimated today.
reward=[]
terminal=[]
for r in chosen_ticks:
    window=raw[r["i"]-1:r["i"]+3]
    collected=0
    end=False
    for i,x in enumerate(window):
        collected+=.99**i*x["reward"]
        if x["natural_end"] or x["boundary_truncated"] or x["crash"]:
            end=True
            break
    reward.append(collected)
    terminal.append(end)
adv,ret=compute_gae(reward,init_value.numpy(),terminal,0.,.99**4,.95**4)
data={**observed,"actions":actions,"logp":initial_logp,"adv":adv,"ret":ret,"labels":actual["labels"]}
preserve=~np.isin(archive["groups"],list(held))
replay_source={k:v[preserve] for k,v in archive.items()}

def skill_probe(model):
    result={}
    for seed,subset in held.items():
        with torch.no_grad():
            p=model(to_tensors({k:subset[k] for k in OBS},"cpu"))[0].softmax(-1).numpy()
        ys=subset["labels"]
        result[str(seed)]=dict(n=len(ys),correct=int((p.argmax(1)==ys).sum()),
                          teacher_probability=float(p[np.arange(len(ys)),ys].mean()))
    result["macro_avg_p"]=float(np.mean([v["teacher_probability"] for v in result.values()]))
    result["shelter_avg_p"]=float(np.mean([result[str(seed)]["teacher_probability"] for seed in eval_groups]))
    return result

before=skill_probe(a0)
replay=ReplayBC(replay_source,a0,"cpu",16,3301)
check_loss,_=replay.loss(a0)
grad=torch.autograd.grad(check_loss,a0.pi.weight)[0]
assert torch.isfinite(grad).all() and grad.norm()>0
for v in (a0.pi.weight,a0.v.weight):
    assert v.grad is None
invalid={k:v[:1].copy() for k,v in archive.items()}
invalid["labels"][0]=MACRO_INDEX["look_level"]
invalid["vec"][0,PITCH_INDEX]=0
invalid["mask"][0,MACRO_INDEX["look_level"]]=True
try:
    ReplayBC(invalid,a0,"cpu",16,3302)
except ValueError:
    rejected=True
else:
    raise AssertionError("A zero-pitch look_level replay label was not rejected")

batches=[rng.choice(len(actual["labels"]),64,replace=False) for _ in range(20)]
cfg={**DEFAULTS,"epochs":2,"minibatch":32,"target_kl":None,"lr":3e-5}
def trial(coef):
    net,_=load_checkpoint(BASE,"cpu")
    optimizer=torch.optim.Adam(net.parameters(),lr=cfg["lr"],eps=1e-5)
    sampler=ReplayBC(replay_source,net,"cpu",16,3301)
    log=[]
    np.random.seed(123)
    args={**cfg,"replay_bc_coef":coef}
    for update,ids in enumerate(batches):
        sample={k:v[ids] for k,v in data.items()}
        log.append(ppo_update(net,optimizer,sample,args,.55,"cpu",value_only=update==0,replay=sampler))
    assert np.isfinite([v for row in log for v in row.values()]).all()
    assert "replay_bc_loss" not in log[0]
    return dict(probe=skill_probe(net),updates=log,kl_max=max(r.get("approx_kl",0) for r in log),
                final_head_l2=sum((v-a0.pi.state_dict()[k]).square().sum().item() for k,v in net.pi.state_dict().items())**.5)
res={"online_only":trial(0),"online_and_replay":trial(.15)}
assert "replay_bc_loss" not in res["online_only"]["updates"][1]
assert "replay_bc_loss" in res["online_and_replay"]["updates"][1]
a,b=(res[k] for k in ("online_only","online_and_replay"))
all_delta=b["probe"]["macro_avg_p"]-a["probe"]["macro_avg_p"]
shelter_delta=b["probe"]["shelter_avg_p"]-a["probe"]["shelter_avg_p"]
# A small retention gain with no large added KL is enough for the bounded real trial.
adopt=max(all_delta,shelter_delta)>=.01 and min(all_delta,shelter_delta)>-.02 and b["kl_max"]<a["kl_max"]+.005
probe={}
core=core_vector_size()
for name in ("wood","craft","shelter"):
    ids=np.flatnonzero(task==TASK_INDEX[name])[:120]
    obs={k:archive[k][ids] for k in OBS}
    altered={**obs,"vec":obs["vec"].copy()}
    altered["vec"][:,core-len(TASKS):core]=0
    altered["vec"][:,core-len(TASKS)+TASK_INDEX["survive_day"]]=1
    with torch.no_grad():
        p=a0(to_tensors(obs,"cpu"))[0].softmax(-1)
        q=a0(to_tensors(altered,"cpu"))[0].softmax(-1)
    probe[name]=dict(rows=len(ids),changed=int((p.argmax(1)!=q.argmax(1)).sum()),tv=float((p-q).abs().sum(1).mean()/2))
p32_ret=json.loads((P32/"retention.json").read_text())["models"]
output=dict(p31=prior(P31),p32=prior(P32),p32_checkpoint_retention={k:dict(old=v["historic_shelter_p"],new=v["new_task_mean"]) for k,v in p32_ret.items()},
     replay_rows=len(replay_source["labels"]),excluded_groups=list(held),total_sparse_rows=len(actual["labels"]),
     surrogate_advantages=stats(adv),surrogate_returns=stats(ret),
     directed=dict(replay_gradient_norm=float(grad.norm()),invalid_rejected=rejected),before=before,arms=res,
     macro_gain=all_delta,shelter_gain=shelter_delta,adopt=adopt,real_replay_coef=.15 if adopt else 0.0,conditioning=probe,
     task_counts=Counter(ALL_TASK_NAMES[i] for i in task))
(R/"offline.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
print("REPLAY",json.dumps({k:output[k] for k in ("directed","before","macro_gain","shelter_gain","adopt","real_replay_coef","conditioning")}),flush=True)

