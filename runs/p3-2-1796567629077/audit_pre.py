from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from mc_rl.imitation import bc_step
from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.models import load_checkpoint,save_checkpoint,to_tensors,PITCH_INDEX
from mc_rl.ppo import ppo_loss

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/"p3-1-1796564562293"
OBS=("vec","pov","mask")
LEVEL=MACRO_INDEX["look_level"]
torch.set_num_threads(1)

def table(rows,fields):
    return {f:[min(x),median(x),max(x)] for f in fields if (x:=[m[f] for m in rows if f in m])}

def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

old_metrics=read(PREV/"ppo/metrics.jsonl")
old_ep=read(PREV/"ppo/episodes.jsonl")
ppo=dict(actor_table=table([m for m in old_metrics if not m["value_only"]],
    ("pg_loss","vf_loss","bc_loss","bc_acc","bc_valid_frac","entropy","approx_kl","clip_frac","grad_norm","mean_score","bc_coef")),
    episode_returns=table(old_ep,("return_",)), episodes_by_task=Counter(m["task"] for m in old_ep),
    reward_parts={key:sum(e["reward_parts"].get(key,0) for e in old_ep) for key in old_ep[0]["reward_parts"]},
    teacher_class_counts_logged=False)
archived_logits=[]
archived_state=[]
for path in sorted((PREV/"dagger").glob("*-[0-9]*.npz")):
    with np.load(path) as data:
        archived_logits.append(data["logits"])
        archived_state.append(data["vec"][:,PITCH_INDEX])
z=torch.from_numpy(np.concatenate(archived_logits)).float()
h=torch.from_numpy(np.concatenate(archived_state)==0)
p=z.softmax(-1)
p_ab=z.clone()
p_ab[h,LEVEL]=-torch.inf
p_ab=p_ab.softmax(-1)
archived_policy=dict(rows=len(z),horizontal=int(h.sum()),zero_level_argmax=int((h&(p.argmax(-1)==LEVEL)).sum()),
    zero_level_stochastic_expected=float(p[h,LEVEL].sum()),other_after_mask=Counter(
        MACROS[i] for i in p_ab[h&(p.argmax(-1)==LEVEL)].argmax(-1).tolist()),
    stochastic_changes_expected=float((1-p.max(-1).values).sum()),
    note="Archived logits are from the P3.1 student acting policy, not its fitted DAgger output.")
source=PREV/"dagger/bc.pt"
original,_=load_checkpoint(source,"cpu")
improved,_=load_checkpoint(source,"cpu")
improved.zero_level_mask=True
assert not original.zero_level_mask
with np.load(PREV/"dagger/aggregated.npz") as data:
    rows=np.flatnonzero((data["vec"][:,PITCH_INDEX]==0)&data["mask"][:,LEVEL])[:3]
    tensors=to_tensors({k:data[k][rows] for k in OBS},"cpu")
tensors["vec"][1,PITCH_INDEX]=1e-5
tensors["vec"][2,PITCH_INDEX]=-.125
prev=tensors["mask"].clone()
effective=improved.policy_mask(tensors)
delta=torch.nonzero(prev^effective)
assert delta.tolist()==[[0,LEVEL]]
assert torch.equal(tensors["mask"],prev)
with torch.no_grad():
    new,v=improved(tensors)
    before,_=original(tensors)
    for k in range(3):
        allowed=effective[k]
        assert torch.equal(before[k,allowed],new[k,allowed])
    action, employed, _=improved.act(tensors)
    assert torch.equal(employed,torch.distributions.Categorical(logits=new).log_prob(action))
    assert effective.gather(1,action[:,None]).all()
    assert new.softmax(-1)[0,LEVEL]==0 and new.softmax(-1)[1,LEVEL]>0
save_checkpoint(ROOT/"mask-directed-checkpoint.pt",improved)
reloaded,_=load_checkpoint(ROOT/"mask-directed-checkpoint.pt","cpu")
assert reloaded.zero_level_mask and torch.equal(reloaded.policy_mask(tensors),effective)
# The BC-only batch with a newly incompatible teacher target must not change parameters.
optimizer=torch.optim.SGD(improved.parameters(),lr=1e-4)
initial={name:value.detach().clone() for name,value in improved.pi.state_dict().items()}
class_w=torch.ones(new.shape[1])
invalid_loss=bc_step(improved,optimizer,{k:v[:1] for k,v in tensors.items()},torch.tensor([LEVEL]),class_w)
assert invalid_loss==0 and all(torch.equal(p,initial[k]) for k,p in improved.pi.state_dict().items())
valid_teacher=action.clone()
teacher=action.clone()
teacher[0]=LEVEL
loss=bc_step(improved,optimizer,tensors,teacher,class_w)
assert np.isfinite(loss) and any(not torch.equal(p,initial[k]) for k,p in improved.pi.state_dict().items())
new,v=improved(tensors)
lp=torch.distributions.Categorical(logits=new.detach()).log_prob(action)
pw,terms=ppo_loss(new,v,effective,action,lp,torch.tensor([-.3,1.5,.4]),torch.zeros(3),teacher,.2,.5,.01,.55)
assert torch.isfinite(pw) and abs(terms["bc_valid_frac"]-2/3)<1e-5
result=dict(previous_ppo=ppo,archived_logits=archived_policy,
            directed_test=dict(mask_changed_only=[[0,"look_level"]],old_checkpoint_default=False,
                               candidate_roundtrip=True,rollout_logp_matches=True,bc_zero_invalid=invalid_loss,
                               bc_mixed_loss=loss,ppo_valid_fraction=terms["bc_valid_frac"]))
(ROOT/"pretraining-audit.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))

