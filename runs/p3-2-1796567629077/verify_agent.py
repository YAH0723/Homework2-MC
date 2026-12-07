from pathlib import Path
import torch
import submission
from mc_rl.agents import PolicyAgent
from mc_rl.features import snapshot
from mc_rl.macros import MACRO_INDEX
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.models import load_checkpoint

root=Path(__file__).resolve().parent
torch.set_num_threads(1)
from mc_rl.tasks import TASK_INDEX
assert submission.agent.task_index==TASK_INDEX["survive_day"]
assert not submission.model.zero_level_mask
raw=MockSurviveEnv().reset()
state=snapshot(raw)
model,_=load_checkpoint(root/"mask-directed-checkpoint.pt","cpu")
agent=PolicyAgent(model,deterministic=True)
with torch.no_grad():
    model.pi.weight.zero_()
    model.pi.bias.zero_()
    model.pi.bias[MACRO_INDEX["look_level"]]=20
state["pitch"]=0
assert agent.choose(raw,state)!="look_level"
model.zero_level_mask=False
assert agent.choose(raw,state)=="look_level"
model.zero_level_mask=True
state["pitch"]=-.1
assert agent.choose(raw,state)=="look_level"
print("Existing submission loads with the original mask; opt-in checkpoint PolicyAgent suppresses level only at zero.")

