from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from mc_rl.agents import DaytimeScript
from mc_rl.expert import Expert
from mc_rl.imitation import bc_step
from mc_rl.models import ActorCritic, to_tensors
from mc_rl.ppo import DEFAULTS, ppo_loss, ppo_update
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.features import vector_size
from mc_rl.macros import NUM_MACROS, MACROS
from mc_rl.render import save_replay, render_all_replays

torch.set_num_threads(1)
torch.manual_seed(17)
run = Path("runs/stage2-route3-reviewed-1796551697216") / "boundary"
run.mkdir()

baseline = DaytimeScript()
empty = {"sun": .5, "log": 0, "planks": 0, "stick": 0, "crafting_table": 0}
assert baseline.choose(None, empty) == "sneak"
day = dict(empty, sun=.51)
assert [baseline.choose(None, day) for _ in range(2)] == ["turn_right", "chop"]
assert baseline.choose(None, dict(day, log=1)) == "craft_planks"
assert baseline.choose(None, dict(day, planks=4)) == "craft_stick"
assert baseline.choose(None, dict(day, planks=4, stick=4)) == "craft_table"
assert baseline.choose(None, dict(day, stick=4, crafting_table=1)) == "sneak"


class IndependentLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2, 2))

    def forward(self, obs):
        return self.logits, None


toy = IndependentLogits()
optimizer = torch.optim.SGD(toy.parameters(), lr=.1)
loss = bc_step(toy, optimizer, None, torch.tensor([0, 1]), torch.tensor([1., 3.]), max_grad_norm=10.)
assert np.isclose(loss, np.log(2))
torch.testing.assert_close(toy.logits.detach(), torch.tensor([[.0125, -.0125], [-.0375, .0375]]))
torch.testing.assert_close(toy.logits.grad, torch.tensor([[-.125, .125], [.375, -.375]]))

logits = torch.zeros(2, 2, requires_grad=True)
new_logp = torch.full((2,), -np.log(2), dtype=torch.float32)
old_logp = new_logp - torch.tensor([1.3, .7]).log()
_, stats = ppo_loss(logits, torch.zeros(2), torch.ones(2, 2, dtype=torch.bool),
                    torch.zeros(2, dtype=torch.long), old_logp, torch.tensor([1., -1.]),
                    torch.zeros(2), torch.full((2,), -1), .2, .5, 0., 0.)
assert np.isclose(stats["pg_loss"], -.2) and stats["clip_frac"] == 1.

model = ActorCritic(vector_size(), NUM_MACROS, arch="mlp")
optimizer = torch.optim.Adam(model.parameters())
obs = {"vec": np.ones((2, vector_size()), dtype=np.float32),
       "mask": np.ones((2, NUM_MACROS), dtype=bool),
       "pov": np.zeros((2, 64, 64, 3), dtype=np.uint8)}
with torch.no_grad():
    _, value = model(to_tensors(obs, "cpu"))
data = {**obs, "actions": [0, 0], "logp": [0., 0.], "adv": [1., -1.],
        "ret": value.numpy() + 1., "labels": [2, 2]}
data = {key: np.asarray(val) for key, val in data.items()}
actor = model.pi.weight.detach().clone()
trunk = {name: p.detach().clone() for name, p in model.vec.named_parameters()}
value_weight = model.v.weight.detach().clone()
warmup = ppo_update(model, optimizer, data, {**DEFAULTS, "epochs": 1}, .5, "cpu", value_only=True)
assert torch.equal(model.pi.weight, actor)
assert all(torch.equal(p, trunk[name]) for name, p in model.vec.named_parameters())
assert not torch.equal(model.v.weight, value_weight)
assert np.isfinite(warmup["grad_norm"])

teacher = TaskEnv(make_base_factory("mock"), expert=Expert(seed=3), record=True)
try:
    teacher.reset("survive_day", 3)
    done = False
    actions = Counter()
    while not done and sum(actions.values()) < 6000:
        index = teacher.expert_action()
        actions[MACROS[index]] += 1
        _, _, done, info = teacher.step(index)
    assert done and info["episode"]["score"] >= 80
    assert actions["eat"] > 0 and info["episode"]["events"].get("ate", 0) > 0
    save_replay(run, "mock_teacher_full_day", {"frames": np.stack(teacher.frames), "trace": teacher.trace,
                                              "episode": info["episode"], "seed": 3})
    render_all_replays(run)
    print(json.dumps({"weighted_bc_loss": loss, "ppo_two_sided_clipped_loss": stats["pg_loss"],
                      "warmup_grad_norm": warmup["grad_norm"], "mock_teacher_full_day": info["episode"],
                      "actions": dict(actions)}, ensure_ascii=False))
finally:
    teacher.close()

