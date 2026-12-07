from pathlib import Path

run=Path(__file__).resolve().parent
files=["mc_rl/models.py","mc_rl/ppo.py","mc_rl/imitation.py"]
for name in files:
    original=run/"pre-p32"/name
    original.parent.mkdir(parents=True,exist_ok=True)
    original.write_bytes(Path(name).read_bytes())

def subst(path,changes):
    p=Path(path)
    text=p.read_text()
    for old,new in changes:
        assert text.count(old)==1,(path,old)
        text=text.replace(old,new,1)
    p.write_text(text)

subst("mc_rl/models.py",[
('from torch.distributions import Categorical\n',
 'from torch.distributions import Categorical\n\nfrom mc_rl.features import VECTOR_NAMES\nfrom mc_rl.macros import MACRO_INDEX\n'),
('NEG_INF = -1e8\n','NEG_INF = -1e8\nPITCH_INDEX = next(i for i, (name, _) in enumerate(VECTOR_NAMES) if name == "pitch")\nLOOK_LEVEL_INDEX = MACRO_INDEX["look_level"]\n'),
('def __init__(self, vec_dim, num_actions, arch="cnn", hidden=256, vec_hidden=128, pov_size=64):',
 'def __init__(self, vec_dim, num_actions, arch="cnn", hidden=256, vec_hidden=128, pov_size=64,\n                 zero_level_mask=False):'),
('        self.arch = arch\n','        self.arch = arch\n        self.zero_level_mask = zero_level_mask\n        if zero_level_mask and vec_dim <= PITCH_INDEX:\n            raise ValueError("The zero-level mask requires the standard pitch feature")\n'),
('    def forward(self, obs):\n        h = self.features(obs)',
'''    def policy_mask(self, obs):
        """Restrict the student only when the standard pitch is exactly level."""
        mask = obs.get("mask")
        if not self.zero_level_mask:
            return mask
        if mask is None:
            mask = torch.ones((*obs["vec"].shape[:-1], self.num_actions),
                              dtype=torch.bool, device=obs["vec"].device)
        if mask.shape[-1] <= LOOK_LEVEL_INDEX:
            return mask
        mask = mask.clone()
        mask[..., LOOK_LEVEL_INDEX] &= obs["vec"][..., PITCH_INDEX] != 0
        return mask

    def forward(self, obs):
        h = self.features(obs)'''),
('        logits = self.pi(h)\n        mask = obs.get("mask")','        logits = self.pi(h)\n        mask = self.policy_mask(obs)'),
('        return {"vec_dim": self.vec_dim, "num_actions": self.num_actions, "arch": self.arch,\n                "hidden": self.hidden, "vec_hidden": self.vec_hidden, "pov_size": self.pov_size}',
'''        config = {"vec_dim": self.vec_dim, "num_actions": self.num_actions, "arch": self.arch,
                  "hidden": self.hidden, "vec_hidden": self.vec_hidden, "pov_size": self.pov_size}
        if self.zero_level_mask:
            config["zero_level_mask"] = True
        return config'''),
])
subst("mc_rl/ppo.py",[
('loss, part = ppo_loss(logits, value, obs["mask"], actions, old_logp, adv, ret, labels,',
 'loss, part = ppo_loss(logits, value, model.policy_mask(obs), actions, old_logp, adv, ret, labels,')
])
subst("mc_rl/imitation.py",[
('from mc_rl.models import ActorCritic, to_tensors','from mc_rl.models import ActorCritic, LOOK_LEVEL_INDEX, PITCH_INDEX, to_tensors'),
('        use_expert = rng.random(len(indices)) < beta\n        if policy is not None and not use_expert.all():',
'''        use_expert = rng.random(len(indices)) < beta
        if getattr(policy, "zero_level_mask", False):
            blocked = (lab == LOOK_LEVEL_INDEX) & (batch["vec"][:, PITCH_INDEX] == 0)
            lab[blocked] = -1
            use_expert &= ~blocked
        if policy is not None and not use_expert.all():'''),
('    data = {key: value[keep] for key, value in data.items()}\n    n = len(data["labels"])',
'''    if getattr(model, "zero_level_mask", False):
        keep &= ~((data["labels"] == LOOK_LEVEL_INDEX) & (data["vec"][:, PITCH_INDEX] == 0))
    data = {key: value[keep] for key, value in data.items()}
    n = len(data["labels"])'''),
('    logits, _ = model(obs)\n    loss = F.cross_entropy(logits, labels, weight=class_w)',
'''    logits, _ = model(obs)
    if getattr(model, "zero_level_mask", False):
        mask = model.policy_mask(obs)
        valid = mask.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        if not valid.any():
            return 0.0
        logits, labels = logits[valid], labels[valid]
    loss = F.cross_entropy(logits, labels, weight=class_w)'''),
])

