from pathlib import Path

root=Path.cwd()
path=root/"mc_rl/ppo.py"
backup=Path(__file__).resolve().parent/"pre-p33-ppo.py"
src=path.read_text(encoding="utf-8")
if backup.exists():
    raise RuntimeError("P3.3 source backup already exists")
backup.write_text(src,encoding="utf-8")
def ch(old,new):
    global src
    if src.count(old)!=1:
        raise ValueError(old)
    src=src.replace(old,new,1)
ch("    bc_min=0.0,","    bc_min=0.0,\n    replay_bc_coef=0.0,\n    replay_batch=16,")
ch('def ppo_update(model, optimizer, data, cfg, bc_coef, device, value_only=False):', '''class ReplayBC:
    """Masked supervised batches, balanced by the original task condition."""

    def __init__(self, data, model, device, batch_size, seed=0):
        from mc_rl.features import task_of_vectors

        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("Replay BC requires a positive batch size")
        self.rng = np.random.default_rng(seed)
        self.device = device
        self.observations = {key: data[key] for key in ("vec", "pov", "mask")}
        self.labels = np.asarray(data["labels"], dtype=np.int64)
        available = np.zeros(len(self.labels), dtype=bool)
        with torch.no_grad():
            for start in range(0, len(self.labels), 128):
                sl = slice(start, start + 128)
                vec = torch.as_tensor(data["vec"][sl], device=device)
                mask = torch.as_tensor(data["mask"][sl], device=device, dtype=torch.bool)
                mask = model.policy_mask({"vec": vec, "mask": mask}).cpu().numpy()
                y = self.labels[sl]
                safe = y.clip(0, model.num_actions - 1)
                available[sl] = (y >= 0) & (y < model.num_actions) & mask[np.arange(len(y)), safe]
        tasks = task_of_vectors(data["vec"])
        self.groups = [np.flatnonzero(available & (tasks == task)) for task in np.unique(tasks[available])]
        if not self.groups:
            raise ValueError("Replay BC dataset contains no legal teacher labels")

    def loss(self, model):
        order = self.rng.permutation(len(self.groups))
        ids = [self.rng.choice(self.groups[t]) for t in np.resize(order, self.batch_size)]
        obs = to_tensors({key: value[ids] for key, value in self.observations.items()}, self.device)
        labels = torch.as_tensor(self.labels[ids], device=self.device)
        logits, _ = model(obs)
        loss = F.cross_entropy(logits, labels)
        accuracy = (logits.detach().argmax(dim=-1) == labels).float().mean().item()
        return loss, accuracy


def ppo_update(model, optimizer, data, cfg, bc_coef, device, value_only=False, replay=None):''')
ch('    stats = defaultdict(list)\n    for _ in range(cfg["epochs"]):','''    stats = defaultdict(list)
    replay_coef = cfg.get("replay_bc_coef", 0.0)
    if replay_coef > 0 and replay is None and not value_only:
        raise ValueError("Positive replay BC requires an explicit imitation dataset")
    for _ in range(cfg["epochs"]):''')
ch("                loss.backward()\n            grad_norm",'''                if replay_coef > 0:
                    replay_loss, replay_accuracy = replay.loss(model)
                    loss = loss + replay_coef * replay_loss
                    stats["replay_bc_loss"].append(replay_loss.detach().item())
                    stats["replay_bc_acc"].append(replay_accuracy)
                loss.backward()
            grad_norm''')
ch('def train_ppo(vec, cfg, run_dir, init=None, device="cuda", log_fn=print):','''def train_ppo(vec, cfg, run_dir, init=None, device="cuda", log_fn=print,
              replay_data=None, should_stop=None):''')
ch('    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)', '''    replay = None
    if cfg["replay_bc_coef"] > 0:
        if replay_data is None:
            raise ValueError("Replay BC requires an explicit imitation dataset")
        replay = ReplayBC(replay_data, model, device, cfg["replay_batch"], cfg["seed"] + 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)''')
ch('        stats = ppo_update(model, optimizer, data, cfg, bc_coef, device, value_only=warm)','''        stats = ppo_update(model, optimizer, data, cfg, bc_coef, device, value_only=warm, replay=replay)
        stats["adv_quantiles"] = np.quantile(data["adv"], [0.05, 0.5, 0.95]).tolist()
        stats["adv_std"] = float(data["adv"].std())
        stats["ret_quantiles"] = np.quantile(data["ret"], [0.05, 0.5, 0.95]).tolist()''')
ch('        logger.metric(row)\n    save_checkpoint','''        logger.metric(row)
        if should_stop is not None and should_stop(row, model):
            break
    save_checkpoint''')
path.write_text(src,encoding="utf-8")

