from pathlib import Path
import json
from time import monotonic

import torch

from mc_rl.macros import MACROS
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.task_env import TaskEnv, make_base_factory
from p2_trials import trace_attempt

ROOT = Path(__file__).resolve().parent
V0 = Path("runs/stage2-route3-reviewed-1796551697216/minerl/bc/bc.pt")


def main():
    torch.set_num_threads(1)
    models = {key: load_checkpoint(path)[0].eval()
              for key, path in (("v0", V0), ("v1", ROOT / "bc/bc.pt"))}
    jobs = [("wood", 1303, 82), ("craft", 1304, 90), ("shelter", 1303, 76)]
    folder = ROOT / "bc-real-eval"
    folder.mkdir()
    env = TaskEnv(make_base_factory("minerl", privileged=False), record=True, record_every=2, action_repeat=8)

    def policy(model):
        @torch.no_grad()
        def choose(observation):
            batch = to_tensors({name: observation[name][None] for name in ("vec", "pov", "mask")}, "cpu")
            action, _, _ = model.act(batch, deterministic=True)
            return MACROS[int(action.item())]
        return choose

    started = monotonic()
    results = {}
    try:
        for i, (task, seed, limit) in enumerate(jobs):
            order = ("v0", "v1") if i % 2 == 0 else ("v1", "v0")
            for key in order:
                name = f"{key}-{task}-{seed}"
                results[name] = trace_attempt(env, folder / name, task, seed, limit,
                                              policy=policy(models[key]))
    finally:
        env.close()
        (folder / "summary.json").write_text(json.dumps({"runtime_s": round(monotonic() - started, 1),
                                                        "attempts": results}, ensure_ascii=False, indent=2)
                                             + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

