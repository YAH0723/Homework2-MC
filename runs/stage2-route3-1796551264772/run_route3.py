import argparse
import importlib.util
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil
import torch

from mc_rl.features import VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, vector_size
from mc_rl.imitation import collect, load_demos, run_dagger, summarize_episodes, train_bc
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint
from mc_rl.ppo import compute_gae, ppo_loss, train_ppo
from mc_rl.render import render_all_replays, render_dashboard, save_replay
from mc_rl.vec_env import SubprocVecEnv
from mc_rl.tasks import get_task
from survive_day.constants import EVAL_SEEDS
from survive_day.eval import AgentEnvView
from survive_day.survive_specs import SurviveDayEnvSpec


class MeasuredVec(SubprocVecEnv):
    def __init__(self, kind):
        self.actions = []
        self.trace = []
        self.frames = []
        self.capture = False
        super().__init__(1, {"kind": kind, "expert": True, "pov_size": 64, "action_repeat": 8})

    def step_one(self, index, action, next_task, next_seed, next_record=False):
        self.actions.append(int(action))
        return super().step_one(index, action, next_task, next_seed, next_record)

    def poll(self, waiting, timeout=None):
        ready = super().poll(waiting, timeout)
        if self.capture:
            for _, (obs, reward, done, info, _) in ready:
                obs = info.get("final_obs", obs)
                vector = obs["vec"]
                row = {name: float(vector[i] * scale) for i, (name, scale) in enumerate(VECTOR_NAMES)}
                for i, item in enumerate(VECTOR_INVENTORY_ITEMS, start=len(VECTOR_NAMES) + 2):
                    row[item] = round(float(np.expm1(vector[i] * 3)))
                row.update(macro=info.get("macro", MACROS[self.actions[-1]]), ticks=info.get("ticks", 0),
                           newly=info.get("newly", []), reward=reward, done=done, crash=bool(info.get("crash")))
                self.trace.append(row)
                self.frames.append(obs["pov"].copy())
        return ready


def verify_math():
    adv, returns = compute_gae([2.8, 1], [0.5, 0.5], [1, 1], 99, 0.9, 0.95)
    np.testing.assert_allclose(adv, [2.3, 0.5], atol=1e-6)
    np.testing.assert_allclose(returns, [2.8, 1.0], atol=1e-6)
    logits = torch.tensor([[0., 1., 100.]] * 4, requires_grad=True)
    mask = torch.tensor([[True, True, False]] * 4)
    labels = torch.tensor([0, 2, -1, 25])
    actions = torch.ones(4, dtype=torch.long)
    current = torch.distributions.Categorical(logits=logits.detach().masked_fill(~mask, -1e8)).log_prob(actions)
    args = (logits, torch.zeros(4), mask, actions, current, torch.zeros(4), torch.zeros(4), labels, .2, .5, .01)
    base, _ = ppo_loss(*args, 0.)
    mixed, stats = ppo_loss(*args, .5)
    assert stats["bc_valid_frac"] == 0.25
    expected_ce = torch.nn.functional.softplus(torch.tensor(1.))
    torch.testing.assert_close(mixed - base, .5 * expected_ce)
    grad, = torch.autograd.grad(mixed - base, logits)
    assert torch.isfinite(grad).all()
    assert grad[0, :2].abs().sum() > 0 and grad[0, 2] == 0 and torch.count_nonzero(grad[1:]) == 0


def valid_rows(data):
    labels = data["labels"]
    assert ((labels >= 0) & (labels < NUM_MACROS)).all()
    assert data["mask"][np.arange(len(labels)), labels].all()
    assert data["pov"].shape[1:] == (64, 64, 3) and np.isfinite(data["vec"]).all()
    return { "train": int(np.count_nonzero(data["groups"] % 20 != 1)),
             "held_out": int(np.count_nonzero(data["groups"] % 20 == 1)) }


def snapshot_model(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def actor_delta(before, model):
    for value in model.state_dict().values():
        assert torch.isfinite(value).all()
    return float(torch.linalg.vector_norm(model.pi.weight.detach() - before["pi.weight"]))


def verify_submission(run, checkpoint, seed):
    staging = run / "submission_check"
    (staging / "weights").mkdir(parents=True)
    shutil.copyfile("submission.py", staging / "submission.py")
    shutil.copyfile(checkpoint, staging / "weights" / "policy.pt")
    prior_cwd = Path.cwd()
    try:
        os.chdir(staging.parent)
        spec = importlib.util.spec_from_file_location("route3_submission", staging / "submission.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source, _ = load_checkpoint(checkpoint)
        assert all(torch.equal(val, module.agent.model.state_dict()[key]) for key, val in source.state_dict().items())
        space = SurviveDayEnvSpec(seed).action_space
        prior_memory = None
        for repeat in (1, 8):
            mock = MockSurviveEnv(seed, action_repeat=repeat, privileged=False, max_episode_steps=1000)
            restricted = AgentEnvView(SimpleNamespace(action_space=space, action_repeat=repeat))
            try:
                obs = mock.reset()
                for _ in range(16):
                    action = module.agent(obs, restricted)
                    assert space.contains(action), action
                    obs, _, done, _ = mock.step(action)
                    assert not done
                assert module.agent.mem is not prior_memory and module.agent.pov_size == 64
                prior_memory = module.agent.mem
            finally:
                mock.close()
    finally:
        os.chdir(prior_cwd)


def run_experiment(kind, root):
    torch.manual_seed(23)
    torch.set_num_threads(1)
    verify_math()
    train_seed, validation_seed = 1002, 1001
    assert not ({train_seed, validation_seed} & set(EVAL_SEEDS))
    task = "survive_day"
    demo_steps = 128 if kind == "minerl" else 112
    dagger_steps = 64
    ppo_steps = 128
    run = (root / kind).resolve()
    run.mkdir()
    os.environ.setdefault("LP_NUM_THREADS", "2")
    result = {"kind": kind, "task": task, "seeds": [train_seed, validation_seed], "num_envs": 1,
              "pov_size": 64, "device": "cpu", "state": "running", "demo": {}}
    stage = {"name": "startup"}
    peak = {}
    stop = Event()
    parent = psutil.Process()
    started = perf_counter()

    def sample():
        while not stop.is_set():
            total = 0
            for proc in [parent, *parent.children(recursive=True)]:
                try:
                    total += proc.memory_info().rss
                except (psutil.NoSuchProcess, psutil.ZombieProcess):
                    pass
            name = stage["name"]
            peak[name] = max(total, peak.get(name, 0))
            stop.wait(.1)

    def publish():
        result["rss_peak_mib_by_stage"] = {k: round(v / 2**20, 2) for k, v in peak.copy().items()}
        result["elapsed_s"] = round(perf_counter() - started, 2)
        temporary = run / "result.tmp"
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(run / "result.json")

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    vec = MeasuredVec(kind)
    try:
        paths = []
        for seed in (train_seed, validation_seed):
            print(f"DEMO_BEGIN kind={kind} world_seed={seed} cap={demo_steps}", flush=True)
            stage["name"] = f"demo_{seed}"
            folder = run / stage["name"]
            path = folder / "demo.npz"
            paths.append(path)
            began = perf_counter()
            vec.capture = True
            vec.trace.clear()
            vec.frames.clear()
            data, episodes = collect(vec, None, demo_steps, [task], [seed], seed=seed,
                                     out_path=path, run_dir=folder, save_every=16, per_env_tasks=[task])
            vec.capture = False
            elapsed = perf_counter() - began
            assert len(data["labels"]) == demo_steps
            assert np.array_equal(vec.actions[-demo_steps:], data["labels"])
            milestones = sorted({key for step in vec.trace for key in step["newly"]})
            health = [round(step["life"], 2) for step in vec.trace]
            points = {milestone.key: milestone.points for milestone in get_task(task).milestones}
            attained = set()
            for step in vec.trace:
                attained.update(step["newly"])
                step["score"] = sum(points[key] for key in attained)
                if step["done"]:
                    attained.clear()
            episode = {"task": task, "survival_steps": max(step["ticks"] for step in vec.trace),
                       "success": any(ep["success"] for ep in episodes),
                       "score": max(step["score"] for step in vec.trace)}
            save_replay(folder, "teacher_sample_prefix", {"frames": np.stack(vec.frames), "trace": vec.trace,
                                                        "seed": seed, "episode": episode})
            render_all_replays(folder)
            report = {"samples": len(data["labels"]), "split": valid_rows(data), "seconds": round(elapsed, 2),
                      "decisions_per_s": round(demo_steps / elapsed, 3), "milestones": milestones,
                      "last_ticks": episode["survival_steps"], "min_life": min(health),
                      "last_food": round(vec.trace[-1]["food"], 2),
                      "crashes": sum(row["crash"] for row in vec.trace),
                      "actions": dict(Counter(row["macro"] for row in vec.trace)),
                      "episodes": summarize_episodes(episodes),
                      "death_causes": [row.get("death_cause") for row in episodes if row.get("died")]}
            result["demo"][str(seed)] = report
            print("DEMO_RESULT", seed, json.dumps(report, ensure_ascii=False), flush=True)
            publish()

        if kind == "minerl":
            reports = list(result["demo"].values())
            if (any(report["crashes"] or report["death_causes"] for report in reports)
                    or not any("log1" in report["milestones"] for report in reports)):
                result["state"] = "teacher_needs_review"
                publish()
                return

        data = load_demos(paths)
        assert valid_rows(data) == {"train": demo_steps, "held_out": demo_steps}
        model = ActorCritic(vector_size(), NUM_MACROS, arch="cnn", pov_size=64)
        gradient_calls = []
        def observe_gradient(gradient):
            assert torch.isfinite(gradient).all()
            gradient_calls.append(float(torch.linalg.vector_norm(gradient)))
        hook = model.pi.weight.register_hook(observe_gradient)

        stage["name"] = "bc"
        began = perf_counter()
        initial = snapshot_model(model)
        model, history = train_bc(data, model=model, epochs=3, device="cpu", seed=23)
        delta = actor_delta(initial, model)
        assert delta > 0 and gradient_calls and max(gradient_calls) > 0
        assert all(np.isfinite(row["loss"]) for row in history)
        bc_dir = run / "bc"
        bc_dir.mkdir()
        (bc_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        save_checkpoint(bc_dir / "bc.pt", model, {"stage": "bc"})
        result["bc"] = {"seconds": round(perf_counter() - began, 3), "actor_delta_l2": delta,
                        "actor_gradient_checks": len(gradient_calls), "history": history}
        publish()

        stage["name"] = "dagger"
        began = perf_counter()
        previous = snapshot_model(model)
        gradient_calls.clear()
        dagger_dir = run / "dagger"
        model, rounds = run_dagger(vec, model, 1, dagger_steps, [task], [train_seed], dagger_dir,
                                   device="cpu", epochs=3, beta0=.5, demo_paths=paths)
        new_data = load_demos([dagger_dir / "dagger_00.npz"])
        assert valid_rows(new_data) == {"train": dagger_steps, "held_out": 0}
        student_diff = int(np.count_nonzero(np.asarray(vec.actions[-dagger_steps:]) != new_data["labels"]))
        delta = actor_delta(previous, model)
        assert student_diff > 0 and delta > 0 and gradient_calls and np.isfinite(rounds[0]["bc"]["loss"])
        assert rounds[0]["samples"] == 2 * demo_steps + dagger_steps
        result["dagger"] = {"seconds": round(perf_counter() - began, 3), "decisions": dagger_steps,
                            "actor_delta_l2": delta, "actor_gradient_checks": len(gradient_calls),
                            "teacher_diff_from_action": student_diff, "history": rounds}
        render_all_replays(dagger_dir)
        publish()

        stage["name"] = "ppo"
        began = perf_counter()
        previous = snapshot_model(model)
        gradient_calls.clear()
        ppo_dir = run / "ppo"
        model = train_ppo(vec, {"tasks": task, "train_seeds": str(train_seed), "env_kind": kind, "num_envs": 1,
                               "pov_size": 64, "rollout_steps": 32, "epochs": 1, "minibatch": 32,
                               "bc_coef": .5, "critic_warmup": 1, "total_steps": ppo_steps, "max_episodes": 8,
                               "replay_every": 1, "save_every": 1, "seed": 23},
                          ppo_dir, init=model, device="cpu")
        metrics = [json.loads(line) for line in (ppo_dir / "metrics.jsonl").read_text().splitlines()]
        policy_rows = [row for row in metrics if not row["value_only"]]
        delta = actor_delta(previous, model)
        assert any(row["value_only"] for row in metrics)
        assert policy_rows and delta > 0 and gradient_calls and max(gradient_calls) > 0
        assert all(row["bc_valid_frac"] > 0 and row["bc_loss"] > 0 for row in policy_rows)
        assert all(np.isfinite(row[k]) for row in policy_rows for k in
                   ("pg_loss", "vf_loss", "bc_loss", "entropy", "approx_kl", "grad_norm"))
        hook.remove()
        final = metrics[-1]
        assert final["decision_steps"] <= ppo_steps and final["episodes"] <= 8
        result["ppo"] = {"seconds": round(perf_counter() - began, 3), "decision_steps": final["decision_steps"],
                         "episodes": final["episodes"], "ticks": final["ticks"], "warmup_updates": len(metrics)-len(policy_rows),
                         "updates_with_policy_and_bc": len(policy_rows), "actor_delta_l2": delta,
                         "actor_gradient_checks": len(gradient_calls),
                         "teacher_valid_min_frac": min(row["bc_valid_frac"] for row in policy_rows),
                         "bc_loss_range": [min(row["bc_loss"] for row in policy_rows), max(row["bc_loss"] for row in policy_rows)]}
        render_all_replays(ppo_dir)
        render_dashboard([str(ppo_dir)], str(ppo_dir / "dashboard.html"))
    finally:
        stage["name"] = "shutdown"
        vec.close()
        stop.set()
        monitor.join()
        publish()

    checkpoint = run / "ppo" / "last.pt"
    verify_submission(run, checkpoint, validation_seed)
    result["submission"] = {"checkpoint": str(checkpoint.relative_to(root)), "valid_actions": 32,
                            "repeat": [1, 8], "world_kind_for_action_test": "mock"}
    result["state"] = "passed"
    publish()
    print("ROUTE3_RESULT", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("mock", "minerl"))
    arguments = parser.parse_args()
    run_experiment(arguments.kind, Path(__file__).resolve().parent)

