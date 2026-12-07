import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import psutil

from mc_rl.expert import ANIMALS, MEAT_DROPS, Expert, target_angles, wrap
from mc_rl.features import snapshot
from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.privileged import GRID_CELLS, grid_index
from mc_rl.render import render_all_replays, save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS


ROOT = Path(__file__).resolve().parent
STATE = ("x", "y", "z", "yaw", "pitch", "life", "food", "saturation", "air", "dy", "dist", "stuck",
         "sky", "sealed", "hand", "log", "planks", "stick", "crafting_table", "wooden_sword",
         "wooden_pickaxe", "meat", "dirt", "cobblestone", "table_near")
GOALS = {"wood": {"log3"}, "craft": {"placed"}, "tools": {"pickaxe", "wield"}, "hunt": {"meat1"},
         "eat": {"ate"}, "shelter": {"sealed", "stay"}, "nightfall": {"log3", "table", "shelter"},
         "survive_day": {"log1", "table", "shelter"}}


class WatchedExpert(Expert):
    def act(self, state, priv, mem, tracker):
        self.events = []
        return super().act(state, priv, mem, tracker)

    def _turn_towards(self, state, yaw_target):
        macro = super()._turn_towards(state, yaw_target)
        self.events.append(["align", round(yaw_target, 2), round(wrap(yaw_target - state["yaw"]), 2), macro])
        return macro

    def _hazard_ahead(self, state, priv):
        result = super()._hazard_ahead(state, priv)
        self.events.append(["hazard", result, self.hazard_turns, self.hazard_cooldown])
        return result

    def _go(self, state, priv=None):
        result = super()._go(state, priv)
        self.events.append(["go", state["stuck"], result])
        return result

    def wander(self, state, priv=None):
        self.events.append(["wander"])
        return super().wander(state, priv)

    def hunt(self, state, priv):
        entities = (priv or {}).get("entities") or []
        choices = [a for a in entities if a["name"] in MEAT_DROPS] or [a for a in entities if a["name"] in ANIMALS]
        candidates = sorted(choices, key=lambda a: math.hypot(a["dx"], a["dz"]))[:3]
        self.events.append(["hunt", candidates])
        return super().hunt(state, priv)


def used_resources(proc):
    ram, cpu = 0, 0.0
    for child in [proc, *proc.children(recursive=True)]:
        try:
            ram += child.memory_info().rss
            stamp = child.cpu_times()
            cpu += stamp.user + stamp.system
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    return ram, cpu


def trace_attempt(env, folder, task, seed, limit, policy=None, save_data=False, prefix=()):
    if seed in EVAL_SEEDS:
        raise ValueError("Official seed forbidden in P2")
    folder.mkdir(parents=True)
    started = monotonic()
    env.record = True
    observation = env.reset(task, seed)
    player = psutil.Process()
    ram, start_cpu = used_resources(player)
    peak, last_cpu = ram, start_cpu
    calls = []
    original_step = env.base.step

    def tapped(action):
        raw, reward, done, info = original_step(action)
        next_state = snapshot(raw)
        camera = action.get("camera", (0, 0))
        calls.append({"camera": [float(camera[0]), float(camera[1])],
                      "keys": {k: action[k] for k in ("forward", "back", "left", "right", "jump", "sprint", "sneak",
                                                        "attack", "use", "equip", "craft", "nearbyCraft", "place")
                               if k in action and action[k] not in (0, "none")},
                      "position": [next_state[k] for k in ("x", "y", "z")], "yaw": next_state["yaw"],
                      "pitch": next_state["pitch"], "ticks": int(info.get("survival_steps", 0))})
        return raw, reward, done, info

    env.base.step = tapped
    dataset = {key: [] for key in ("vec", "pov", "mask", "labels", "groups")}
    counts = Counter()
    longest_turns = turns = invalid = 0
    goal_met = done = False
    tail = []
    with (folder / "trace.jsonl").open("w", encoding="utf-8") as log:
        try:
            for decision in range(1, limit + 1):
                prior = {key: env.state.get(key) for key in STATE}
                ray = (env.priv or {}).get("ray")
                if decision <= len(prefix):
                    selected, events, internal = prefix[decision - 1], [["recorded_route"]], {}
                elif policy is None:
                    selected = env.expert.act(env.state, env.priv, env.mem, env.tracker)
                    events = env.expert.events
                    internal = {"turn_dir": env.expert.turn_dir, "wander_steps": env.expert.wander_steps,
                                "committed": env.expert.committed, "target": env.expert.target,
                                "shaft_anchor": env.expert.shaft_anchor,
                                "water_escape": getattr(env.expert, "water_escape", False),
                                "dry_steps": getattr(env.expert, "dry_steps", 0),
                                "hunt_detour_steps": getattr(env.expert, "hunt_detour_steps", 0)}
                else:
                    selected = policy(observation)
                    internal, events = {}, []
                grid = (env.priv or {}).get("grid")
                column = ([int(grid[grid_index(0, y, 0)]) for y in (-1, 0, 1)]
                          if grid is not None and len(grid) == GRID_CELLS else None)
                index = MACRO_INDEX[selected]
                if save_data and observation["mask"][index]:
                    for key in ("vec", "pov", "mask"):
                        dataset[key].append(observation[key].copy())
                    dataset["labels"].append(index)
                    dataset["groups"].append(seed)
                calls.clear()
                observation, reward, done, info = env.step(index)
                executed = info["macro"]
                invalid += selected != executed
                counts[executed] += 1
                turns = turns + 1 if executed.startswith("turn_") else 0
                longest_turns = max(longest_turns, turns)
                if info["newly"] or selected != executed:
                    tail.append([decision, info["ticks"], selected, executed, info["newly"]])
                log.write(json.dumps({"decision": decision, "tick": info["ticks"], "before": prior, "ray": ray,
                                      "internals": internal, "water_column": column, "events": events, "selected": selected, "executed": executed,
                                      "emitted": calls, "after": {key: env.state.get(key) for key in STATE},
                                      "newly": info["newly"]}, ensure_ascii=False, default=lambda x: x.item()) + "\n")
                log.flush()
                if decision % 8 == 0:
                    ram, last_cpu = used_resources(player)
                    peak = max(peak, ram)
                goal_met = GOALS[task] <= set(env.tracker.done)
                if done or (goal_met and task not in ("survive_day", "nightfall")):
                    break
        finally:
            env.base.step = original_step
    result = env.episode_summary(env.state["alive"] < 0.5)
    elapsed = monotonic() - started
    result.update(role="teacher" if policy is None else "bc", cap=limit, goal_met=goal_met,
                  ended=done, scripted_prefix_steps=len(prefix), invalid=invalid, longest_turn_streak=longest_turns, actions=dict(counts),
                  wall_s=round(elapsed, 2), decisions_per_s=round(result["decisions"] / elapsed, 3),
                  peak_tree_rss_mib=round(peak/2**20, 1), observed_cpu_core_seconds=round(max(0, last_cpu-start_cpu), 2),
                  event_steps=tail)
    if save_data and dataset["labels"]:
        np.savez_compressed(folder / "demo.npz", **{key: np.stack(value) for key, value in dataset.items()})
    save_replay(folder, "trajectory", {"frames": np.stack(env.frames), "trace": env.trace, "seed": seed,
                                       "episode": result})
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: x.item()) + "\n",
                                      encoding="utf-8")
    render_all_replays(folder)
    print("ATTEMPT", folder.name, json.dumps({key: result[key] for key in
           ("task", "seed", "goal_met", "decisions", "score", "milestones", "died", "death_cause", "wall_s",
            "decisions_per_s", "peak_tree_rss_mib", "observed_cpu_core_seconds", "longest_turn_streak")}),
          flush=True)
    return result


def execute_round(mode, jobs, prefix=()):
    os.environ.setdefault("LP_NUM_THREADS", "2")
    started = monotonic()
    folder = ROOT / mode
    folder.mkdir()
    env = TaskEnv(make_base_factory("minerl", resolution=(64, 64)), record=True, record_every=2,
                  expert=WatchedExpert(seed=1000), action_repeat=8, pov_size=64)
    results = []
    try:
        for task, seed, limit, save_data in jobs:
            if monotonic() - started > 880:
                break
            results.append(trace_attempt(env, folder / f"{task}-{seed}", task, seed, limit, save_data=save_data, prefix=prefix))
    finally:
        env.close()
        (folder / "summary.json").write_text(json.dumps({"runtime_s": round(monotonic() - started, 1),
                                                        "attempts": results}, ensure_ascii=False, indent=2)
                                             + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode")
    mode = cli.parse_args().mode
    if mode == "v0-focus":
        execute_round(mode, [("hunt", 1001, 165, False), ("hunt", 1002, 120, False),
                             ("hunt", 1103, 135, False)])
    if mode in ("water-route", "v1-water-route"):
        file = Path("runs/stage2-route3-reviewed-1796551697216/minerl/demo_1001/demo.npz")
        with np.load(file) as data:
            prefix = tuple(MACROS[int(index)] for index in data["labels"][:80])
        execute_round(mode, [("survive_day", 1001, 128, False)], prefix=prefix)
    if mode == "v1-focus":
        execute_round(mode, [("hunt", 1001, 165, False), ("hunt", 1002, 120, False),
                             ("hunt", 1103, 135, False)])
    if mode == "teacher-val-extra":
        execute_round(mode, [("wood", 1281, 75, True), ("craft", 1281, 95, True),
                             ("tools", 1281, 105, True)])
    if mode == "teacher-eat-recheck":
        execute_round(mode, [("eat", 1203, 215, True)])
    if mode in ("teacher-train", "teacher-val"):
        seeds = [1202, 1203, 1204] if mode == "teacher-train" else [1221, 1241, 1261]
        caps = {"wood": 80, "craft": 90, "tools": 110, "hunt": 150, "eat": 190, "shelter": 95,
                "nightfall": 230, "survive_day": 240}
        execute_round(mode, [(task, seeds[0 if i < 3 else 1 if i < 5 else 2], cap, True)
                             for i, (task, cap) in enumerate(caps.items())])
    if mode == "v0-replay":
        execute_round(mode, [("survive_day", 1001, 144, False)])

