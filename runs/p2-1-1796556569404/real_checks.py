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
         "wooden_pickaxe", "meat", "dirt", "cobblestone", "table_near", "table_offset")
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


def trace_attempt(env, folder, task, seed, limit, policy=None, save_data=False, prefix=(), table_drill=False):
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
                      "pitch": next_state["pitch"], "ticks": int(info.get("survival_steps", 0)),
                      "food": next_state["food"], "saturation": next_state["saturation"],
                      "native_food_fields": dict(native_stats), "table_drops": list(table_drops)})
        return raw, reward, done, info

    native = env.base.env
    native_process = getattr(native, "_process_observation", None)
    native_stats = {}
    table_drops = []

    def observe_food(actor_name, pov, info):
        fields = json.loads(info) if isinstance(info, (str, bytes, bytearray)) else info
        native_stats.clear()
        table_drops.clear()
        if isinstance(fields, dict):
            table_drops.extend([e.get(key) for key in ("x","y","z")]
                               for e in (fields.get("priv_entities") or [])
                               if str(e.get("type", "")).split(":")[-1] == "crafting_table")
            native_stats.update({k: v for k, v in fields.items() if isinstance(v, (int, float, bool))
                                 and any(token in k.lower() for token in ("food", "satur", "exhaust"))})
        return native_process(actor_name, pov, info)

    if native_process is not None:
        native._process_observation = observe_food
    env.base.step = tapped
    dataset = {key: [] for key in ("vec", "pov", "mask", "labels", "groups")}
    counts = Counter()
    longest_turns = turns = invalid = 0
    goal_met = done = False
    tail = []
    intentional_table_chops = 0
    intentional_table_moves = 0
    repicked_table = False
    with (folder / "trace.jsonl").open("w", encoding="utf-8") as log:
        try:
            for decision in range(1, limit + 1):
                prior = {key: env.state.get(key) for key in STATE}
                ray = (env.priv or {}).get("ray")
                if decision <= len(prefix):
                    selected, events, internal = prefix[decision - 1], [["recorded_route"]], {}
                elif (table_drill and env.tracker.events.get("table_placed") and prior["crafting_table"] == 0
                      and not repicked_table and
                      (intentional_table_chops < 2 or intentional_table_moves < 5)):
                    if table_drops and intentional_table_moves < 5:
                        dx, dz = table_drops[0][0] - prior["x"], table_drops[0][2] - prior["z"]
                        yaw = math.degrees(math.atan2(-dx, dz))
                        selected = env.expert._turn_towards(prior, yaw) or "forward"
                        events, internal = [["intentional_table_pickup", table_drops[0]]], {}
                        intentional_table_moves += 1
                    elif intentional_table_chops < 2:
                        selected, events, internal = "chop", [["intentional_table_removal"]], {}
                        intentional_table_chops += 1
                    else:
                        selected, events, internal = "forward", [["intentional_table_pickup_without_entity"]], {}
                        intentional_table_moves += 1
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
                    internal, events = {}, getattr(policy, "last", [])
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
                if (intentional_table_chops and not repicked_table and prior["crafting_table"] == 0
                        and env.state["crafting_table"] > 0):
                    repicked_table = True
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
            if native_process is not None:
                native._process_observation = native_process
    result = env.episode_summary(env.state["alive"] < 0.5)
    elapsed = monotonic() - started
    result.update(role="teacher" if policy is None else "bc", cap=limit, goal_met=goal_met,
                  ended=done, scripted_prefix_steps=len(prefix), intentional_table_chops=intentional_table_chops,
                  intentional_table_moves=intentional_table_moves, repicked_table=repicked_table, invalid=invalid, longest_turn_streak=longest_turns, actions=dict(counts),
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


def execute_round(mode, jobs, prefix=(), table_drill_seed=None):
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
            results.append(trace_attempt(env, folder / f"{task}-{seed}", task, seed, limit, save_data=save_data, prefix=prefix,
                                         table_drill=seed == table_drill_seed))
    finally:
        env.close()
        (folder / "summary.json").write_text(json.dumps({"runtime_s": round(monotonic() - started, 1),
                                                        "attempts": results}, ensure_ascii=False, indent=2)
                                             + "\n", encoding="utf-8")
    return results



def real_paired():
    import torch
    from mc_rl.models import load_checkpoint, to_tensors

    torch.set_num_threads(1)
    prior = ROOT.parent / "p2-1796552777103"
    weights = {"v1": prior / "bc/bc.pt", "candidate": ROOT / "bc_balanced_candidate.pt"}
    models = {name: load_checkpoint(path)[0].eval() for name, path in weights.items()}
    folder = ROOT / "bc-paired"
    folder.mkdir()
    env = TaskEnv(make_base_factory("minerl", privileged=False), action_repeat=8, record=True, record_every=2)
    results = {}
    started = monotonic()

    def wrap_policy(model):
        @torch.no_grad()
        def choose(obs):
            batch = to_tensors({k: obs[k][None] for k in ("vec","pov","mask")}, "cpu")
            logits, _ = model(batch)
            probs = logits.softmax(-1)[0]
            first = probs.topk(3).indices.tolist()
            choose.last = [["network", [[MACROS[i],float(probs[i]),float(logits[0,i])] for i in first],
                            int(batch["mask"].sum())]]
            return MACROS[int(logits.argmax(-1)[0])]
        return choose

    try:
        for task, seed, limit in (("wood",1502,82), ("craft",1502,92), ("shelter",1503,75)):
            roles = ("candidate","v1") if task == "craft" else ("v1","candidate")
            for role in roles:
                name = f"{role}-{task}-{seed}"
                results[name] = trace_attempt(env, folder/name, task, seed, limit,
                                              policy=wrap_policy(models[role]))
    finally:
        env.close()
        (folder/"summary.json").write_text(json.dumps({"runtime_s":round(monotonic()-started,2),
                                                       "attempts":results},indent=2)+"\n",encoding="utf-8")


def table_replay():
    history = ROOT.parent/"p2-1796552777103"/"teacher-val/eat-1241/trace.jsonl"
    rows = [json.loads(line) for line in history.read_text().splitlines()]
    requested = tuple(row["selected"] for row in rows[:48])
    return execute_round("tools-replay", [("tools",1241,95,False)], prefix=requested)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode",choices=("teacher-base","tools-replay","teacher-eat","bc-paired","tools-live","eat-followup","table-live-retest"))
    mode = cli.parse_args().mode
    if mode == "teacher-base":
        execute_round(mode,[("wood",1402,90,True),("craft",1404,95,True),
                            ("shelter",1403,85,True),("shelter",1261,120,False)])
    if mode == "tools-replay":
        table_replay()
    if mode == "teacher-eat":
        execute_round(mode,[("eat",1203,245,False),("hunt",1405,130,False)])
    if mode == "bc-paired":
        real_paired()

    if mode == "tools-live":
        execute_round(mode,[("tools",1202,110,False),("eat",1241,115,False),("tools",1411,110,False)],
                      table_drill_seed=1202)

    if mode == "eat-followup":
        execute_round(mode, [("eat",1203,480,False)])

    if mode == "table-live-retest":
        execute_round(mode, [("tools",1202,95,False)], table_drill_seed=1202)
