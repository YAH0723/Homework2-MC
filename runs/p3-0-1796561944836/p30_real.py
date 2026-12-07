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
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, GRID_MIN, GRID_MAX, grid_index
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



def open_sprint(expert, state, priv):
    """Diagnostic movement on the native map before hunger; these actions never become BC labels."""
    grid=(priv or {}).get("grid")
    if grid is None or len(grid)!=GRID_CELLS:
        return expert.sprint_jump(state,priv)
    air=BLOCK_CODES["air"]
    solid={BLOCK_CODES[name] for name in ("dirt","stone","sand","log")}
    x,z=state["x"],state["z"]
    if abs(state["pitch"])>20:
        return "look_level"
    yaw=state["yaw"]
    choices=[]
    for delta in (0,-30,30,-60,60,-90,90,-120,120,-150,150,180):
        a=math.radians(yaw+delta)
        length=0
        for radius in (1,2,3,4,5,6,7):
            dx=math.floor(x-math.sin(a)*radius)-math.floor(x)
            dz=math.floor(z+math.cos(a)*radius)-math.floor(z)
            if not (GRID_MIN[0]<=dx<=GRID_MAX[0] and GRID_MIN[2]<=dz<=GRID_MAX[2]):
                break
            found=any(grid[grid_index(dx,dy-1,dz)] in solid and grid[grid_index(dx,dy,dz)]==air
                      and grid[grid_index(dx,dy+1,dz)]==air for dy in (0,1,-1))
            if not found:
                break
            length+=1
        favor=length-.006*abs(delta)
        if delta==0 and state["stuck"]>=2:
            favor-=4
        choices.append((favor,delta,length))
    _,delta,length=max(choices)
    if length==0:
        return expert._go(state,priv)
    return expert._turn_towards(state,yaw+delta) or "sprint_jump"


def trace_attempt(env, folder, task, seed, limit, policy=None, save_data=False, prefix=(), table_drill=False, deadline=None, assist_hunger=False):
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
    label_ids = []
    food_wait = 0
    with (folder / "trace.jsonl").open("w", encoding="utf-8") as log:
        try:
            for decision in range(1, limit + 1):
                prior = {key: env.state.get(key) for key in STATE}
                ray = (env.priv or {}).get("ray")
                food_wait = food_wait + 1 if task == "eat" and prior["meat"]>=1 and prior["food"]>=20 else 0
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
                elif assist_hunger and food_wait >= 16 and prior["air"]>=299:
                    selected = open_sprint(env.expert, prior, env.priv)
                    events, internal = [["scripted_hunger_route"]], {}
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
                source = ("student" if policy is not None else "rule_teacher")
                if events and events[0][0] in ("recorded_route", "intentional_table_removal",
                                               "intentional_table_pickup", "intentional_table_pickup_without_entity", "scripted_hunger_route"):
                    source = "scripted_state_setup"
                saved = bool(save_data and source == "rule_teacher" and observation["mask"][index])
                if saved:
                    for key in ("vec", "pov", "mask"):
                        dataset[key].append(observation[key].copy())
                    dataset["labels"].append(index)
                    dataset["groups"].append(seed)
                    label_ids.append(decision)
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
                                      "source": source, "label_row": len(label_ids)-1 if saved else None, "emitted": calls, "after": {key: env.state.get(key) for key in STATE},
                                      "newly": info["newly"]}, ensure_ascii=False, default=lambda x: x.item()) + "\n")
                log.flush()
                if decision % 8 == 0:
                    ram, last_cpu = used_resources(player)
                    peak = max(peak, ram)
                goal_met = GOALS[task] <= set(env.tracker.done)
                if (deadline is not None and monotonic() >= deadline) or done or (
                        goal_met and task not in ("survive_day", "nightfall")):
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
                  event_steps=tail, saved_teacher_labels=len(label_ids))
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


def execute_round(mode, jobs, prefix=(), table_drill_seed=None, assist_hunger=False):
    os.environ.setdefault("LP_NUM_THREADS", "2")
    started = monotonic()
    folder = ROOT / mode
    folder.mkdir()
    env = TaskEnv(make_base_factory("minerl", resolution=(64, 64)), record=True, record_every=2,
                  expert=WatchedExpert(seed=1000), action_repeat=8, pov_size=64)
    results = []
    try:
        for task, seed, limit, save_data in jobs:
            if monotonic() - started > 910:
                break
            results.append(trace_attempt(env, folder / f"{task}-{seed}", task, seed, limit, save_data=save_data, prefix=prefix,
                                         table_drill=seed == table_drill_seed, deadline=started+950,
                                         assist_hunger=assist_hunger))
    finally:
        env.close()
        (folder / "summary.json").write_text(json.dumps({"runtime_s": round(monotonic() - started, 1),
                                                        "attempts": results}, ensure_ascii=False, indent=2)
                                             + "\n", encoding="utf-8")
    return results




def run_student(mode, weights, manifest):
    import torch
    from mc_rl.models import load_checkpoint, to_tensors
    torch.set_num_threads(1)
    models = {role:load_checkpoint(path)[0].eval() for role,path in weights.items()}
    started = monotonic()
    dst=ROOT/mode
    dst.mkdir()
    env=TaskEnv(make_base_factory("minerl",privileged=False), action_repeat=8, record=True, record_every=3)
    results={}
    def policy(model):
        @torch.no_grad()
        def choose(obs):
            inp=to_tensors({k:obs[k][None] for k in ("vec","pov","mask")},"cpu")
            logits,_=model(inp)
            probs=logits[0].softmax(0)
            indices=probs.topk(3).indices.tolist()
            choose.last=[["network",[[MACROS[j],float(probs[j]),float(logits[0,j])] for j in indices],
                         int(inp["mask"].sum())]]
            return MACROS[int(logits[0].argmax())]
        return choose
    try:
        for job_i,(task,seed,cap) in enumerate(manifest):
            order=list(models) if job_i%2==0 else list(reversed(models))
            for role in order:
                if monotonic()-started>950:
                    return
                tag=f"{role}-{task}-{seed}"
                results[tag]=trace_attempt(env,dst/tag,task,seed,cap,policy=policy(models[role]), deadline=started+1010)
    finally:
        env.close()
        (dst/"summary.json").write_text(json.dumps(dict(runtime_s=round(monotonic()-started,1), attempts=results),indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("phase", choices=("train-a","train-extra","dev-a","dev-extra","student-locked","mixed-compare"))
    cli.add_argument("--weights",type=Path)
    args=cli.parse_args()
    if args.phase=="train-a":
        execute_round(args.phase,[("eat",1203,410,True),("wood",1801,95,True),("craft",1802,105,True),
                                  ("shelter",1261,145,True),("tools",1411,105,True),("tools",1202,110,True)],
                      table_drill_seed=1202)
    if args.phase=="train-extra":
        execute_round(args.phase,[("eat",1203,435,True),("eat",1805,310,True),("hunt",1806,115,True),
                                  ("shelter",1803,88,True)], assist_hunger=True)
    if args.phase=="dev-a":
        execute_round(args.phase,[("wood",1811,95,True),("craft",1812,108,True),
                                  ("tools",1813,108,True),("shelter",1814,85,True),
                                  ("hunt",1815,145,True),("eat",1816,320,True)])
    if args.phase=="dev-extra":
        execute_round(args.phase,[("wood",1817,100,True),("tools",1818,110,True),("shelter",1819,100,True)])
    if args.phase=="student-locked":
        weights=json.loads(args.weights.read_text())["locked_weights"]
        run_student(args.phase,weights,[("wood",1821,75),("craft",1822,95),("shelter",1823,70),
                                       ("wood",1824,75),("shelter",1825,70),("hunt",1826,110)])
    if args.phase=="mixed-compare":
        weights=json.loads(args.weights.read_text())["mixed_weights"]
        run_student(args.phase,weights,[("wood",1831,75),("craft",1832,95),("shelter",1833,70)])

