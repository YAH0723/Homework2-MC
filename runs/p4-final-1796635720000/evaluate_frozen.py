"""Record passive evidence while the unmodified official evaluator runs."""
import argparse
import hashlib
import inspect
import json
from collections import Counter, deque
from importlib.metadata import version
from pathlib import Path
from sys import settrace
from time import monotonic
from traceback import format_exc

import numpy as np

import submission
from submission import agent
import survive_day.eval as official
from survive_day.constants import DAY_COMPLETION_STEPS, EVAL_SEEDS
from survive_day.scoring import completed_day, summarize
from mc_rl.agents import HIGH_LEVEL, TRAIN_REPEAT, PolicyAgent
from mc_rl.features import EpisodeMemory, pov_array, snapshot
from mc_rl.render import save_replay
from mc_rl.tasks import TaskTracker, classify_death, get_task

RUN = Path(__file__).resolve().parent
CHECKPOINT_SHA = "0a50dd42398f7e3c3c42f5e5c878729a6595eb32d9f12cc9a6bf9d12d015fd34"
USED_ITEMS = ("log", "planks", "stick", "crafting_table", "wooden_pickaxe", "wooden_sword",
              "meat", "dirt", "cobblestone", "sealed")
STATES = ("life", "food", "alive", "air", "x", "y", "z", "yaw", "pitch", "dy", "sun", "sky",
          "saturation", "hand", *USED_ITEMS)
ACTION_KEYS = ("forward", "back", "left", "right", "jump", "sprint", "sneak", "attack", "use",
               *HIGH_LEVEL)
SOURCE, FIRST_LINE = inspect.getsourcelines(official.run_episode)
OBSERVE_LINES = {FIRST_LINE + i for i, line in enumerate(SOURCE)
                 if line.strip() in {"while not done:", "env.close()"}}
assert len(OBSERVE_LINES) == 2

def plain(value):
    return json.loads(json.dumps(value, default=lambda x: x.item(), allow_nan=False))

def write(path, val):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(plain(val), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Episode:
    def __init__(self, folder, seed):
        self.seed = seed
        self.folder = folder
        folder.mkdir(parents=True)
        self.log = (folder / "low-level.jsonl").open("x", encoding="utf-8", buffering=32768)
        self.started = monotonic()
        self.end_history = deque(maxlen=8)
        self.memory = EpisodeMemory()
        self.tracker = TaskTracker(get_task("survive_day"))
        self.trace = []
        self.frames = []
        self.macro_counts = Counter()
        self.repeated_stationary = Counter()
        self.skill_events = []
        self.max_inventory = Counter()
        self.night_ticks = self.night_covered_ticks = 0
        self.last_tick = -1
        self.last_macro = None
        self.macro_start = None
        self.last_macro_start = 0
        self.turn_streak = self.longest_turn_streak = 0
        self.error = None
        self.exception = None
        self.native_error = None

    def add_frame(self, obs, s, macro, newly=()):
        self.frames.append(pov_array(obs, 64).copy())
        self.trace.append(dict(macro=macro, score=self.tracker.score, reward=0, newly=list(newly),
                               ticks=s["ticks"], **{key:s[key] for key in STATES}))

    def finish_macro(self, after, terminal):
        if self.macro_start is None:
            return []
        before = self.macro_start
        macro = self.last_macro
        span = after["ticks"] - before["ticks"]
        motion = (sum((after[p]-before[p])**2 for p in ("x","z"))**0.5 >= .2
                  or abs(after["y"]-before["y"]) >= .3)
        items = {key:after[key]-before[key] for key in USED_ITEMS if after[key]!=before[key]}
        self.memory.ticks = after["ticks"]
        self.memory.sealed = int(after["sealed"])
        _, newly = self.tracker.update(after, macro, span, None, final=terminal)
        repeat = self.macro_counts[macro] > 0 and self.prev_macro_name == macro
        wait_under_cover = macro == "sneak" and after["sky"] == 0 and after["ticks"] >= 12000
        if repeat and not motion and not items and not wait_under_cover and macro in {
                "forward", "forward_jump", "attack", "chop", "dig_down", "sneak"}:
            self.repeated_stationary[macro] += 1
        self.turn_streak = self.turn_streak + 1 if macro.startswith("turn_") and not motion else 0
        self.longest_turn_streak = max(self.turn_streak, self.longest_turn_streak)
        placed = macro == "place_table" and items.get("crafting_table",0) < 0
        ate = macro == "eat" and items.get("meat",0) < 0 and after["food"] > before["food"]
        if items or placed or ate or macro in {"seal_above", "dig_down", "eat", "place_table"}:
            self.skill_events.append(dict(tick=after["ticks"], start=before["ticks"], macro=macro,
                                          inventory_delta=items, descent=round(before["y"]-after["y"],3),
                                          table_placed=placed, ate=ate, covered=after["sky"]==0,
                                          food_before=before["food"], food_after=after["food"]))
        self.prev_macro_name = macro
        return newly

    def observe(self, loc):
        if "info" not in loc:
            return
        info = loc["info"]
        obs = loc["observation"]
        tick = int(info["survival_steps"])
        if self.last_tick == tick:
            return
        if info.get("error") or info.get("crash") or info.get("connection_lost"):
            self.native_error = repr({k:info[k] for k in ("error","crash","connection_lost") if info.get(k)})
        if self.last_tick >= 0 and tick != self.last_tick + 1:
            raise RuntimeError("Observer lost a low-level step")
        self.last_tick = tick
        if tick == 0:
            self.memory.observe(snapshot(obs))
            s = snapshot(obs, self.memory)
            self.tracker.start(s, self.memory)
            self.prev_state = s
            self.prev_macro_name = None
            self.add_frame(obs, s, "reset")
            print(f"SEED_START {self.seed}",flush=True)
            return
        s = snapshot(obs, self.memory)
        s["ticks"] = tick
        s["sealed"] = float(agent.mem.sealed)
        self.end_history.append(s)
        for item in USED_ITEMS:
            self.max_inventory[item] = max(self.max_inventory[item], s[item])
        if tick >= 12000:
            self.night_ticks += 1
            self.night_covered_ticks += s["sky"] == 0
        if len(agent.macros) > sum(self.macro_counts.values()):
            newly = self.finish_macro(self.prev_state, False)
            self.last_macro = agent.macros[-1]
            self.macro_counts[self.last_macro] += 1
            self.macro_start = self.prev_state
            self.last_macro_start = tick
            # The previous boundary state corresponds to the last recorded frame.
            self.trace[-1]["newly"].extend(newly)
        if not agent.queue or loc["done"]:
            self.add_frame(obs, s, self.last_macro)
        if loc["done"]:
            self.trace[-1]["newly"].extend(self.finish_macro(s, True))
        action = loc["action"]
        assert loc["_reward"] == 0
        assert loc["agent_env"].action_repeat == 1
        emitted = {key:action[key] for key in ACTION_KEYS if key in action and action[key] not in (0,None,"none")}
        row = dict(tick=tick, macro=self.last_macro, slot=tick-self.last_macro_start+1,
                   state={key:s[key] for key in STATES}, action={**emitted, "camera":np.asarray(action["camera"]).tolist()})
        self.log.write(json.dumps(row, default=lambda x:x.item(), separators=(",",":"))+"\n")
        self.prev_state = s
        if tick % 4000 == 0:
            self.log.flush()
            print(f"SEED_PROGRESS {self.seed} {tick} life={s['life']} food={s['food']}",flush=True)

    def close(self, official_row):
        self.log.close()
        elapsed = monotonic()-self.started
        if official_row is not None:
            write(self.folder/"official-episode.json", official_row)
        technical = self.exception or self.native_error
        if official_row is None:
            technical = technical or "No official return row"
        elif official_row["alive"] and official_row["survival_steps"] < DAY_COMPLETION_STEPS:
            technical = technical or "Environment ended alive before the minimum full-day time"
        diagnostic = dict(seed=self.seed, seconds=round(elapsed,3), last_observed_tick=self.last_tick,
                          official=official_row, technical=technical, observer_error=self.error,
                          death_cause=(classify_death(list(self.end_history))
                                       if official_row and not official_row["alive"] and self.end_history else None),
                          macro_decisions=sum(self.macro_counts.values()), macro_counts=self.macro_counts,
                          max_inventory=self.max_inventory, skill_events=self.skill_events,
                          repeated_stationary=self.repeated_stationary,
                          longest_stationary_turn=self.longest_turn_streak,
                          night_ticks=self.night_ticks, night_covered_ticks=self.night_covered_ticks,
                          milestones=self.tracker.summary()["milestones"], frames=len(self.frames))
        write(self.folder/"diagnostics.json", diagnostic)
        if len(self.frames) and not self.error:
            rendering = {**diagnostic, **(official_row or {}), "task":"survive_day",
                         "died":bool(official_row and not official_row["alive"]),
                         "success":bool(official_row and completed_day(official_row)),
                         "score":self.tracker.score}
            save_replay(self.folder, "official", dict(frames=np.stack(self.frames), trace=plain(self.trace),
                        episode=plain(rendering), seed=self.seed))
        print("SEED_END",self.seed,json.dumps(dict(row=official_row, technical=technical, observer_error=self.error,
                                                   seconds=diagnostic["seconds"]),default=lambda v:v.item()),flush=True)

class Observer:
    def __init__(self, path):
        self.path = path
        self.current = None

    def __call__(self, frame, event, arg):
        if event == "call" and frame.f_code is official.run_episode.__code__:
            seed = frame.f_locals["seed"]
            index = len(list(self.path.glob(f"seed-{seed}/attempt-*"))) + 1
            self.current = Episode(self.path/f"seed-{seed}"/f"attempt-{index:02d}", seed)
            return self.on_episode
        return None

    def on_episode(self, frame, event, arg):
        rec = self.current
        if event == "line" and frame.f_lineno in OBSERVE_LINES and rec.error is None:
            try:
                rec.observe(frame.f_locals)
            except Exception:
                rec.error = format_exc()
        elif event == "exception":
            rec.exception = f"{arg[0].__name__}: {arg[1]}"
            (rec.folder/"exception.txt").write_text(format_exc(), encoding="utf-8")
        elif event == "return":
            rec.close(arg)
            self.current = None
        return self.on_episode

def check_freeze():
    assert Path(submission.__file__).resolve() == RUN/"frozen/submission.py"
    assert submission.checkpoint.resolve() == RUN/"frozen/weights/policy.pt"
    assert digest(submission.checkpoint) == CHECKPOINT_SHA
    assert agent.deterministic and not agent.water_guard and not agent.model.training
    assert agent.model.config()["zero_level_mask"] and official.agent_pov_size(agent) == (64,64)
    write(RUN/"frozen-config.json",dict(checkpoint_sha256=CHECKPOINT_SHA, model=agent.model.config(),
          architecture=str(agent.model), parameters=sum(x.numel() for x in agent.model.parameters()),
          official_seeds=EVAL_SEEDS, protocol={"action_repeat":1,"training_macro_repeat":TRAIN_REPEAT,
          "resolution":[64,64],"deterministic":True,"water_guard":False,"strip_reward":True,
          "wrapper":"AgentEnvView"}, versions={"torch":version("torch"),"minerl":version("minerl")},
          sources={"submission":digest(submission.__file__),"official_eval":digest(official.__file__)}))

def checkpoint_attempts():
    attempts = {}
    for seed in EVAL_SEEDS:
        folders = sorted((RUN/"attempts"/f"seed-{seed}").glob("attempt-*"))
        if not folders:
            continue
        if not (folders[-1]/"diagnostics.json").exists():
            write(folders[-1]/"diagnostics.json",dict(seed=seed, official=None,
                  technical="Previous process interrupted before the official episode returned",
                  observer_error=None, seconds=None))
        attempts[seed] = [(folder,read(folder/"diagnostics.json")) for folder in folders]
    return attempts

def evaluate_all():
    check_freeze()
    assert not (RUN/"results/policy.json").exists()
    started = monotonic()
    raw_official_report = None
    while True:
        attempts = checkpoint_attempts()
        valid = {seed:next((row["official"] for _,row in records if not row["technical"]), None)
                 for seed, records in attempts.items()}
        pending = tuple(seed for seed in EVAL_SEEDS if not valid.get(seed))
        if not pending:
            break
        if any(len(attempts.get(seed,())) >= 3 for seed in pending):
            raise RuntimeError("Recorded three technical failures for the same seed")
        observer = Observer(RUN/"attempts")
        settrace(observer)
        try:
            current = official.evaluate(agent) if pending == EVAL_SEEDS else official.evaluate(agent, seeds=pending)
        except Exception:
            print("EVALUATE_INTERRUPTED", format_exc(),flush=True)
            latest = checkpoint_attempts()
            if not any(len(latest.get(seed,())) > len(attempts.get(seed,())) for seed in pending):
                raise
        else:
            if pending == EVAL_SEEDS:
                raw_official_report = current
        finally:
            settrace(None)
    episodes = [valid[seed] for seed in EVAL_SEEDS]
    combined = summarize(episodes)
    combined["pov_size"] = list(official.agent_pov_size(agent))
    if raw_official_report is not None and raw_official_report == combined:
        combined = raw_official_report
        mode = "single official evaluate call"
    else:
        mode = "official evaluate subset resume with official summarize"
    write(RUN/"evaluation-run.json",dict(mode=mode, seconds=round(monotonic()-started,3),
          observed_episode_seconds=round(sum(d.get("seconds") or 0 for rr in attempts.values() for _,d in rr),3),
          attempts={seed:[str(p.relative_to(RUN)) for p,_ in records] for seed,records in attempts.items()}))
    official.write_report(combined, str(RUN/"results/policy.json"))
    print("OFFICIAL_FINAL",json.dumps(combined),flush=True)

def self_test():
    import tempfile

    from mc_rl.mock_env import MockSurviveEnv
    from survive_day.wrappers import SurviveDayWrapper

    def mock_env(seed, **kwargs):
        mock = MockSurviveEnv(seed=seed, action_repeat=1)
        mock.observation_space = None
        mock.reward_range = None
        mock.metadata = {}
        return SurviveDayWrapper(mock, action_repeat=1, strip_reward=True, max_episode_steps=80)

    check_freeze()
    live_factory = official.make_env
    official.make_env = mock_env
    try:
        # Use dedicated mock environments and the same official call, without saving any formal result.
        want = official.run_episode(agent, 2140, 1)
        with tempfile.TemporaryDirectory() as temp:
            settrace(Observer(Path(temp)))
            try:
                got = official.run_episode(agent, 2140, 1)
            finally:
                settrace(None)
            folder=Path(temp)/"seed-2140"/"attempt-01"
            result=read(folder/"diagnostics.json")
            assert got == want
            assert result["observer_error"] is None, result
            assert result["last_observed_tick"] == 80 and result["frames"] > 2, result
            assert len((folder/"low-level.jsonl").read_text().splitlines()) == 80
            print("MOCK_PARITY_OK", flush=True)
    finally:
        official.make_env = live_factory

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else evaluate_all()
