"""Keyboard/mouse capture with optional student control at macro boundaries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from mc_rl.features import pov_array
from mc_rl.macros import ACTION_SCHEMA, MACROS, MACRO_INDEX, LEGACY_COUNT
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS
from survive_day.wrappers import action_for_repeat

SKILLS = ("wood", "craft", "tools", "hunt", "eat", "shelter", "survive_day")
SIZES = (64, 128, 256, 512)
REPEAT = 8


def export(directory, size, target):
    """Build BC rows from committed pre-action observations, including after interruption."""
    rows = []
    for line in (directory / "steps.jsonl").read_text(encoding="utf8").splitlines():
        step = json.loads(line)
        if step["actor"] != "human":
            continue
        with np.load(directory / step["frame"], allow_pickle=False) as f:
            if (step["bc_row"] != len(rows) or int(f["action"]) != step["action"]
                    or not f["mask"][step["action"]] or str(f["actor"]) != "human"):
                raise ValueError("Observation/action mismatch")
            if size > f["pov"].shape[0]:
                raise ValueError("Export cannot add native detail")
            rows.append((pov_array(f, size), f["vec"], f["mask"], f["action"], f["seed"]))
    if rows:
        tmp = target.with_suffix(".tmp")
        with tmp.open("xb") as out:
            metadata = {"action_schema": ACTION_SCHEMA} if len(rows[0][2]) == len(MACROS) else {}
            np.savez_compressed(out, **metadata, **dict(zip(("pov", "vec", "mask", "labels", "groups"),
                                                map(np.stack, zip(*rows)))))
        tmp.replace(target)
    return len(rows)


class LiveBase:
    """Display intermediate ticks, preserving high-level commands only on tick one."""
    def __init__(self, base, publish):
        self.base, self.publish = base, publish
        self.action_space = base.action_space

    def reset(self):
        raw = self.base.reset()
        self.publish(raw)
        return raw

    def close(self):
        self.base.close()

    def step(self, action):
        total = 0
        for tick in range(REPEAT):
            raw, reward, done, info = self.base.step(action_for_repeat(action, first=tick == 0))
            total += reward
            self.publish(raw)
            if done:
                break
        return raw, total, done, info


class Capture:
    def __init__(self, directory, kind, task, seed, source="human_pending_ta",
                 resolution=256, size=64, checkpoint=None):
        if task not in SKILLS or seed in EVAL_SEEDS or size > resolution:
            raise ValueError("Check task, non-evaluation seed and image sizes")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if any(self.directory.iterdir()):
            raise FileExistsError("Choose an empty episode directory")
        (self.directory / "frames").mkdir()
        self.task, self.seed, self.kind, self.size = task, seed, kind, size
        self.model = None
        digest = None
        if checkpoint:
            from mc_rl.models import load_checkpoint
            digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            self.model = load_checkpoint(checkpoint, "cpu")[0].eval()
        factory = make_base_factory(kind, privileged=False, action_repeat=1,
                                    resolution=(resolution, resolution))
        self.env = TaskEnv(lambda seed: LiveBase(factory(seed), self.publish),
                           action_repeat=REPEAT, pov_size=resolution if kind == "minerl" else 64)
        self.meta = dict(format_version=2, task=task, seed=seed, environment=kind, source=source,
                         training_approval="pending_ta" if kind == "minerl" and source == "human_pending_ta"
                         else "engineering_only", started_utc=datetime.now(timezone.utc).isoformat(),
                         macros=list(MACROS), action_schema=ACTION_SCHEMA, action_repeat=REPEAT, pov_size=size,
                         requested_resolution=resolution, checkpoint_sha256=digest)
        self.log = (self.directory / "steps.jsonl").open("x", encoding="utf8")
        self.frame = self.observation = self.last = None
        self.done = False
        self.steps = self.samples = 0

    def publish(self, raw):
        self.frame = np.asarray(raw["pov"], dtype=np.uint8).copy()

    def ready(self, obs):
        if self.kind == "minerl" and self.frame is not None and self.frame.shape != obs["pov"].shape:
            raise RuntimeError("Renderer returned unexpected size")
        self.frame = obs["pov"]
        self.observation = obs
        if self.model is not None and self.model.zero_level_mask and self.env.state["pitch"] == 0:
            obs["mask"][MACRO_INDEX["look_level"]] = False

    def start(self):
        obs = self.env.reset(self.task, self.seed)
        self.ready(obs)
        self.meta["native_size"] = self.frame.shape[0]
        if self.size > self.frame.shape[0]:
            raise ValueError("Mock frames are 64x64. Use --size 64.")
        self.status("in_progress")

    def proposal(self):
        if self.model is None:
            return None
        import torch
        from mc_rl.models import to_tensors
        obs = dict(self.observation, pov=pov_array(self.observation, self.model.pov_size))
        with torch.no_grad():
            action, _, _ = self.model.act(to_tensors({k: v[None] for k, v in obs.items()}, "cpu"),
                                          deterministic=True)
        return int(action.item())

    def select(self, index=None):
        if self.done:
            return False
        suggestion = self.proposal()
        actor = "student" if index is None else "human"
        if index is None:
            index = suggestion
        if index is None or not 0 <= index < len(MACROS) or not self.observation["mask"][index]:
            return False
        start = perf_counter()
        before = self.env.state.copy()
        path = f"frames/{self.steps:06d}.npz"
        with (self.directory / path).open("xb") as out:
            np.savez_compressed(out, **self.observation, action=np.int64(index),
                                actor=actor, seed=np.int64(self.seed))
        obs, reward, self.done, info = self.env.step(index)
        if info["macro"] != MACROS[index]:
            raise RuntimeError("Environment substituted the requested action")
        self.ready(obs)
        self.last = dict(row=self.steps, actor=actor, action=index, macro=MACROS[index],
                         proposal=suggestion, frame=path, bc_row=self.samples if actor == "human" else None,
                         before=before, after=self.env.state.copy(), reward=float(reward),
                         milestones=info["newly"], done=self.done, truncated=info.get("truncated", False),
                         elapsed_ms=round((perf_counter()-start)*1000))
        self.log.write(json.dumps(self.last, default=lambda x: np.asarray(x).tolist()) + "\n")
        self.log.flush()
        self.samples += int(actor == "human")
        self.steps += 1
        return True

    def status(self, reason):
        episode = None if self.observation is None else self.env.episode_summary(self.env.state["alive"] < .5)
        meta = dict(self.meta, status=reason, decision_count=self.steps, row_start=0,
                    row_stop_exclusive=self.samples, environment_done=self.done,
                    collector_truncated=reason != "in_progress" and not self.done, episode=episode)
        tmp = self.directory / "episode.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(self.directory / "episode.json")

    def close(self, reason="saved"):
        try:
            self.log.close()
            if self.observation is not None:
                Image.fromarray(self.frame).save(self.directory / "final.png")
                if export(self.directory, self.size, self.directory / "demo.npz") != self.samples:
                    raise RuntimeError("Incomplete demonstration")
                self.status("task_end" if self.done else reason)
        finally:
            self.env.close()


AIM = {"left": "fine_left", "right": "fine_right", "up": "fine_up", "down": "fine_down",
       "j": "turn_left", "l": "turn_right", "i": "look_up", "k": "look_down"}
QUICK = {"q": "turn_left_big", "e": "turn_right_big"}


class Controls:
    def __init__(self):
        self.clear()

    def clear(self):
        self.held = set()
        self.tap = None
        self.aim_key = self.aim_tap = None
        self.angle = [0., 0.]
        self.steered = False

    def move(self):
        h = int("d" in self.held) - int("a" in self.held)
        v = int("w" in self.held) - int("s" in self.held)
        if "mine_hold" in self.held:
            return "mine_hold"
        if "use" in self.held:
            return "use"
        if "space" in self.held:
            return "forward_jump" if v > 0 else "jump"
        if v and h:
            return ("forward" if v > 0 else "back") + ("_right" if h > 0 else "_left")
        if h:
            return "strafe_right" if h > 0 else "strafe_left"
        if v:
            return "forward" if v > 0 else "back"
        if self.held & {"shift_l", "shift_r"}:
            return "sneak"

    def next(self):
        aim = self.aim_tap or AIM.get(self.aim_key)
        if aim and not (self.steered and (self.tap or self.move())):
            self.aim_tap = None
            self.steered = True
            return aim
        axis = int(abs(self.angle[1]) > abs(self.angle[0]))
        delta = self.angle[axis]
        # Alternate while steering and moving. Each beat still has one exact label.
        if abs(delta) >= 2.5 and not (self.steered and (self.tap or self.move())):
            self.steered = True
            big = abs(delta) >= 12.5
            self.angle[axis] -= (15 if big else 5) * (1 if delta > 0 else -1)
            direction = (("left", "right"), ("up", "down"))[axis][delta > 0]
            return (("turn_", "look_")[axis] if big else "fine_") + direction
        self.steered = False
        action, self.tap = self.tap or self.move(), None
        return action


class CaptureWindow:
    def __init__(self, root, capture, worker, sensitivity=.18, mouse_look=False):
        self.mouse_look = mouse_look
        self.root, self.c, self.worker = root, capture, worker
        self.tab_down = False
        self.last_release = {}
        self.sensitivity = sensitivity
        self.keys = Controls()
        self.auto = self.locked = self.closing = False
        self.error = self.pointer = self.drawn = None
        self.reason = "saved"
        root.title(f"Minecraft   /   {capture.task}   /   {capture.seed}")
        root.geometry("1180x800")
        root.protocol("WM_DELETE_WINDOW", self.finish)
        self.mode = tk.StringVar()
        self.status = tk.StringVar(value="Starting Minecraft…")
        panel = tk.Frame(root, padx=6)
        panel.pack(side="right", fill="y")
        tk.Label(panel, textvariable=self.mode, bg="#155363", fg="white").pack(fill="x")
        self.toggle_button = tk.Button(panel, text="Tab   Student / Take over", command=self.toggle,
                                       state="normal" if capture.model is not None else "disabled")
        self.toggle_button.pack(fill="x")
        tk.Button(panel, text="F10   Save and exit", command=self.finish).pack(fill="x")
        aim_help = "Click view for mouse aim" if mouse_look else "Keyboard aim   /   Mouse free"
        tk.Label(panel, text=aim_help + "   /   Esc stops   /   F11 full screen\n"
                 "Arrows 5°   I J K L 15°   Q / E 60°   C level\n"
                 "WASD move   Space jump   Shift sneak\nHold LMB mine   RMB use").pack()
        tk.Label(panel, textvariable=self.status, justify="left", wraplength=330).pack(anchor="w")
        grid = tk.Frame(panel)
        grid.pack()
        self.buttons = []
        for i, name in enumerate(MACROS[:LEGACY_COUNT]):
            b = tk.Button(grid, text=name, width=15, pady=0, state="disabled",
                          command=lambda n=name: self.manual(n))
            b.grid(row=i//2, column=i%2)
            self.buttons.append(b)
        self.view = tk.Canvas(root, bg="#141c24", highlightthickness=0)
        self.view.pack(fill="both", expand=True)
        self.view.bind("<Motion>", self.motion)
        self.view.bind("<Configure>", lambda e: setattr(self, "drawn", None))
        for button, key in ((1, "mine_hold"), (3, "use")):
            self.view.bind(f"<ButtonPress-{button}>", lambda e, k=key: self.click(e, k))
            root.bind(f"<ButtonRelease-{button}>", lambda e, k=key: self.keys.held.discard(k))
        root.bind("<KeyPress>", self.press)
        root.bind("<KeyRelease>", self.release)
        root.bind("<FocusOut>", lambda e: root.after_idle(self.check_focus))
        root.bind_class("Button", "<Tab>", self.press)
        root.bind("<F11>", lambda e: root.attributes("-fullscreen", not root.attributes("-fullscreen")))
        root.bind("<F10>", self.finish)
        self.future = worker.submit(capture.start)
        self.indicate()
        root.after(15, self.poll)

    def indicate(self):
        mode = "STUDENT   Tab to take over" if self.auto else "HUMAN"
        self.mode.set("Saving after current macro…" if self.closing else
                      mode + ("   /   mouse locked" if self.locked else "   /   mouse free"))
        self.view.configure(cursor="none" if self.locked else "")

    def stop(self):
        self.auto = self.locked = False
        self.keys.clear()
        self.pointer = None
        self.indicate()

    def release(self, event):
        key = event.keysym.lower()
        active = key in self.keys.held or key == self.keys.aim_key
        self.last_release[key] = (event.time, active)
        self.keys.held.discard(key)
        if key == self.keys.aim_key:
            self.keys.aim_key = None
        if key == "tab":
            self.tab_down = False

    def check_focus(self):
        if self.root.focus_displayof() is None:
            self.tab_down = False
            self.stop()

    def toggle(self, event=None):
        if event is not None:
            if self.tab_down:
                return "break"
            self.tab_down = True
        if not self.closing and self.c.model is not None:
            enable = not self.auto
            self.stop()
            self.auto = enable
            self.indicate()
            self.view.focus_set()
        return "break"

    def finish(self, event=None):
        self.closing = True
        self.stop()

    def manual(self, name):
        if self.auto:
            self.stop()
        self.keys.tap = name
        self.view.focus_set()

    def hold(self, key):
        if self.auto:
            self.stop()
        if key in self.keys.held:
            return
        self.keys.held.add(key)
        self.keys.tap = self.keys.move()

    def press(self, e):
        key = e.keysym.lower()
        # X11 synthesizes release/press pairs with the same timestamp on repeat.
        released, active = self.last_release.get(key, (None, False))
        if e.time and released == e.time:
            if not active or self.auto:
                return "break"
            if key in AIM:
                self.keys.aim_key = key
            else:
                self.keys.held.add(key)
            return "break"
        if key == "escape":
            self.stop()
        elif key == "tab":
            return self.toggle(e)
        elif key in ("w", "a", "s", "d", "space", "shift_l", "shift_r"):
            self.hold(key)
        elif key in AIM:
            if self.auto:
                self.stop()
            if self.keys.aim_key != key:
                self.keys.angle = [0., 0.]
                self.keys.aim_key = key
                self.keys.aim_tap = AIM[key]
                self.keys.steered = False
        elif key in QUICK:
            if key not in self.keys.held:
                self.manual(QUICK[key])
                self.keys.held.add(key)
        elif key in ("f", "c", "x"):
            self.manual(dict(f="chop", c="look_level", x="attack")[key])
        else:
            return
        return "break"

    def click(self, e, key):
        if not self.mouse_look:
            self.view.focus_set()
            self.hold(key)
            return
        if not self.locked:
            self.stop()
            self.view.focus_set()
            self.locked = True
            self.pointer = (e.x, e.y)
            self.indicate()
        else:
            self.hold(key)

    def motion(self, e):
        if not self.locked:
            return
        x, y = self.pointer
        for i, delta in enumerate((e.x-x, e.y-y)):
            self.keys.angle[i] = max(-30, min(30, self.keys.angle[i]+delta*self.sensitivity))
        self.pointer = (e.x, e.y)
        w, h = self.view.winfo_width(), self.view.winfo_height()
        if min(e.x, e.y, w-e.x, h-e.y) < 16 and min(w, h) > 64:
            self.pointer = (w//2, h//2)
            self.view.event_generate("<Motion>", x=w//2, y=h//2, warp=True)

    def render(self):
        frame = self.c.frame
        if frame is None or frame is self.drawn:
            return
        self.drawn = frame
        w, h = self.view.winfo_width(), self.view.winfo_height()
        n = max(1, min(w, h))
        self.image = ImageTk.PhotoImage(Image.fromarray(frame).resize((n, n), Image.BILINEAR))
        self.view.delete("all")
        x, y = w//2, h//2
        self.view.create_image(x, y, image=self.image)
        for color, width in (("black", 3), ("white", 1)):
            self.view.create_line(x-7, y, x+7, y, fill=color, width=width)
            self.view.create_line(x, y-7, x, y+7, fill=color, width=width)

    def refresh(self):
        c, s = self.c, self.c.env.state
        last = c.last or {}
        label = "DONE" if c.done else last.get("macro", "Ready")
        self.status.set(f"{label}   {last.get('elapsed_ms', 0)} ms   BC {c.samples}/{c.steps}\n"
                        f"HP {s['life']:.0f}   Food {s['food']:.0f}   Air {s['air']:.0f}   Y {s['y']:.1f}\n"
                        f"Yaw {s['yaw']:.1f}   Pitch {s['pitch']:.1f}   {s['hand']}\n"
                        f"Logs {s['log']:.0f}   Planks {s['planks']:.0f}   Sticks {s['stick']:.0f}   "
                        f"Table {s['crafting_table']:.0f}\n"
                        f"Dirt {s['dirt']:.0f}   Meat {s['meat']:.0f}   Sealed {s['sealed']:.0f}\n" + " ".join(last.get("milestones", [])))
        for b, valid in zip(self.buttons, c.observation["mask"]):
            b.configure(state="normal" if valid and not c.done else "disabled")

    def poll(self):
        try:
            self.render()
            if self.future is not None and self.future.done():
                ok = self.future.result()
                self.future = None
                self.refresh()
                if ok is False:
                    self.stop()
                    self.status.set("Unavailable here. Choose another action.")
            if self.future is None:
                if self.closing:
                    self.root.quit()
                    return
                if not self.c.done:
                    name = self.keys.next()
                    if name or self.auto:
                        self.future = self.worker.submit(self.c.select, MACRO_INDEX[name] if name else None)
            self.root.after(16, self.poll)
        except Exception as exc:
            self.error = exc
            self.root.quit()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=SKILLS, default="survive_day")
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--env", choices=("minerl", "mock"), default="minerl")
    cli.add_argument("--resolution", type=int, choices=SIZES, default=256)
    cli.add_argument("--size", type=int, choices=SIZES, default=64, help="BC export resolution")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--mouse-look", action="store_true", help="Opt into mouse steering")
    cli.add_argument("--sensitivity", type=float, default=.18, help="Degrees per mouse pixel")
    args = cli.parse_args()
    if args.sensitivity <= 0 or args.seed in EVAL_SEEDS:
        cli.error("Use positive sensitivity and a non-evaluation seed")
    directory = args.out or Path("runs/human") / f"{args.task}-{args.seed}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    print(directory, flush=True)
    root = tk.Tk()
    reason = "error"
    with ThreadPoolExecutor(max_workers=1) as worker:
        capture = Capture(directory, args.env, args.task, args.seed, resolution=args.resolution,
                          size=args.size, checkpoint=args.checkpoint)
        try:
            window = CaptureWindow(root, capture, worker, args.sensitivity, args.mouse_look)
            root.mainloop()
            if window.error:
                raise window.error
            reason = window.reason
        finally:
            worker.submit(capture.close, reason).result()
            root.destroy()
    print(f"Saved {capture.samples}/{capture.steps} human rows in {directory}")


if __name__ == "__main__":
    main()
