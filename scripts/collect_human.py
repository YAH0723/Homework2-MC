"""Collect one skill episode using legal macros and standard observations."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tkinter as tk

import numpy as np

from mc_rl.macros import MACRO_INDEX, MACROS
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS


SKILLS = ("wood", "craft", "tools", "hunt", "eat", "shelter")
OBS_KEYS = ("pov", "vec", "mask")
DISPLAY_FIELDS = ("life", "food", "saturation", "air", "ticks", "yaw", "pitch", "hand", "log",
                  "planks", "stick", "crafting_table", "wooden_sword", "wooden_pickaxe", "meat",
                  "dirt", "sky", "sealed")


class Capture:
    def __init__(self, directory, kind, task, seed, source="human_pending_ta"):
        if task not in SKILLS or seed in EVAL_SEEDS:
            raise ValueError("Choose a supported skill and a non-evaluation seed")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True)
        self.task, self.seed, self.kind, self.source = task, seed, kind, source
        self.started = datetime.now(timezone.utc).isoformat()
        self.rows = {key: [] for key in (*OBS_KEYS, "labels", "groups")}
        self.env = TaskEnv(make_base_factory(kind, privileged=False), action_repeat=8, pov_size=64)
        self.observation = None
        self.end_reason = None
        self.done = False
        self.last_info = None
        self.log = (self.directory/"steps.jsonl").open("x", encoding="utf8")

    def start(self):
        self.observation = self.env.reset(self.task, self.seed)
        self.flush()

    def select(self, index):
        if self.done or self.observation is None:
            return False
        if not 0 <= index < len(MACROS) or not self.observation["mask"][index]:
            return False
        before = {key: self.observation[key].copy() for key in OBS_KEYS}
        previous_tick = self.env.mem.ticks
        obs, _, done, info = self.env.step(index)
        if info["macro"] != MACROS[index]:
            raise RuntimeError("The executed macro did not match the selected legal action")
        for key in OBS_KEYS:
            self.rows[key].append(before[key])
        self.rows["labels"].append(index)
        self.rows["groups"].append(self.seed)
        self.observation, self.done, self.last_info = obs, done, info
        row = dict(row=len(self.rows["labels"])-1, action=index, macro=MACROS[index],
                   ticks_before=previous_tick, ticks_after=self.env.mem.ticks,
                   milestones=info["newly"], done=done, truncated=info.get("truncated", False))
        self.log.write(json.dumps(row, ensure_ascii=False)+"\n")
        self.log.flush()
        if done:
            self.end_reason = "task_end"
        if done or info["newly"] or len(self.rows["labels"]) % 25 == 0:
            self.flush()
        return True

    def flush(self):
        count = len(self.rows["labels"])
        if count:
            out = {key: np.stack(self.rows[key]) for key in OBS_KEYS}
            out.update(labels=np.asarray(self.rows["labels"], dtype=np.int64),
                       groups=np.asarray(self.rows["groups"], dtype=np.int64))
            with (self.directory/"demo.tmp").open("wb") as file:
                np.savez_compressed(file, **out)
            (self.directory/"demo.tmp").replace(self.directory/"demo.npz")
        episode = None
        if self.observation is not None:
            episode = self.env.episode_summary(self.env.state["alive"] < .5)
        metadata = dict(task=self.task, seed=self.seed, environment=self.kind, source=self.source,
                        training_approval=("pending_ta" if self.source == "human_pending_ta" and self.kind == "minerl"
                                           else "engineering_only"),
                        started_utc=self.started, row_start=0, row_stop_exclusive=count,
                        status=self.end_reason or "in_progress", environment_done=self.done,
                        environment_truncated=bool(self.last_info and self.last_info.get("truncated")),
                        collector_truncated=bool(self.end_reason and not self.done),
                        pov_size=64, action_repeat=8, macros=list(MACROS), episode=episode)
        temp = self.directory/"episode.tmp"
        temp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
        temp.replace(self.directory/"episode.json")

    def close(self, reason):
        self.end_reason = self.end_reason or reason
        try:
            self.flush()
        finally:
            try:
                self.log.close()
            finally:
                self.env.close()


class CaptureWindow:
    def __init__(self, root, capture):
        self.root, self.capture = root, capture
        self.reason = "operator_stop"
        root.title(f"Minecraft · {capture.task} · {capture.seed}")
        frame = tk.Frame(root, padx=12, pady=12)
        frame.grid(sticky="nsew")
        self.canvas = tk.Label(frame)
        self.canvas.grid(row=0, column=0, sticky="n")
        self.state = tk.Label(frame, justify="left", anchor="nw", font=("monospace", 11))
        self.state.grid(row=0, column=1, sticky="nw", padx=16)
        self.message = tk.StringVar()
        tk.Label(frame, textvariable=self.message, anchor="w").grid(row=1, columnspan=2, sticky="ew")
        self.controls = tk.Frame(frame)
        self.controls.grid(row=2, columnspan=2, sticky="w")
        bottom = tk.Frame(frame)
        bottom.grid(row=3, columnspan=2, sticky="w", pady=5)
        tk.Label(bottom, text="动作编号 + Enter").pack(side="left")
        self.entry = tk.Entry(bottom, width=6)
        self.entry.pack(side="left", padx=4)
        self.entry.bind("<Return>", self.on_entry)
        tk.Button(bottom, text="保存并结束", command=root.destroy).pack(side="left")
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        for key, macro in (("<Up>","forward"), ("<Left>","turn_left"), ("<Right>","turn_right"),
                           ("<Down>","back"), ("<space>","forward_jump")):
            root.bind(key, lambda _event, name=macro: self.choose(MACRO_INDEX[name]))
        self.buttons = {}
        self.refresh()

    def on_entry(self, _event):
        try:
            value = int(self.entry.get())
        except ValueError:
            self.message.set("请输入当前合法动作编号")
            return "break"
        self.entry.delete(0, "end")
        self.choose(value)
        return "break"

    def choose(self, index):
        try:
            if self.capture.select(index):
                self.refresh()
            else:
                self.message.set("动作当前不可执行")
        except Exception as exc:
            self.reason = "environment_error"
            self.error = exc
            self.root.after_idle(self.root.destroy)
        return "break"

    def refresh(self):
        obs = self.capture.observation
        h, w = obs["pov"].shape[:2]
        image = tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode()+obs["pov"].tobytes(), format="PPM")
        self.image = image.zoom(4)
        self.canvas.configure(image=self.image)
        values = self.capture.env.state
        self.state.configure(text="\n".join(f"{name:15} {values.get(name)}" for name in DISPLAY_FIELDS))
        for button in self.buttons.values():
            button.destroy()
        self.buttons.clear()
        if self.capture.done:
            self.message.set(f"任务已结束 · 已记录 {len(self.capture.rows['labels'])} 步")
            return
        for order, index in enumerate(np.flatnonzero(obs["mask"])):
            index = int(index)
            button = tk.Button(self.controls, text=f"{index:02d}  {MACROS[index]}", width=18, anchor="w",
                               command=lambda i=index: self.choose(i))
            button.grid(row=order//4, column=order%4, sticky="w")
            self.buttons[index] = button
        self.message.set(f"{len(self.capture.rows['labels'])} 步 · 点击动作，或使用方向键和空格")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=SKILLS, required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--env", choices=("minerl","mock"), default="minerl")
    args = cli.parse_args()
    if args.seed in EVAL_SEEDS:
        cli.error("official evaluation seeds are not allowed")
    capture = Capture(args.out, args.env, args.task, args.seed)
    reason = "environment_error"
    try:
        capture.start()
        root = tk.Tk()
        window = CaptureWindow(root, capture)
        root.mainloop()
        if hasattr(window, "error"):
            raise window.error
        reason = window.reason
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        capture.close(reason)


if __name__ == "__main__":
    main()
