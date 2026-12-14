"""File-based, one-command-at-a-time collector for a live visual demonstrator."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mc_rl.features import INVENTORY_ITEMS
from mc_rl.macros import ACTION_SCHEMA, MACROS, MACRO_INDEX
from mc_rl.render import render_replay, save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import TASK_NAMES
from survive_day.constants import EVAL_SEEDS

OBS_KEYS = ("pov", "vec", "mask")
STATE_KEYS = ("x", "y", "z", "yaw", "pitch", "life", "food", "air",
              "ticks", "sun", "sky", "hand", "sealed", "table_near", "stuck")
SOURCE = "codex_vlm"

def json_text(value):
    return json.dumps(value, ensure_ascii=False, default=lambda v: v.item(), allow_nan=False)

def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json_text(value) + "\n", encoding="utf8")
    tmp.replace(path)

def save_png(path, pixels):
    tmp = path.with_suffix(".tmp")
    Image.fromarray(pixels).resize((384,384), Image.Resampling.NEAREST).save(tmp, format="PNG")
    tmp.replace(path)

class Session:
    def __init__(self, folder, task, seed, kind, limit):
        folder.mkdir(parents=True)
        self.folder, self.task, self.seed = folder, task, seed
        self.kind, self.limit = kind, limit
        self.started = time.monotonic()
        self.completed = []
        self.rows = {key:[] for key in (*OBS_KEYS,"labels","groups")}
        self.env = TaskEnv(make_base_factory(kind, privileged=False, action_repeat=8, pov_size=64),
                           action_repeat=8, record=True, pov_size=64)
        self.done = False
        self.final = None
        self.status = "collecting"
        self.observation = None
        self.result = None
        self.op = None

    def standard(self):
        s = self.env.state
        return {**{k:s[k] for k in STATE_KEYS},
                "inventory":{k:s[k] for k in INVENTORY_ITEMS if s[k] > 0}}

    def publish(self, refresh_image=False):
        i = len(self.completed)
        frame = f"view-{i:03d}.png"
        if refresh_image:
            save_png(self.folder/frame, self.observation["pov"])
        names = [m for m,allowed in zip(MACROS,self.observation["mask"]) if allowed
                 and (m!="look_level" or self.env.state["pitch"]!=0)]
        data = dict(source=SOURCE, task=self.task, seed=self.seed, episode_id=self.folder.name,
                    revision=i, state=self.standard(), valid_macros=names if self.status=="collecting" and not self.done and i<self.limit else [],
                    frame=frame, done=self.done, status=self.status, wall_seconds=round(time.monotonic()-self.started,3),
                    milestones=self.env.episode_summary(False)["milestones"], last=self.result, reply=self.op)
        write_json(self.folder/"current.json", data)

    def checkpoint(self):
        if not self.completed:
            return
        pending = self.folder/"demo.tmp"
        with pending.open("wb") as file:
            np.savez_compressed(file, action_schema=ACTION_SCHEMA, **{key:np.stack(rows) for key,rows in self.rows.items()})
        pending.replace(self.folder/"demo.npz")

    def step(self, req, log):
        name = req.get("macro")
        reason = req.get("reason")
        if name not in MACRO_INDEX or not isinstance(reason,str) or not reason.strip():
            raise ValueError("Supply a macro and a live decision reason")
        if self.done or len(self.completed)>=self.limit:
            raise ValueError("Terminal trajectory or decision limit")
        before = self.standard()
        index = MACRO_INDEX[name]
        if not self.observation["mask"][index] or (name=="look_level" and before["pitch"]==0):
            raise ValueError("Macro is outside the current legal list")
        old = {key:self.observation[key].copy() for key in OBS_KEYS}
        begin = time.monotonic()
        next_obs, _, self.done, info = self.env.step(index)
        if info["macro"]!=name:
            raise RuntimeError("Selected and executed macro differ")
        i = len(self.completed)
        self.observation = next_obs
        after = self.standard()
        inv_a, inv_b = before["inventory"], after["inventory"]
        delta = {k:inv_b.get(k,0)-inv_a.get(k,0) for k in INVENTORY_ITEMS
                 if inv_b.get(k,0)!=inv_a.get(k,0)}
        row = dict(row=i, episode_id=self.folder.name, source=SOURCE, task=self.task, seed=self.seed,
                   request_id=req["id"], action=index, executed=name, before=before, after=after,
                   inventory_delta=delta, milestones=info["newly"], done=self.done,
                   truncated=info["truncated"], reason=reason.strip(),
                   image_before=f"view-{i:03d}.png", image_after=f"view-{i+1:03d}.png",
                   idle_seconds=round(begin-self.last_step,3), step_seconds=round(time.monotonic()-begin,3))
        self.last_step = time.monotonic()
        log.write(json_text(row)+"\n")
        log.flush()
        for key,value in old.items(): self.rows[key].append(value)
        self.rows["labels"].append(index)
        self.rows["groups"].append(self.seed)
        self.completed.append(row)
        self.result = {k:row[k] for k in ("executed","inventory_delta","milestones","idle_seconds","step_seconds")}
        self.checkpoint()

    def trial_result(self):
        milestones=self.env.episode_summary(False)["milestones"]
        if self.task=="shelter":
            if self.env.state["sealed"]>0 and self.env.state["sky"]<.5 and "stay" in milestones:
                return "success"
            return "partial_success" if any(k in milestones for k in ("dig1","dig2","dig3","sealed")) else "failure"
        got_log=any(r["inventory_delta"].get("log",0)>0 for r in self.completed)
        if self.task!="survive_day":
            return "success" if self.env.tracker.success else ("partial_success" if milestones else "failure")
        got_tool=any(r["inventory_delta"].get("wooden_sword",0)>0 or r["inventory_delta"].get("wooden_pickaxe",0)>0 for r in self.completed)
        got_table=any(r["executed"]=="place_table" and r["inventory_delta"].get("crafting_table",0)<0 for r in self.completed)
        logs=sum(max(0,r["inventory_delta"].get("log",0)) for r in self.completed)
        return "success" if logs>=3 and got_tool and got_table else ("partial_success" if got_log else "failure")

    def archive(self):
        if self.observation is None:
            return
        self.checkpoint()
        ep = self.env.episode_summary(self.env.state["alive"]<.5)
        result=self.trial_result()
        write_json(self.folder/"episode.json", dict(episode_id=self.folder.name, source=SOURCE,
            training_approval="pending_ta", environment=self.kind, task=self.task, seed=self.seed,
            pov_size=64, vec_size=int(self.observation["vec"].shape[0]), action_repeat=8,
            decision_limit=self.limit, rows=len(self.completed), collector_status=self.status,
            environment_done=self.done, capture_result=result, first=self.completed[0]["before"] if self.completed else self.standard(),
            last=self.standard(), wall_seconds=round(time.monotonic()-self.started,3), episode=ep,
            standard_history="Current RGB and status, previous tool observations/actions in the same Codex chat"))
        trace = [{k:v for k,v in frame.items() if k not in {"nearest_log","nearest_animal","nearest_hostile","ray"}}
                 for frame in self.env.trace]
        replay_path=save_replay(self.folder,"codex-vlm",dict(frames=np.stack(self.env.frames),
            trace=json.loads(json_text(trace)),episode=json.loads(json_text(ep)),seed=self.seed))
        render_replay(replay_path,max_frames=len(trace))

    def serve(self):
        request=self.folder/"request.json"
        ids=set()
        try:
            self.observation=self.env.reset(self.task,self.seed)
            self.last_step=time.monotonic()
            self.publish(refresh_image=True)
            with (self.folder/"steps.jsonl").open("x",encoding="utf8") as log:
                while True:
                    if not request.exists():
                        time.sleep(.04)
                        continue
                    req=json.loads(request.read_text(encoding="utf8"))
                    request.unlink()
                    self.op={"id":req.get("id")}
                    try:
                        if not req.get("id") or req["id"] in ids or req.get("revision")!=len(self.completed):
                            raise ValueError("Missing/duplicate command id or stale displayed revision")
                        ids.add(req["id"])
                        op=req.get("op")
                        if op=="finish":
                            self.status="archived"
                            self.archive()
                            self.op["ok"]=True
                            self.publish()
                            return
                        if op=="step":
                            self.step(req,log)
                        elif op!="status":
                            raise ValueError("Unknown operation")
                        self.op["ok"]=True
                    except ValueError as error:
                        self.op.update(ok=False,error=str(error))
                    self.publish(refresh_image=(req.get("op")=="step" and self.op["ok"]))
        except BaseException as error:
            self.status="interrupted"
            write_json(self.folder/"error.json",dict(error=repr(error),saved_rows=len(self.completed)))
            if self.observation is not None:
                self.archive()
            raise
        finally:
            self.env.close()

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task",choices=TASK_NAMES,required=True)
    cli.add_argument("--seed",type=int,required=True)
    cli.add_argument("--env",choices=("minerl","mock"),default="minerl")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--limit",type=int,default=75)
    args=cli.parse_args()
    if args.seed in EVAL_SEEDS or not 1<=args.limit<=200:
        cli.error("Use a non-official seed and a limit between 1 and 200")
    Session(args.out,args.task,args.seed,args.env,args.limit).serve()

if __name__=="__main__":
    main()
