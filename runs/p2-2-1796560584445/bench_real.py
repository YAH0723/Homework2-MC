import argparse
import json
import os
from pathlib import Path
import threading
import time

import psutil
from mc_rl.macros import MACRO_INDEX
from mc_rl.vec_env import SubprocVecEnv
from survive_day.constants import EVAL_SEEDS


def resources(stop, samples, started):
    process = psutil.Process()
    while not stop.is_set():
        memory = psutil.virtual_memory()
        children = process.children(recursive=True)
        rss = 0
        java = 0
        for child in [process, *children]:
            try:
                rss += child.memory_info().rss
                java += child.name() == "java"
            except psutil.Error:
                continue
        samples.append(dict(seconds=round(time.monotonic()-started, 3),
                            wsl_used_mib=round((memory.total-memory.available)/2**20, 1),
                            available_mib=round(memory.available/2**20, 1),
                            swap_mib=round(psutil.swap_memory().used/2**20, 1),
                            cpu_pct=psutil.cpu_percent(), rss_mib=round(rss/2**20, 1), java=java))
        stop.wait(.5)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("width", type=int, choices=(1,2,4))
    cli.add_argument("out", type=Path)
    cli.add_argument("--steps", type=int, default=32)
    cli.add_argument("--kind", choices=("mock","minerl"), default="minerl")
    args = cli.parse_args()
    args.out.mkdir()
    width = args.width
    worlds = [1701+i for i in range(width)]
    next_worlds = [1711+i for i in range(width)]
    assert not set(worlds+next_worlds).intersection(EVAL_SEEDS)
    task = "wood"
    started = time.monotonic()
    samples = []
    stop = threading.Event()
    monitor = threading.Thread(target=resources, args=(stop, samples, started), daemon=True)
    monitor.start()
    spec = dict(kind=args.kind, privileged=True, expert=True, action_repeat=8, pov_size=64,
                launch_stagger=4., env_vars={"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","LP_NUM_THREADS":"2"})
    resets, rounds = [], []
    crashes = 0
    error = None
    vec = None

    def can_continue():
        if len(samples) >= 8:
            recent = samples[-8:]
            if all(x["available_mib"] < 1150 for x in recent):
                raise RuntimeError("WSL available memory below 1,150 MiB for four seconds")
            if all(x["swap_mib"] - samples[0]["swap_mib"] > 256 for x in recent):
                raise RuntimeError("WSL swap increased over 256 MiB for four seconds")

    def wait_ready(waiting, deadline):
        can_continue()
        if time.monotonic() > deadline:
            raise TimeoutError("worker response deadline")
        return vec.poll(waiting, timeout=.75)

    def reset_worlds(seeds, is_cold):
        start = time.monotonic()
        for remote, seed in zip(vec.remotes, seeds):
            remote.send(("reset",(task,seed,False)))
        waiting = set(range(width))
        times = {}
        while waiting:
            for i, (obs, label) in wait_ready(waiting, start+95):
                assert obs["pov"].shape == (64,64,3)
                assert obs["mask"][label]
                waiting.remove(i)
                times[i] = round(time.monotonic()-start,3)
        row = dict(kind="cold" if is_cold else "warm", seeds=seeds,
                   seconds=round(time.monotonic()-start,3), workers_s=times)
        resets.append(row)
        print("RESET",row,flush=True)

    def sample(seeds):
        nonlocal crashes
        start = time.monotonic()
        first_sample = len(samples)
        done_counts = [0]*width
        completed = [0]*width
        pattern = ("forward","forward","forward_jump","turn_right","forward","turn_left")
        def dispatch(i):
            action = MACRO_INDEX[pattern[completed[i] % len(pattern)]]
            vec.step_one(i, action, task, seeds[i])
        waiting = set(range(width))
        for i in waiting:
            dispatch(i)
        while waiting:
            for i, (_obs,_reward,done,info,_label) in wait_ready(waiting,start+160):
                if info.get("crash"):
                    crashes += 1
                    raise RuntimeError(f"worker {i} crashed")
                completed[i] += 1
                done_counts[i] += int(done)
                if completed[i] < args.steps:
                    dispatch(i)
                else:
                    waiting.remove(i)
        elapsed = time.monotonic()-start
        span = samples[first_sample:]
        row = dict(seeds=seeds, steps=sum(completed), worker_steps=completed,
                   seconds=round(elapsed,3), decisions_s=round(sum(completed)/elapsed,3),
                   cpu_mean_pct=round(sum(x["cpu_pct"] for x in span)/max(1,len(span)),2),
                   unexpected_episode_ends=sum(done_counts), started_s=start-started, ended_s=time.monotonic()-started)
        rounds.append(row)
        print("SAMPLE",row,flush=True)

    try:
        vec = SubprocVecEnv(width,spec)
        reset_worlds(worlds,True)
        sample(worlds)
        reset_worlds(next_worlds,False)
        sample(next_worlds)
    except (Exception, KeyboardInterrupt) as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(error,flush=True)
    finally:
        if vec:
            vec.close()
        stop.set()
        monitor.join()
        elapsed = time.monotonic()-started
        before = samples[0] if samples else None
        report = dict(width=width, kind=args.kind, wall_s=round(elapsed,3), resets=resets, windows=rounds,
                      spec=spec, initial=before, crashes=crashes, error=error,
                      peak_wsl_mib=max((x["wsl_used_mib"] for x in samples),default=0),
                      peak_rss_mib=max((x["rss_mib"] for x in samples),default=0),
                      min_available_mib=min((x["available_mib"] for x in samples),default=0),
                      swap_peak_mib=max((x["swap_mib"] for x in samples),default=0),
                      max_java=max((x["java"] for x in samples),default=0),
                      total_decision_s=round(sum(x["steps"] for x in rounds)/max(.001,sum(x["seconds"] for x in rounds)),3))
        (args.out/"resources.jsonl").write_text("".join(json.dumps(x)+"\n" for x in samples))
        (args.out/"result.json").write_text(json.dumps(report,indent=2)+"\n")
        print("RESULT",json.dumps(report),flush=True)
        return int(bool(error))


if __name__ == "__main__":
    raise SystemExit(main())

