"""Replay measured movements through the detector only, without predicting a new trajectory."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from mc_rl.exit_planner import ExitPlanner


def inspect(segment):
    planner = ExitPlanner()
    planner.mode = "loop"
    teacher = SimpleNamespace(mem=SimpleNamespace(), step_note={})
    for row in segment['strides']:
        teacher.exit_origin = tuple(row['exit_origin'])
        teacher.mem.ticks = row['ticks']
        planner.branches.fork = tuple(row['fork'])
        edge = tuple(row['origin']), tuple(row['waypoint'])
        planner._track_return(teacher, row, edge)
        if 'return_cycle' in teacher.step_note:
            print('旧记录第', row['step'], '步后命中折返，暂避方向', edge)
            return row['step']
    raise RuntimeError(f"第 {segment['start']} 步开始的折返未识别")


if __name__ == '__main__':
    path = ROOT / 'evidence/coast/return-strides.json'
    for segment in json.loads(path.read_text(encoding='utf-8'))['segments']:
        inspect(segment)
