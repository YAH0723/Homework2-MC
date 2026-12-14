"""Replay only the motion feedback using the actual recorded edges, no hidden grid reconstruction."""
from pathlib import Path
import json, math
import numpy as np
from mc_rl.teacher_navigation import Navigator
from mc_rl.privileged import GRID_CELLS
from mc_rl.features import HORIZONTAL_MOVES

source = next((Path(__file__).resolve().parent.parent/"day-nav-02/run").glob("0*/trace.jsonl"))
for kind in ("pickup", "scout"):
    n = Navigator()
    # observe() accepts local terrain; only the origin enters this detector. No paths
    # are solved in this check. The paths and coordinates come from the old trace.
    priv = dict(grid=np.zeros(GRID_CELLS,dtype=np.int8))
    count = 0
    for row in map(json.loads, source.open()):
        a, b = row["before"], row["after"]
        nav = row["audit"]["navigation"]
        if nav.get("kind") != kind or not nav.get("path") or row["executed"] not in HORIZONTAL_MOVES:
            continue
        count += 1
        n.edge = (tuple(math.floor(a[k]) for k in "xyz"),tuple(nav["path"][0]))
        n.goal = (nav["kind"],*map(math.floor,nav["goal"]))
        n.observe(b,priv,row["executed"])
        if n.note.get("replan") == "route_cycle":
            skipped = n.note["skipped"]
            assert b["stuck"] == 0 and n.avoid[skipped] > b["ticks"]
            assert n.plan(b,nav["kind"],nav["goal"],.85 if kind=="pickup" else .6) is None
            print(dict(row=row["row"],ticks=b["ticks"],edge_moves=count,goal=skipped,until=n.avoid[skipped],stuck=b["stuck"]))
            break
    else:
        raise AssertionError("Failed to catch the actual overshoot cycle")
