import json
from pathlib import Path
import sys
from time import monotonic
import tkinter as tk

import numpy as np
from mc_rl.imitation import load_demos
from mc_rl.macros import MACRO_INDEX
from scripts.collect_human import Capture, CaptureWindow

kind = sys.argv[1]
root_dir = Path(__file__).resolve().parent
started = monotonic()
out = root_dir/f"capture-{kind}"
capture = Capture(out,kind,"wood",1741,source="engineering_smoke")
reason = "test_failure"
try:
    capture.start()
    root = tk.Tk()
    view = CaptureWindow(root,capture)
    root.update()
    assert view.image.width()==256 and len(view.buttons)==int(capture.observation["mask"].sum())
    invalid = next(i for i,v in enumerate(capture.observation["mask"]) if not v)
    assert invalid not in view.buttons
    view.entry.insert(0,str(invalid))
    view.on_entry(None)
    assert len(capture.rows["labels"]) == 0
    expected_pov = capture.observation["pov"].copy()
    commands=["forward","turn_right","forward_jump","turn_left","forward"]
    for name in commands:
        i = MACRO_INDEX[name]
        if name == "turn_right":
            view.entry.insert(0,str(i))
            view.on_entry(None)
        else:
            view.buttons[i].invoke()
        root.update()
        if hasattr(view,"error"):
            raise view.error
    reason = "engineering_stop"
    root.destroy()
finally:
    capture.close(reason)
data = load_demos([out/"demo.npz"])
assert data["pov"].dtype==np.uint8 and data["pov"].shape==(5,64,64,3)
assert data["vec"].dtype==np.float32
assert data["mask"].dtype==np.bool_
assert np.array_equal(data["pov"][0],expected_pov)
assert np.array_equal(data["labels"],[MACRO_INDEX[n] for n in commands])
assert np.all(data["mask"][np.arange(5),data["labels"]])
assert np.all(data["groups"]==1741)
meta = json.loads((out/"episode.json").read_text())
assert meta["source"]=="engineering_smoke" and meta["collector_truncated"]
assert meta["row_stop_exclusive"]==5
summary={"kind":kind,"runtime_s":round(monotonic()-started,2),"game_ticks":capture.env.mem.ticks,
         "rows":5,"actions":commands,"loaded_shapes":{k:list(v.shape) for k,v in data.items()},
         "actual_human_input":False,"seed":1741}
(out/"result.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary),flush=True)

