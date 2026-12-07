from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from official import to_plain
from mc_rl.render import save_replay

episode = {"life": np.array([20.0]), "food": np.int64(20)}
trace = [{"ticks": np.int32(0)}]
with TemporaryDirectory() as directory:
    p = save_replay(directory, "scalars", dict(frames=np.zeros((1, 64, 64, 3), dtype=np.uint8),
                                                trace=to_plain(trace), episode=to_plain(episode), seed=2041))
    with np.load(p, allow_pickle=False) as saved:
        meta = json.loads(str(saved["meta"]))
        assert meta["episode"] == {"life": 20.0, "food": 20}
        assert meta["trace"] == [{"ticks": 0}]
print("Replay serialization regression check passed")
