from types import SimpleNamespace
import json
import numpy as np
from mc_rl.expert import Expert
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import get_task

class Probe(Expert):
    def go_home(self, state, mem):
        return "forward_jump"
    def get_sword(self, state, priv, tracker):
        return None
    def hunt(self, state, priv):
        return "attack"

expert = Probe()
expert.reset(get_task("hunt"))
grid = np.full(GRID_CELLS, BLOCK_CODES["air"], dtype=np.int8)
grid[grid_index(0, -1, 0)] = BLOCK_CODES["water"]
# V0 实测病例：空气暂时回满，但下一组拍仍下降，脚下水位未清除。
air_sequence = (284, 276, 268, 260, 300, 299, 291, 283, 275, 267, 259, 300)
actions = [expert.act({"air": air, "food": 20, "meat": 0}, {"grid": grid}, None, None) for air in air_sequence]
assert actions == ["forward_jump"] * len(air_sequence)
grid[grid_index(0, -1, 0)] = BLOCK_CODES["stone"]
dry = [expert.act({"air": 300, "food": 20, "meat": 0}, {"grid": grid}, None, None) for _ in range(2)]
assert dry == ["forward_jump", "attack"]
expert.act({"air": 280, "food": 20, "meat": 0}, None, None, None)
assert expert.water_escape
expert.reset(get_task("hunt"))
assert not expert.water_escape and expert.dry_steps == 0
assert expert.act({"air": 300, "food": 20, "meat": 0}, None, None, None) == "attack"
print(json.dumps({"historical_air_window_retained_escape": actions, "actions_on_dry_ground": dry}))

