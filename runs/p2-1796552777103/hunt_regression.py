from math import cos, radians, sin
import json
from mc_rl.expert import Expert
from mc_rl.tasks import get_task

class ShoreCase(Expert):
    def _hazard_ahead(self, state, priv):
        return state["yaw"] in (51, 111)

expert = ShoreCase()
expert.reset(get_task("hunt"))
target_yaw = radians(43)
target = {"name": "Pig", "dx": -6*sin(target_yaw), "dy": 0, "dz": 6*cos(target_yaw)}
priv = {"entities": [target]}
state = {"wooden_sword": 1, "hand": "wooden_sword", "yaw": 51, "pitch": 0, "stuck": 0}
moves = [expert.hunt(state, priv)]
state["yaw"] = 111
moves.append(expert.hunt(state, priv))
state["yaw"] = 171
moves.extend(expert.hunt(state, priv) for _ in range(4))
assert moves == ["turn_right_big", "turn_right_big", "forward", "forward", "forward", "turn_left_big"]
expert.hunt_detour_steps = 3
expert.reset(get_task("hunt"))
assert expert.hunt_detour_steps == 0
print(json.dumps({"hazard_retarget_regression": moves}))

