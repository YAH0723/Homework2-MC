from types import SimpleNamespace
import json
import numpy as np
import torch
from mc_rl.expert import Expert
from mc_rl.imitation import evaluate_bc
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
from mc_rl.tasks import get_task

e=Expert()
e.reset(get_task("shelter"))
water=BLOCK_CODES["water"]
grid=np.full(GRID_CELLS, water, dtype=np.int8)
grid[grid_index(5,-1,0)]=BLOCK_CODES["sand"]
grid[grid_index(5,0,0)]=BLOCK_CODES["air"]
grid[grid_index(5,1,0)]=BLOCK_CODES["air"]
state={"air":300.0,"x":0.0,"y":63.0,"z":0.0,"yaw":0.0,"pitch":0.0,"food":20.0,"meat":0}
mem=SimpleNamespace(spawn=(0,63,0))
assert e.act(state,{"grid":grid},mem,None)=="turn_left_big"
assert e.water_escape and e.spawn_in_water
e.reset(get_task("shelter"))
open_water=np.full(GRID_CELLS,water,dtype=np.int8)
state.update(yaw=45.0)
assert e.act(state,{"grid":open_water},mem,None)=="forward_jump"
assert e.escape_heading==45.0
state.update(yaw=105.,air=272.)
assert e.act(state,{"grid":open_water},mem,None)=="turn_left_big"
for y in (-1,0,1):
    open_water[grid_index(0,y,0)]=BLOCK_CODES["air"]
state["air"]=300.
assert e._escaping_water(state,{"grid":open_water})
assert not e._escaping_water(state,{"grid":open_water}) and e.escape_heading is None

e.reset(get_task("tools"))
tracker = SimpleNamespace(events={"table_placed":1})
state = {"stick":6,"planks":5,"crafting_table":1,"wooden_sword":0,"wooden_pickaxe":1,"table_near":1,
         "log":0,"hand":"air"}
actions = [e.craft_chain(state,want_tools=True,tracker=tracker,sword_first=True)]
assert actions == ["place_table"]
assert e.craft_chain(dict(state, planks=1),want_tools=True,tracker=tracker,sword_first=True) is None
state["crafting_table"] = 0
actions.append(e.craft_chain(state,want_tools=True,tracker=tracker,sword_first=True))
state["wooden_sword"] = 1
actions.append(e.craft_chain(state,want_tools=True,tracker=tracker,sword_first=True))
assert actions == ["place_table","craft_sword","equip_sword"], actions

e.reset(get_task("eat"))
state = {"air": 300., "x": -118.7, "z": 229.3, "dy": 0., "yaw": 165.,
         "pitch": 0., "food": 20., "meat": 1., "stuck": 75., "hand": "wooden_sword"}
priv = {"ray": {"hit": "block", "type": "dirt", "distance": 0.32}}
assert e.act(state, priv, mem, None) == "chop"
assert e.act(dict(state, stuck=0.), priv, mem, None) == "sprint_jump"
assert e.act(dict(state, food=19.), priv, mem, None) == "equip_meat"
assert e.act(dict(state, food=19., hand="beef", beef=1.), priv, mem, None) == "eat"
e.turn_dir = -1
e._hazard_ahead = lambda *_: True
assert e.sprint_jump(state, priv) == "turn_left_big"


class Stub(torch.nn.Module):
    def forward(self,obs):
        return torch.tensor([[0.,1.]]).expand(len(obs["vec"]),-1),None
data={"vec":np.zeros((100,1)), "pov":np.zeros((100,1,1,3),dtype=np.uint8),
      "mask":np.ones((100,2),bool),"labels":np.array([0]*99+[1])}
model=Stub()
no_support=evaluate_bc(model,data,np.array([0]),"cpu")
with_support=evaluate_bc(model,data,np.array([99]),"cpu")
assert no_support["val_rare_acc"] is None and no_support["val_rare_samples"]==0
assert with_support["val_rare_acc"]==1. and with_support["val_rare_samples"]==1
print(json.dumps({"craft":actions,"rare_no_support":no_support,"rare_one_sample":with_support}))

