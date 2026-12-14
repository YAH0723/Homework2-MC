"""Controlled, flat MockSurviveEnv after crafting. No real world or demo data."""
import numpy as np
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.privileged import GRID_CELLS, GRID_MIN, GRID_MAX, grid_index, BLOCK_CODES

class Road(MockSurviveEnv):
    def reset(self):
        super().reset()
        self.inv.update(log=12,wooden_pickaxe=1,wooden_sword=1,stick=1)
        self.yaw, self.pitch = 0., 15.
        self.trees=[]
        self.animals=[[.5,9.,'Sheep',10.]] if self.seed==86243 else []
        return self._obs()

class Flat(TaskEnv):
    def expert_action(self):
        # The mock does not emit block grids. Supply flat mock ground only.
        grid=np.ones(GRID_CELLS, dtype=np.int8)
        for x in range(GRID_MIN[0],GRID_MAX[0]+1):
            for z in range(GRID_MIN[2],GRID_MAX[2]+1):
                grid[grid_index(x,-1,z)] = BLOCK_CODES["dirt"]
        self.priv["grid"]=grid
        return super().expert_action()

for cls in [Flat,TaskEnv]:
    for seed in [86243,86244]:
        teacher=Expert(seed)
        env=cls(lambda seed: Road(seed=seed),expert=teacher)
        try:
            obs=env.reset('survive_day',seed)
            print('mock',cls.__name__,'sheep' if env.base.animals else 'no animals')
            events=[]
            for i in range(18):
                tick=env.mem.ticks
                action=env.expert_action()
                viewed=[q["name"] for q in teacher.sight.audit.get('entities',[])]
                phase=teacher.day_stage
                obs,reward,done,info=env.step(action)
                events.append(phase)
                print(tick,phase,teacher.day_reason,viewed,info["macro"],env.state['meat'])
                assert teacher.day_reason not in ('stock_food','scout_food')
                assert teacher.focus==phase
                if teacher.nav.note.get("hunt_collected"): print("confirmed",teacher.nav.note["hunt_collected"])
                if env.state['meat'] and phase=='coal':break
            assert events[0]=='coal'
            if seed==86243:
                assert 'food' in events and events[-1]=='coal' and env.state['meat']>=1
            else:
                assert 'food' not in events
        finally:
            env.close()
