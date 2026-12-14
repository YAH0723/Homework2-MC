"""Controlled real-game test. Preset tools/food/terrain, never student training data."""
import argparse,json,time,hashlib,shutil
from pathlib import Path
from minerl.herobraine.hero import handlers
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper
from mc_rl.privileged import _build_handlers
from scripts.collect_route3 import NativeEnv,archive,save,sha

grid,entities,ray=_build_handlers()
class MiningFixture(SurviveDayEnvSpec):
    def create_observables(self):return super().create_observables()+[grid(),entities(),ray()]
    def create_agent_start(self):
        items=[('wooden_pickaxe',1),('wooden_sword',1),('log',24),('planks',12),('stick',8),('crafting_table',1),('beef',4)]
        return [handlers.AgentStartPlacement(x=.5,y=70,z=.5,yaw=0,pitch=0),handlers.SimpleInventoryAgentStart([dict(type=k,quantity=v) for k,v in items]),handlers.StartingFoodAgentStart(food=18)]
    def create_server_decorators(self):
        return [handlers.DrawingDecorator('''
          <DrawCuboid x1="-12" y1="56" z1="-12" x2="16" y2="77" z2="24" type="air"/>
          <DrawCuboid x1="-12" y1="56" z1="-12" x2="16" y2="68" z2="24" type="stone"/>
          <DrawCuboid x1="-12" y1="69" z1="-12" x2="16" y2="69" z2="24" type="dirt"/>
          <DrawCuboid x1="0" y1="68" z1="4" x2="0" y2="68" z2="7" type="coal_ore"/>
          <DrawCuboid x1="0" y1="64" z1="13" x2="0" y2="65" z2="14" type="coal_ore"/>
        ''')]
    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=True,start_time=0),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=True)]

class DiagnosticEnv(NativeEnv):
    def reset(self,*args,**kwargs):
        result=super().reset(*args,**kwargs)
        self.expert.mining_camp.phase='site'
        self.idle=0
        return result
    def step(self,action):
        obs,reward,done,info=super().step(action)
        camp=self.expert.mining_camp
        self.idle=self.idle+1 if info['macro']=='sneak' else 0
        emergency_done=camp.phase=='emergency' and camp.emergency.closed
        if camp.phase=='failed' or (self.idle>32 and not emergency_done) or (camp.phase=='wait' and camp.closed):
            done=True;info['diagnostic_stop']=camp.phase;info['episode']=self.episode_summary(False)
        return obs,reward,done,info

class ThickSoilFixture(MiningFixture):
    def create_server_decorators(self):
        return [handlers.DrawingDecorator('''
          <DrawCuboid x1="-12" y1="56" z1="-12" x2="16" y2="77" z2="24" type="air"/>
          <DrawCuboid x1="-12" y1="56" z1="-12" x2="16" y2="64" z2="24" type="stone"/>
          <DrawCuboid x1="-12" y1="65" z1="-12" x2="16" y2="69" z2="24" type="dirt"/>
          <DrawCuboid x1="0" y1="64" z1="7" x2="0" y2="64" z2="10" type="coal_ore"/>
          <DrawCuboid x1="0" y1="64" z1="13" x2="0" y2="65" z2="14" type="coal_ore"/>
        ''')]

class NightNoCoalFixture(MiningFixture):
    def create_server_decorators(self):
        return [handlers.DrawingDecorator('''
          <DrawCuboid x1="-12" y1="56" z1="-12" x2="16" y2="77" z2="24" type="air"/>
          <DrawCuboid x1="-12" y1="56" z1="-12" x2="16" y2="69" z2="24" type="dirt"/>
        ''')]
    def create_server_initial_conditions(self):
        return [handlers.TimeInitialCondition(allow_passage_of_time=True,start_time=12960),handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=True)]

class NightDiagnosticEnv(DiagnosticEnv):
    def reset(self,*args,**kwargs):
        result=super().reset(*args,**kwargs)
        # Server starts at 12960. Its night begins 40 real ticks after reset;
        # shift only this diagnostic trigger, leaving time/state accounting intact.
        self.expert.mining_camp.night_tick=40
        return result
    def step(self,action):
        obs,reward,done,info=super().step(action)
        if self.expert.mining_camp.emergency.closed and self.mem.ticks>=1600:done=True
        return obs,reward,done,info

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    group=parser.add_mutually_exclusive_group();group.add_argument('--thick-soil',action='store_true');group.add_argument('--night-no-coal',action='store_true');args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    spec=(NightNoCoalFixture if args.night_no_coal else ThickSoilFixture if args.thick_soil else MiningFixture)(world_seed=88770,resolution=(128,128))
    env=(NightDiagnosticEnv if args.night_no_coal else DiagnosticEnv)(lambda seed:SurviveDayWrapper(spec.make(),action_repeat=8),record=True,pov_size=128)
    src=args.out/'source';src.mkdir()
    root=Path(__file__).resolve().parents[1]
    for p in (root/'mc_rl').glob('*.py'):shutil.copy2(p,src/p.name)
    save(args.out/'manifest.json',dict(controlled=True,training_data=False,natural_spawning=True,hunger_enabled=True,initial_food=18,initial_raw_meat=4,night_no_coal=args.night_no_coal,soil_layers=5 if args.thick_soil else 1,preset='near-night dirt without coal' if args.night_no_coal else 'tools,food,flat stone/dirt and coal at a known coordinate; controller receives only normal filtered observations',hashes={p.name:sha(p) for p in src.glob('*.py')}))
    try:
        archive(dict(task='survive_day',seed=88770,steps=1800,split='diagnostic'),env,args.out/'episode')
        save(args.out/'camp_result.json',env.expert.mining_camp.info())
    finally:env.close()

if __name__=='__main__':main()
