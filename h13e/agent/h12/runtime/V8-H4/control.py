"""H4 high level dispatch. No seed or teacher policy in the decision interface."""
from pathlib import Path
import sys,random
ROOT=Path(__file__).resolve().parent
ORIG=ROOT.parent/'V8-H1'/'teacher'
sys.path[:0]=[str(ROOT/'skills'),str(ORIG),str(ORIG/'runtime'),str(ROOT.parent/'V8-H3')]
import forest,student,probe,excavate,camp,field,rescue,joint
for module in (forest,student,probe,excavate,camp,field,rescue,joint):
    assert Path(module.__file__).resolve().parent==ROOT/'skills',module
from student import I,MACROS
from hunt import update
from options import Options,NAMES
SAFETY=('pit_','swim_','surface','shore','dry_','camp_escape','edge_','clear_','leave_lava','lava',
        'cactus','bank_','escape_','exit_','rim_','inspect_','fall_','break_spin','check_ground')
NAV=set(MACROS[:11])|{'sneak','sprint_jump','eat','equip_meat'}
CRAFT={'craft_table','craft_planks','craft_stick','place_table','craft_pickaxe','craft_sword'}
ALLOWED=dict(wood={'chop'},explore=set(),tools=CRAFT,resupply=CRAFT|{'chop'},
             hunt={'equip_sword','attack'},find_wall={'equip_pickaxe'},mine={'equip_pickaxe','chop'},
             coal_torch={'equip_pickaxe','chop','craft_torch','craft_stick','craft_planks'})

class Controller(forest.Skills):
    def __init__(self,task='survive_day',deadline=11600,mode='learned',planner=None):
        super().__init__(task,deadline)
        assert mode in ('learned','random','top','script')
        self.mode=mode
        self.planner=(planner or Options()) if mode in ('learned','top') else None
        if self.planner:self.planner.reset()
        self.random=random.Random(5921)
        self.intent=None;self.next_draw=0;self.override=''
    def stock_up(self,s):
        return self.intent in ('wood','resupply') and not (self.intent=='resupply' and s['log']*4+s['planks']>=9)
    def short(self,s,phase):
        return self.stock_up(s)
    def select_day(self,obs,s):
        k=self.intent;t=s['ticks']
        if k in ('shelter','workshop'):return 'shelter'
        if k in ('wood','resupply','tools'):
            if self.stock_up(s) or not s['wooden_sword']:return 'hunt'
            if s['wooden_pickaxe']==1 and s['table_near']:
                op='craft_stick' if s['stick']<3 else 'craft_pickaxe'
                if s['planks']<(2 if s['stick']<3 else 3):op='craft_planks'
                if self.history[-5:].count(op)<2:self.spare_recipe=op
            return 'tools'
        if k=='hunt':
            safe=not (self.danger or self.avoid or self.swimming or self.cactus or self.drop or self.deep or self.falling)
            if safe and s['air']>=295 and s['life']>6 and s['wooden_sword']:
                self.sensing(obs,s)
            elif self.chasing:self.finish(t,'safety')
            return 'hunt'
        if self.mining_start is None and s['wooden_pickaxe']:self.mining_start=t
        return 'torch' if s['wooden_pickaxe'] or k=='coal_torch' else 'survive_day'
    def sensing(self,obs,s):
        self.sighting=self.detect(obs['pov']);self.sensed=True
        if self.cue=='uncertain_gray' and self.chasing and self.animal_kind=='coat':
            self.finish(s['ticks'],'gray_veto',96);self.mem.forget('animal')
            self.resume=0;return
        update(self,s)
    def request(self,obs,s):
        if self.planner:
            r=self.planner.observe(obs['pov'],obs['vec'],obs['mask'],[s['x'],s['y'],s['z']])
            if self.mode=='top':r['skill']=r['candidate']
            return r
        assert self.mode=='random'
        if self.intent is None or s['ticks']>=self.next_draw:
            self.next_draw=s['ticks']+200
            return dict(skill=self.random.choice([k for k in NAMES if k!='resupply']))
        return dict(skill=self.intent)
    def policy(self,obs,s):
        self.decision=self.request(obs,s)
        return self.execute(self.decision['skill'],obs,s)
    def execute(self,k,obs,s):
        assert k in NAMES
        t=s['ticks'];self.override=''
        if k!=self.intent:
            if self.intent=='hunt':
                if self.chasing:self.finish(t,'option',0)
                self.sweep=0;self.recheck=None;self.resume=0;self.candidate=None;self.matches=0
            if self.intent=='mine' and self.probe is not None:
                self.mine.stop(self,s,'option');self.bail=[]
            if self.intent=='coal_torch':self.ore_track.clear()
            self.sectors=[];self.route=None;self.route_left=0
        self.intent=k
        # Never excavate a workshop without a verified lid. Finish the two-frame
        # inspection atomically. A closed room can safely hold a non-camp request.
        from repairs import flood_active
        if (self.camp.closed and k not in ('workshop','shelter')) or (not flood_active(self.field.rescue) and
            k=='workshop' and not self.camp.closed and self.camp.stage!='verify'):
            if s['air']>=295 and not self.took_hit and not self.swimming:
                self.override='roof_guard';self.reason='roof_guard';self.camp.cmd=None;self.mine.cut=None
                self.scale=.1
                m=obs['mask'].copy();m[:]=False;m[I['sneak']]=True
                return dict(obs,mask=m),m.astype('f')*50,'hold'
        inp,bias,phase=super().policy(obs,s)
        if self.reason.startswith(SAFETY):self.override='safety'
        elif k in ALLOWED:
            allowed=ALLOWED[k]|NAV
            mask=inp['mask']
            for j,op in enumerate(MACROS):
                if op not in allowed:mask[j]=False
            if not mask.any():
                mask[I['sneak']]=True;self.override='invalid'
        if self.reason=='camp_hold':self.override='await_workshop'
        assert not (inp['mask'] & ~obs['mask']).any()
        return inp,bias,phase
