"""H11 skill choices. Frozen H10b dispatch and safety arbitration."""
import sys
from pathlib import Path
ROOT11=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT11.parent/'V8-H10'))
from policy10b import *
import features11 as f11
from models11 import Heads
from camp import aim,turn
class Workshop11(ShaftCamp):
    def furnish(self,s,mask):
        # Preserve torch priority, exact placement geometry and failure counters.
        if not self.closed or s['coal'] or s['torch'] or s['air']<295 or s['life']<10:
            return super().furnish(s,mask)
        op=self.select11('work',f11.work(s,self.placed))
        if op and mask[I[op]]:
            item={'place_table':('crafting_table',-1),'place_furnace':('furnace',0)}.get(op)
            if item and item[0] not in self.placed and self.tries[item[0]]<3:
                name,x=item
                yaw,pitch=aim(s,x,0,1)
                if abs((s['yaw']-yaw+180)%360-180)>2 or abs(s['pitch']-pitch)>2:
                    # The item is learned. Rotation is a geometric subcommand.
                    return self.act('turn_right','camp_aim_'+name,[turn(s,yaw,pitch),{}])
                self.tries[name]+=1
                self.commit11(op)
                return self.act(op,'camp_place_'+name,[{'place':name},{}])
            if op=='equip_pickaxe' and s['hand']=='wooden_pickaxe' and self.tries['stow']<2:
                self.tries['stow']+=1;self.commit11(op)
                return self.act(op,'camp_stow')
            if op in ('craft_planks','craft_table','craft_furnace','smelt_meat'):
                ok=not (op=='craft_table' and ('crafting_table' in self.placed or s['crafting_table'])
                     or op=='craft_furnace' and ('furnace' in self.placed or s['furnace'])
                     or op=='smelt_meat' and ('furnace' not in self.placed or s['hand'] in ('wooden_pickaxe','wooden_sword')))
                if ok and self.tries[op]<(32 if op=='smelt_meat' else 5):
                    self.tries[op]+=1;self.commit11(op)
                    return self.act(op,'camp_'+op)
        return super().furnish(s,mask)

class Controller11(Controller10b):
    def __init__(self,planner=None):
        super().__init__(planner=planner)
        self.extra=Heads()
        self.path11=f11.Trail()
        self.camp=Workshop11()
        self.mine.camp=self.camp
        self.camp.select11=self.select11
        self.camp.commit11=self.commit11
        self.note11={}
    def observe(self,s,b,m):
        super().observe(s,b,m)
        self.path11.step(s,b,m)
    def select11(self,head,x):
        if head not in self.extra.groups:return
        op,p=self.extra.predict(head,x)
        self.note11=dict(task=head,op=op,p=p,taken=False,why='confidence')
        if p>=f11.CONF[head]:
            self.note11['why']='guard'
            return op
    def commit11(self,op):
        assert op==self.note11['op']
        self.note11.update(taken=True,why='model')
    def execute(self,k,obs,s):
        self.note11={};self.before11=None
        inp,bias,phase=base=super().execute(k,obs,s)
        if self.note11 or self.low_status.get('taken') or self.override or self.camp.cmd is not None:return base
        if not self.safe10(s) or k in ('shelter','workshop','tools'):return base
        # The old controller identifies the skill currently in effect. Within each
        # option the proposed action and its bias are deliberately NOT model inputs.
        reason=self.reason;h=self.path11;img=obs['pov']
        if reason in f11.MEMORY:
            key=f11.MEMORY[reason];target=self.mem.data.get(key)
            if not target:return base
            op=self.select11('recall',f11.recall(s,key,target,h,img))
        elif reason in f11.TRAVEL:
            op=self.select11('walk',f11.walk(s,reason,h,img))
        elif reason in f11.CHASE and k=='hunt' and self.chasing and self.sensed and not self.misses and not self.pickup and self.cache and self.cue in ('coat','bird','pink'):
            op=self.select11('hunt',f11.hunt(s,self.cache,self.cue,h))
            if op=='attack' and (s['hand']!='wooden_sword' or not inp['mask'][I['attack']]):return base
            if op in f11.WALK and self.rim_side:return base
        elif reason in ('mine_drift','mine_stairs') and self.trial and self.mine.steps and self.mine.cut is None:
            # The excavation state machine leaves the pitch waypoint queued until
            # reached. Do not advance, cut, or consume a brake with this model.
            dest=self.mine.steps[0]
            if type(dest)!=int or abs(s['pitch']-dest)<=7.6:return base
            op=self.select11('pitch',f11.pitch(s,self.mine.mode,h))
            if op and self.history[-4:]==[op]*4:return base
        else:return base
        if not op or not obs['mask'][I[op]] or not inp['mask'][I[op]] or int(inp['mask'].sum())<2:return base
        if op in f11.WALK and max(h.block,h.field)>=3:return base
        self.before11=inp['mask'].copy()
        inp['mask'][:]=False;inp['mask'][I[op]]=True
        self.commit11(op)
        # Keep memory tags consistent with the executed move, not the old proposal.
        if reason in ('remember_turn','remember_tree'):
            self.reason='remember_turn' if op in f11.TURN else 'remember_tree'
        elif self.note11['task']=='hunt':
            self.reason=('strike' if op=='attack' else 'draw_sword' if op=='equip_sword' else
                         'pursue' if op in f11.WALK else 'aim')
        return base
