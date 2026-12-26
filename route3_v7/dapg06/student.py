"""Student subgoal selection uses only time, memory, own inventory and standard observations."""
import numpy as np
from mc_rl.tasks import TASK_INDEX
from mc_rl.macros import MACROS
from mc_rl.features import vectorize
from vision3 import net
import roof,torch
I={k:i for i,k in enumerate(MACROS)}
def lava(rgb):
    r,g,b=rgb[50:122,12:116].astype(np.float32).transpose(2,0,1)
    orange=(r>185)&(g<160)&(g>42)&(b<69)&(r>g*1.46)&(g>b*1.65)
    return bool(orange.sum()>=55 and orange.sum(axis=1).max()>=6)
from cap_review import sky_gap
from day import Day
import mine

class Skills:
    def __init__(self,task,deadline):
        self.task=task; self.deadline=deadline
        self.phase='';self.entry=None;self.dug=False;self.food=False;self.used=set()
        self.history=[];self.ever_held=False
        self.roof=np.load('roof.npy')
        self.net=net()
        self.net.load_state_dict(torch.load('sight3.pt',map_location='cpu',weights_only=True))
        self.net.eval()
        self.watch=0;self.aim=None;self.track=0;self.avoid=0;self.danger=False
        self.failed_caps=0;self.stable=0;self.had_table=False
        self.roof_verified=False;self.inspect=0;self.gap=False;self.depth=0.
        self.day=Day()
    def observe(self,before,after,act):
        self.day.observe(before,after,act)
        self.history.append(act)
        self.ever_held|=after['hand']=='wooden_sword'
        if act=='dig_down':self.dug=True
        self.stable=self.stable+1 if abs(before['y']-after['y'])<.02 else 0
        self.had_table |= act=='place_table' and after['crafting_table']<before['crafting_table']
        if act=='seal_above':
            if after['sealed']>before['sealed']:self.inspect=2
            else:self.failed_caps+=1
        self.watch=4 if act=='attack' else max(0,self.watch-1)
        self.food|=after['meat']>0
    def policy(self,obs,s):
        t=s['ticks']
        self.danger=lava(obs['pov']) if not s['sealed'] else False
        self.avoid=max(0,self.avoid-1)
        if self.danger:self.avoid=4
        stable=self.stable>0 and abs(round(s['y'])-s['y'])<.06
        ready_ground=stable and (s['sky']>.5 or t>=self.deadline+160)
        if self.task=='shelter' or self.phase=='shelter' or (self.task=='survive_day' and t>=self.deadline and not self.avoid and s['air']>=295 and not getattr(self,'swimming',False) and (ready_ground or t>=self.deadline+320)):
            phase='shelter'
        elif self.task=='survive_day' and hasattr(self,'select_day'):
            phase=self.select_day(obs,s)
        elif self.task=='hunt' or (self.task!='torch' and not self.food and (t<5500 or s['torch'] or t>=10000)):phase='hunt'
        elif s['coal'] and not s['torch']:phase='torch'
        elif not s['wooden_pickaxe'] and not s['torch']:phase='tools'
        elif not s['torch']:phase='torch'
        else:phase='survive_day'
        if phase!=self.phase:
            self.entry=dict(s);self.phase=phase
        # The shelter lesson begins on the current ground, rather than the spawn elevation.
        inp=dict(s)
        if phase=='shelter':
            inp['dy']=s['y']-self.entry['y']
            inp['dist']=np.hypot(s['x']-self.entry['x'],s['z']-self.entry['z'])
            inp['ticks']=min(2399,t-self.entry['ticks'])
            self.depth=-inp['dy']
            self.gap=sky_gap(obs['pov'],s['pitch'])
            if self.inspect:
                if self.gap or s['sky'] or self.depth<2 or abs(s['pitch']+70)>5 or not s['sealed']:
                    self.inspect=0
                    self.failed_caps+=1
                else:
                    self.inspect-=1
                    if not self.inspect:
                        self.roof_verified=True
                        self.failed_caps=0
            if self.roof_verified and (self.gap or s['sky'] or self.depth<2):
                self.roof_verified=False;self.failed_caps+=1
            if not self.roof_verified:
                # Hide unconfirmed placements only from our local skill classifier.
                inp['sealed']=0.
                s=inp
        vec=vectorize(inp,TASK_INDEX[phase])
        mask=obs['mask'].copy()
        bias=np.zeros(len(mask),np.float32)
        def block(*names):
            for name in names:mask[I[name]]=False
        def add(name,x):bias[I[name]]+=x
        if s['wooden_sword']:block('craft_sword')
        if s['wooden_pickaxe']:block('craft_pickaxe')
        if s['table_near'] or s['crafting_table']:block('craft_table')
        if s['table_near']:block('place_table')
        if s['stick']>=3 or (s['stick']>=1 and phase=='hunt'):block('craft_stick')
        if phase=='hunt':
            block('craft_pickaxe','dig_down','seal_above')
            if not s['wooden_sword']:
                block('attack')
                have_table=bool(s['crafting_table'] or s['table_near'])
                need=2+2*(not s['stick'])+4*(not have_table)
                if s['planks']+s['log']*4 < need:
                    block('craft_table','craft_stick','craft_planks')
                else:
                    if s['planks']<need:add('craft_planks',8.)
                    elif not s['stick']:add('craft_stick',8.)
                    elif not have_table:add('craft_table',8.)
                    elif s['crafting_table'] and not s['table_near'] and self.history[-3:].count('place_table')<2:add('place_table',6.)
                    elif s['table_near']:add('craft_sword',9.)
            if s['wooden_sword']:
                block('craft_planks','craft_table','craft_stick','place_table')
                if s['hand']!='wooden_sword':add('equip_sword',7.)
                else:
                    add('attack',1.2)
                    add('chop',-5.)
                    if 'attack' in self.history[-4:]:
                        add('attack',.6)
                        add('forward',.75)
                        add('turn_right_big',-1.);add('turn_left_big',-1.)
                    if self.history[-2:]==['attack']*2:
                        add('attack',-2.2);add('forward',1.)
            else:
                add('craft_sword',1.6)
                if s['planks']+s['log']*4>=8 and not s['crafting_table'] and not s['table_near']:
                    add('craft_planks',1.2);add('craft_table',.8)
        if phase=='tools':add('craft_pickaxe',1.5)
        if phase=='shelter':
            if s['sealed'] and not s['sky']:block('dig_down','seal_above','chop')
            if s['hand']=='wooden_pickaxe':add('equip_pickaxe',1.)
        if s['meat'] and s['food']<17:
            add('equip_meat',7.);add('eat',7.)
        if s['air']<250:add('forward_jump',6.)
        if len(self.history)>=6 and sum(m.startswith('turn_') for m in self.history[-6:])>=5:
            add('turn_left_big',-1.5);add('turn_right_big',-1.5)
        self.aim=None;self.scale=1.
        if phase=='hunt' and s['hand']=='wooden_sword' and s['air']>=290:
            score,col,row,dist=self.sighting
            self.aim=[round(score,3),col,row,round(dist,2)]
            ready=s['hand']=='wooden_sword'
            confident=score>=(.87 if self.watch or self.track else .955)
            self.track=max(0,self.track-1)
            if confident and (ready or (dist<4 and not s['log'] and not s['planks'])):
                self.track=2
                self.scale=.30
                u=(col-15.5)*4;v=(row-15.5)*4
                tol=6 if dist<2.45 else 4.4
                if abs(u)>tol and abs(u)>=abs(v)*.85:
                    add('turn_right' if u>0 else 'turn_left',6.)
                elif abs(v)>tol and -60<s['pitch']<70:
                    add('look_down' if v>0 else 'look_up',6.)
                elif dist<=2.8:
                    add('attack',7.)
                    if self.history[-2:]==['attack']*2:add('forward',8.)
                else:
                    add('forward_jump' if s['stuck']>=2 else 'forward',6.)
            elif self.watch:
                add('forward',2.8)
        if phase=='shelter' and s['air']>=290:
            self.scale=.22
            scores=roof.inputs(vec)[0]@self.roof
            bias[:]=-4.
            bias[[26,27,14]]=scores*2.3+4.
            if self.depth<2 or (self.depth<2.75 and self.history[-4:].count('dig_down')<3 and not self.failed_caps):block('seal_above')
            if self.inspect:
                bias[I['sneak']]=25.
                block('dig_down','seal_above','chop')
            elif not self.roof_verified and mask[I['seal_above']]:
                # Each placement rotates by 90 degrees, preserving a bad diagonal.
                # Reorient toward the wall normal, using only observed yaw and inventory.
                error=(s['yaw']+45)%90-45
                if abs(error)>7.55 and self.history[-3:].count('turn_left')+self.history[-3:].count('turn_right')<3:
                    bias[I['turn_left' if error>0 else 'turn_right']]=20.
                elif self.failed_caps>=3 and self.history[-1:]==['seal_above'] and self.failed_caps%4==3:
                    bias[I['back']]=18.
                elif self.failed_caps:
                    bias[I['seal_above']]=18.
            if inp['dy']<=-4.95:block('dig_down')
            if s['sealed'] and not s['sky']:block('dig_down','seal_above')
            if not self.inspect and not s['sealed'] and not mask[26] and not mask[27]:
                bias[I['chop']]=3.
            if s['meat'] and s['food']<17:
                add('equip_meat',17.);add('eat',17.)
        op,scores=self.day.plan(s,obs['pov'],vec,self.history,phase)
        if phase!='shelter':
            block('dig_down','seal_above','place_torch','craft_furnace','place_furnace','smelt_meat')
            if phase in ('tools','torch'):
                block('craft_sword','equip_sword','attack')
                if phase=='tools':
                    if not op:block('craft_table','craft_planks','craft_stick','place_table')
                    if s['hand']=='wooden_pickaxe' and not s['wooden_pickaxe']:add('equip_pickaxe',4.)
                else:
                    block('craft_table','place_table','craft_pickaxe')
                    if s['hand']=='wooden_pickaxe':block('equip_pickaxe')
                    if not s['coal']:block('craft_planks','craft_stick')
                    add('sneak',-5.)
            if s['torch']:block('craft_torch')
        else:
            block('place_torch','craft_torch')
            if self.roof_verified and (s['torch'] or s['coal'] or self.day.pending):
                _,scores=mine.scan(self.day.model,obs['pov'],vec)
                op=self.day.lighting(s,float(obs['pov'].mean()),scores)
                if op in ('place_torch','craft_torch'):mask[I[op]]=obs['mask'][I[op]]
                if self.day.lit and s['food']<17 and s['meat']:op=None
        if scores is not None:
            bias+=np.clip(scores,-6,6)*.65
            self.scale=.60 if phase=='torch' else self.scale
        if op and mask[I[op]]:
            self.scale=.22
            bias[I[op]]=22.
        if self.danger:
            self.scale=.15
            block('sprint_jump','forward_jump','forward','dig_down','chop')
            bias[:]=0
            add('turn_right_big',8.)
            self.watch=self.track=0
        elif self.avoid:
            block('sprint_jump','forward_jump','dig_down')
            if self.avoid>=2:add('turn_right_big',8.)
        assert mask.any()
        return dict(vec=vec,pov=obs['pov'],mask=mask),bias,phase
