"""Initial supplies for two workbenches, a sword, two picks and torch sticks."""
from student import Skills as Base, I,TASK_INDEX,vectorize

# Episode ticks, independent of action repeat. 90 seconds of the 4x replay.
WOOD_CUTOFF = 90 * 4 * 20
KIT_LOGS = 5
FULL_LOGS = 8

def initial_target(ticks):
    return FULL_LOGS if ticks < WOOD_CUTOFF else KIT_LOGS

def kit_started(s):
    return any(s[k] for k in ('wooden_sword','wooden_pickaxe','crafting_table','table_near','planks','stick'))

class Skills(Base):
    def __init__(self,task,deadline):
        super().__init__(task,deadline)
        self.spent=0
    def observe(self,b,a,m):
        super().observe(b,a,m)
        if a['log']>b['log']:self.spent=0
        elif m=='chop':self.spent+=1
    def stock_up(self,s):
        return (not kit_started(s) and s['log'] < initial_target(s['ticks'])
                and s['ticks'] < self.deadline)
    def policy(self,obs,s):
        inp,bias,phase=super().policy(obs,s)
        if phase=='hunt' and self.stock_up(s):
            inp['mask'][I['craft_planks']]=False
        if self.danger or self.avoid or s['air']<285 or phase not in ('hunt','tools'):return inp,bias,phase
        def force(k):
            if inp['mask'][I[k]]:
                self.scale=.2;bias[I[k]]=35.
        def collect():
            # Use V7's wood task embedding while short of material.
            inp['vec']=vectorize(s,TASK_INDEX['wood'])
            for k in ['craft_stick','craft_planks','craft_table','place_table','sneak','attack']:
                inp['mask'][I[k]]=False
            bias[I['chop']]+=1.05
            if self.history[-1:]==['chop'] and self.spent==0:
                # A trunk normally continues upward at the same horizontal position.
                force('look_up' if s['pitch']>-72 else 'chop')
            elif self.history[-2:]==['chop','look_up'] and not self.spent:force('chop')
            if self.spent>=4 and self.history[-3:]==['chop']*3:
                force('look_level' if abs(s['pitch'])>1 else 'turn_right_big')
        if phase=='hunt' and not s['wooden_sword'] and not s['wooden_pickaxe'] and not s['crafting_table'] and not s['table_near']:
            if self.stock_up(s):
                collect()
            elif (not kit_started(s) and s['log'] >= initial_target(s['ticks'])
                  and s['ticks'] < self.deadline and not getattr(self,'wet',False)
                  and not getattr(self,'falling',False)):
                force('craft_planks')
        elif phase=='hunt' and s['wooden_sword'] and not s['wooden_pickaxe'] and s['table_near'] and s['stick']>=3:
            if s['planks']>=3:force('craft_pickaxe')
            elif s['log'] and self.history[-3:].count('craft_planks')<2:
                inp['mask'][I['craft_planks']]=obs['mask'][I['craft_planks']]
                force('craft_planks')
        elif phase=='tools':
            need=3+2*(s['stick']<3)+4*(not (s['table_near'] or s['crafting_table']))
            if s['planks']+4*s['log']<need:collect()
        return inp,bias,phase
