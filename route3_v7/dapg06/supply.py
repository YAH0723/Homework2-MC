"""Reserve three logs and one stick for a sword, a pick and illumination."""
from student import Skills as Base, I,TASK_INDEX,vectorize
class Skills(Base):
    def __init__(self,task,deadline):
        super().__init__(task,deadline)
        self.spare_until=None
        self.spent=0
    def observe(self,b,a,m):
        super().observe(b,a,m)
        if a['log']>=2 and self.spare_until is None:
            self.spare_until=a['ticks']+1550
        if a['log']>b['log']:self.spent=0
        elif m=='chop':self.spent+=1
    def policy(self,obs,s):
        inp,bias,phase=super().policy(obs,s)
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
            if s['log']==2 and not s['planks'] and self.spare_until and s['ticks']<self.spare_until:
                collect()
        elif phase=='hunt' and s['wooden_sword'] and not s['wooden_pickaxe'] and s['table_near'] and s['stick']>=3:
            if s['planks']>=3:force('craft_pickaxe')
            elif s['log'] and self.history[-3:].count('craft_planks')<2:
                inp['mask'][I['craft_planks']]=obs['mask'][I['craft_planks']]
                force('craft_planks')
        elif phase=='tools':
            need=3+2*(s['stick']<3)+4*(not (s['table_near'] or s['crafting_table']))
            if s['planks']+4*s['log']<need:collect()
        return inp,bias,phase
