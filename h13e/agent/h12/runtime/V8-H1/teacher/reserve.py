from supply import Skills as Initial
from student import I

class Skills(Initial):
    def policy(self,obs,s):
        inp,bias,phase=super().policy(obs,s)
        # The base hunt mask suppresses crafting a pick. Lift only that
        # local constraint, only at the table with one spare torch stick.
        if (phase=='hunt' and s['wooden_sword'] and not s['wooden_pickaxe']
            and s['stick']>=3 and s['planks']>=3 and s['table_near']
            and not self.avoid and s['air']>=285 and obs['mask'][I['craft_pickaxe']]
            and self.history[-4:].count('craft_pickaxe')<2):
            inp['mask'][I['craft_pickaxe']]=True
            bias[I['craft_pickaxe']]=35.
            self.scale=.22
        return inp,bias,phase
