"""Standard-observation adapter. No training runner, seed, lab or reward input."""
from pathlib import Path
from collections import deque
import sys
import torch

ROOT=Path(__file__).resolve().parent.parent.parent/'V8-H1'/'teacher'
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from control import Controller as Skills
from student import MACROS
from mc_rl.features import EpisodeMemory,snapshot,pov_array,vectorize
from mc_rl.macros import student_mask
from mc_rl.models import load_checkpoint,to_tensors
from mc_rl.tasks import TASK_INDEX
from survive_day.wrappers import action_for_repeat

class Student:
    pov_size=128
    def __init__(self):
        self.view=None
        self.model=load_checkpoint(str(ROOT/'round3.pt'),'cpu')[0].eval().requires_grad_(False)
    def reset(self,view,raw):
        self.view=view
        self.repeat=int(getattr(view,'action_repeat',1))
        if self.repeat not in (1,2,4,8):raise ValueError('Expected a divisor of eight')
        self.brain=Skills('survive_day',11600)
        self.mem=EpisodeMemory()
        self.mem.observe(snapshot(raw))
        self.queue=deque()
        self.previous=self.place=None
        self.rng=torch.Generator().manual_seed(18)
        self.placed=set()
    def finish(self,raw):
        m=self.mem
        m.decisions+=1
        m.last_macro=self.name
        old=self.previous
        cur=snapshot(raw,m)
        if cur['crafting_table']>old['crafting_table'] and self.name!='craft_table':
            m.table_pos=None
        if self.name=='place_table' and 'crafting_table' in self.placed:m.place_table(old)
        if self.name=='place_furnace' and 'furnace' in self.placed:m.place_furnace(old)
        if self.name=='seal_above' and self.placed.intersection(('dirt','cobblestone')):m.sealed+=1
        self.placed.clear()
        m.outcomes.update(self.name,old,cur)
        m.observe(cur)
        self.brain.observe(old,snapshot(raw,m),self.name)
    @torch.inference_mode()
    def __call__(self,observation,env):
        if self.view is not env:self.reset(env,observation)
        # Placement consumption can be reported several observations after
        # the one-shot command. Observe that same 8-tick window, never the next macro.
        if self.place:
            item,before,until=self.place
            if snapshot(observation,self.mem)[item]<before:
                self.placed.add(item)
                self.place=None
            elif self.mem.ticks>=until or not self.queue:
                self.place=None
        if not self.queue:
            if self.previous is not None:self.finish(observation)
            s=self.previous=snapshot(observation,self.mem)
            obs=dict(vec=vectorize(s,TASK_INDEX['survive_day']),mask=student_mask(s),
                     pov=pov_array(observation,self.pov_size))
            inp,bias,phase=self.brain.policy(obs,s)
            logits,_=self.model(to_tensors({k:inp[k][None] for k in ('vec','mask','pov')},'cpu'))
            p=(logits*self.brain.scale+torch.as_tensor(bias)).softmax(-1)
            a=int(torch.multinomial(p,1,generator=self.rng).item())
            assert obs['mask'][a] and inp['mask'][a]
            self.name=MACROS[a]
            for cmd in self.brain.mine.expand(self.name,s,8):
                for i in range(8//self.repeat):
                    self.queue.append(action_for_repeat(cmd,first=(i==0)))
        action=env.action_space.no_op()
        action.update(self.queue.popleft())
        item=action.get('place')
        if item and item!='none':self.place=(item,snapshot(observation,self.mem)[item],self.mem.ticks+8)
        self.mem.ticks+=self.repeat
        return action

agent=Student()
