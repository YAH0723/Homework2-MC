"""Closed-loop controller using learned commands with independent safety arbitration."""
from pathlib import Path
import sys
ROOT10=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT10.parent/'V8-H9b'))
from policy9 import *
from plan10 import Plan10Mixin
from low import Low,tree_features,kit_features,THRESHOLDS
class Controller10(Plan10Mixin,Controller9):
    def __init__(self,planner=None):
        super().__init__(planner=planner)
        self.low=Low()
        self.low_status={}
    def safe10(self,s):
        return s['life']>=10 and s['air']>=295 and not any((self.danger,self.wet,self.drop,self.avoid,self.cactus,
            self.swimming,self.falling,self.deep,self.took_hit))
    def propose10(self,task,features,obs):
        op,p=self.low.predict(task,features)
        self.low_status=dict(task=task,op=op,p=p,taken=False,why='confidence')
        if p<THRESHOLDS[task]:return
        self.low_status['why']='guard'
        if obs['mask'][I[op]]:return op
    def tree_decision(self,obs,s,kind,hit):
        if self.intent!='wood' or not self.safe10(s):return
        last=self.history[-1] if self.history else ''
        op=self.propose10('tree',tree_features(s,kind,hit,last,self.blocked),obs)
        if not op:return
        if op=='chop' and kind!='trunk':return
        if op in ('look_up','look_down','turn_left','turn_right'):
            from tracking import reverses
            if self.wood.align>=5 or reverses(self.history,op):return
        if op in ('forward','forward_jump') and self.blocked>=2:return
        # These tags keep the inherited memory updated. No angle or distance threshold
        # selects a move. Field safety can still supersede the prediction.
        label=dict(turn_left='tree_face',turn_right='tree_face',look_up='tree_aim',look_down='tree_aim',
                   look_level='tree_level',chop='cut_tree',forward='tree_approach',forward_jump='tree_approach',back='tree_reposition')[op]
        self.low_status.update(why='field',tag=label)
        return op,label
    def execute(self,k,obs,s):
        self.low_status={}
        inp,bias,phase=base=super().execute(k,obs,s)
        if self.override or self.camp.cmd is not None or not self.safe10(s):return base
        if k=='tools' and self.reason in ('','spare_pick') and s['wooden_pickaxe']<2:
            op=self.propose10('kit',kit_features(s),obs)
            if not op:return base
            if op=='craft_sword' and s['wooden_sword']:return base
            if op=='craft_table' and (s['crafting_table'] or s['table_near']):return base
            if op=='place_table' and self.history[-2:].count(op)>=2:return base
            if op in ('craft_planks','craft_stick') and self.history[-4:].count(op)>=3:return base
            self.reason='bc_kit'
        elif self.low_status.get('tag')==self.reason and self.low_status.get('why')=='field':
            op=self.low_status['op']
            if not inp['mask'][I[op]]:return base
        else:return base
        self.low_status.update(taken=True,why='model')
        inp['mask'][:]=False;inp['mask'][I[op]]=True
        self.mine.cut=None
        return base
