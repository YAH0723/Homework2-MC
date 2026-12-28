from policy10 import *
from low import make_net,TARGETS
from plan10b import Plan10bMixin
from features_b import surface,pickup,PICK
class LowB(Low):
    def __init__(self):
        super().__init__()
        states=torch.load(str(ROOT10/'plus.pt'),map_location='cpu',weights_only=True)
        for task,group in states.items():
            self.nets[task]=[]
            for weights in group:
                model=make_net(weights['0.weight'].shape[1],weights['4.weight'].shape[0])
                model.load_state_dict(weights);self.nets[task].append(model.eval().requires_grad_(False))
    @torch.inference_mode()
    def predict(self,task,x):
        if task=='kit':return super().predict(task,x)
        if task=='tree':x=x+self.terrain
        z=torch.tensor(x,dtype=torch.float32)
        p=torch.stack([m(z).softmax(-1) for m in self.nets[task]]).mean(0)
        j=int(p.argmax())
        return (PICK if task=='pickup' else TARGETS)[j],float(p[j])
class Controller10b(Plan10bMixin,Controller10):
    def __init__(self,planner=None):
        super().__init__(planner=planner)
        self.low=LowB()
    def tree_decision(self,obs,s,kind,hit):
        self.low.terrain=surface(obs['pov'])
        return super().tree_decision(obs,s,kind,hit)
    def pick_decision(self,obs,s,kind,hit):
        w=self.wood
        if self.intent!='wood' or not w.point or not self.safe10(s) or w.pick_steps>=8 or s['ticks']-w.cut_start>312:return
        op,p=self.low.predict('pickup',pickup(s,w,kind,hit,self.blocked))
        self.low_status=dict(task='pickup',op=op,p=p,taken=False,why='confidence')
        if p<.90:return
        self.low_status['why']='guard'
        if not obs['mask'][I[op]]:return
        if op=='chop' and (kind!='trunk' or w.chain!=1):return
        if op in ('forward','forward_jump') and self.blocked>=2:return
        tag=dict(chop='cut_tree',look_level='collect_level',look_down='collect_ground',
                 forward='collect_move',forward_jump='collect_move',turn_left='collect_face',
                 turn_right='collect_face',back='collect_check',sneak='collect_wait')[op]
        self.low_status.update(why='field',tag=tag)
        return op,tag
