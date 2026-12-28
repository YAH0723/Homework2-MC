"""H13. H12f task selection and non-target skills remain on their original paths."""
from pathlib import Path
from policy12 import Controller12
from policy11 import Workshop11
from features13 import Ensemble,Ground,Context,TH
from camp import SCAN,turn,center_heading,exterior
from student import I
from tracking import relative
from excavate import material
import math
NET=Ensemble(Path(__file__).with_name('skills13.npz'))

class HybridCamp(Workshop11):
    def next(self,b,s,obs):
        if b.goal!='shelter' or self.stage not in ('shaft','scan','cap'):
            return super().next(b,s,obs)
        self.started=True
        if self.origin is None:self.origin=s['y']
        self.depth=round(self.origin-s['y'],2)
        op=b.offer('shaft',s,obs['pov'])
        if op:
            cmd=self.apply13(b,s,obs,op)
            if cmd:
                b.pending13=cmd[0]
                return cmd
        return super().next(b,s,obs)
    def apply13(self,b,s,obs,op):
        # The actor chooses a site operation. Geometry and legal placement are hard constraints.
        stable=abs(s['y']-round(s['y']))<=.05 and b.stable
        if self.stage=='shaft' and self.depth<self.needed-.05:
            if self.fails>=5 or self.depth>=12:return
            if op=='settle' and (not stable or b.ctx13.hist[-1:]==['dig']):return self.wait('camp_settle')
            if not stable:return
            if op=='pick' and s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe' and obs['mask'][I['equip_pickaxe']]:
                return self.act('equip_pickaxe','camp_pick')
            if not (s['wooden_pickaxe'] or s['cobblestone'] or s['dirt']) and not self.approved_floor:return
            off=self.depth<.5 and self.centers<6 and max(abs(s[k]%1-.5) for k in ('x','z'))>.200001
            if op=='center' and off:
                yaw=center_heading(s,self.centers)
                if yaw is None:return
                self.centers+=1
                return self.act('sneak','camp_center',[turn(s,yaw,0),{'sneak':1,'forward':1},{}])
            if op=='dig' and not off and obs['mask'][I['dig_down']] and (not s['wooden_pickaxe'] or s['hand']=='wooden_pickaxe'):
                swings=4 if s['wooden_pickaxe'] or self.fails<2 else 20
                return self.act('dig_down','camp_dig',[turn(s,0,89)]+[{'attack':1}]*swings+[{},{}])
            return
        if not stable or self.depth<max(3,self.needed)-.05:return
        if self.stage=='shaft':self.stage='scan';self.face=0
        gap=self.face and exterior(obs['pov'][49:80,48:80])
        if op=='side_gap' and self.stage=='scan' and gap:
            self.deepen()
            return self.wait('camp_side_gap')
        if gap and self.stage=='scan':return
        if op=='scan' and self.stage=='scan' and self.face<len(SCAN):
            yaw,pitch=SCAN[self.face];self.face+=1
            return self.act('turn_right','camp_scan',[turn(s,yaw,pitch),{}])
        if (op=='cap' and self.face==len(SCAN) and self.caps<8 and (s['dirt'] or s['cobblestone'])
            and obs['mask'][I['seal_above']] and not gap):
            self.stage='cap'
            return self.act('seal_above','camp_cap')

class Hybrid(Controller12):
    def __init__(self,planner,arms):
        super().__init__(planner)
        self.arms13=arms;self.ground13=Ground();self.last13=''
        self.ctx13=Context();self.key13=None;self.retry13=0;self.recover13=False
        if 'B' in arms:
            self.camp=HybridCamp();self.mine.camp=self.camp
            self.camp.select11=self.select11;self.camp.commit11=self.commit11
    def offer(self,key,s,img):
        if self.key13!=key:self.ctx13=Context()
        f=self.ground13.vector(s) if key=='site' else self.ctx13.inputs(key,s,img,self.mine.mode=='stairs')
        op,p=NET.predict(key,f)
        self.event13=dict(head=key,proposal=op,p=round(p,5),status='low' if p<TH[key] else 'guard')
        if p>=TH[key]:return op
    def select11(self,key,x):
        if key=='pitch' and self.pending13:return
        return super().select11(key,x)
    def choose_site13(self,s):
        if self.goal!='shelter' or 'B' not in self.arms13 or self.swimming or self.wet or self.drop or self.danger:return
        op=self.offer('site',s,None)
        if not op or not self.obs13['mask'][I[op]]:return
        target=self.field.rescue.shore_dir
        if target:
            angle,dist=relative(s,target)
            if dist>=1.4 and abs(angle)>25:
                if not op.startswith('turn_'):return
                step=(60 if op.endswith('big') else 15)*(1 if 'right' in op else -1)
                if abs(angle-step)>=abs(angle):return
                self.pending13=op
                return op,'dry_align'
        if op=='sneak' and not self.stable and self.history[-2:]!=['sneak']*2:
            self.pending13=op
            return op,'dry_check'
        if op=='forward_jump' and self.stable and not self.deep and not self.falling and self.field.blocked<2:
            self.pending13=op
            return op,'dry_move'
    def mining13(self,s,img):
        if 'A' not in self.arms13 or self.mine.goal not in ('mine','trench') or not self.safe10(s) or not self.stable:return
        m=self.mine;q=m.steps;pitch=s['pitch']
        op=self.offer('mine',s,img)
        if not op or not self.obs13['mask'][I[op]]:return
        if q[0]=='align':
            angle=(m.plan_yaw-s['yaw']+180)%360-180
            if abs(angle)>7.6:
                if op not in ('turn_left','turn_right') or (op=='turn_right')!=(angle>0):return
                self.pending13=op
                return op
            q.pop(0)
        # Never consume a verification or stair support probe via a prediction.
        if not q or q[0] in ('check_foot','verify','step','brake'):return
        target=q[0] if isinstance(q[0],int) else None
        if target is not None and abs(pitch-target)<=7.6:
            q.pop(0);target=None
        stone,dirt,wood,leaves=material(img)
        if not q:return
        if op in ('look_down','look_level','look_up'):
            nxt={'look_down':pitch+15,'look_level':0,'look_up':pitch-15}[op]
            if target is None:
                if q[0]!='upper' or stone or dirt or m.no_gain or m.flat_passes or not isinstance(q[1],int):return
                if abs(nxt-q[1])>=abs(pitch-q[1]):return
                q.pop(0)
            elif abs(nxt-target)>=abs(pitch-target):return
        elif op=='chop':
            if not (stone or dirt) or wood and not dirt and not stone:return
            if target is not None:
                # Permit a 15-degree alternative foot ray on a visible wall, never below the avatar.
                if m.mode!='drift' or q[1]!='lower' or not 30<=pitch<=60 or abs(pitch-target)>15.1:return
                q.pop(0)
            if q[0] not in ('upper','lower'):return
            if q[0]=='lower' and m.mode=='drift':
                m.foot_attempt=(img[56:72,56:72].astype('int16'),(s['x'],s['y'],s['z']))
            part=q.pop(0)
            # A drift head cut uses the original 6-pulse swing, not the short foot tap.
            m.cut=None if m.mode=='drift' and (part=='upper' or m.no_gain) else ('rock' if stone else 'soil')
        elif op=='forward':
            if q[0]!='advance' or abs(pitch)>8 or m.step_y is not None:return
            q.pop(0);m.step_y=s['y']
        elif op=='sneak':
            if self.ctx13.hist[-1:]==['sneak'] or self.ctx13.hist[-1:]!=['forward']:return
        else:return
        self.pending13=op
        return op
    def execute(self,k,obs,s):
        self.pending13=None;self.event13={};self.obs13=obs
        self.ground13.observe(s,self.last13)
        if 'B' in self.arms13 and k=='shelter':self.recover_site13(s)
        result=super().execute(k,obs,s)
        if self.pending13:
            op=self.pending13
            key=self.event13['head']
            right=(key=='mine' and self.reason in ('mine_stairs','mine_drift') and not self.override or
                   key=='shaft' and self.reason.startswith('camp_') or key=='site' and self.reason.startswith('dry_'))
            if right and result[0]['mask'][I[op]]:
                result[0]['mask'][:]=False;result[0]['mask'][I[op]]=True
                self.event13.update(status='taken',op=op)
            else:self.event13['status']='veto'
        if k=='hunt':
            from repairs import avoid
            result=avoid(self,s,obs,result)
            from adjust import unstick
            result=unstick(self,s,obs,result)
        return result
    def observe(self,s,b,m):
        super().observe(s,b,m)
        self.mining.observe(s,m,self.reason)
        self.last13=m
        why=self.reason;op=m;key=None
        if why in ('mine_stairs','mine_drift'):key='mine'
        elif why in ('dry_move','dry_check','dry_turn','dry_align'):key='site'
        elif why.startswith('camp_') and why[5:] in ('dig','settle','pick','center','scan','side_gap','cap'):
            key='shaft';op=why[5:]
        if self.key13!=key:self.ctx13=Context()
        self.key13=key
        if key:self.ctx13.update(s,op)
    def recover_site13(self,s):
        c=self.camp;r=self.field.rescue;t=s['ticks']
        if c.stage!='rest' or c.closed or c.stop!='unsafe_floor' or self.retry13>=2:return
        # A bounded, dry-only recovery. Reuse the original pit escape; never claim a roof.
        if self.swimming or self.danger or self.wet or s['air']<295:return
        self.retry13+=1;c.reset();self.dug=False;self.depth=0.;self.entry=dict(s)
        self.failed_caps=self.inspect=0;self.roof_verified=False
        self.deadline=t+920
        r.shore_dir=None;r.steered=0
        r.pit=dict(x=s['x'],z=s['z'],y=s['y'],start=t,dir=90*round(s['yaw']/90)+90*self.retry13,
                  flood=False,seq=[],jumps=0,attempt=0)
        r.relocate=(s['x'],s['z'],t)
