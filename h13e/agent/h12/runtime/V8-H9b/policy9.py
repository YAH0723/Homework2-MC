"""H9. Frozen H8 proposals, two learned option heads and bounded skill recovery."""
from heads import *
from tracking import relative,turn15
from excavate import Excavation
from student import I
from terrain_guard import surfaces

class Drift9(Excavation):
    def wall_distance(self,s,initial_stone):
        d=super().wall_distance(s,initial_stone)
        # Only extend productive horizontal rock headings. Keep all depth,
        # illumination, hazard, no-progress and time cutoffs in Excavation.
        if self.mode=='drift' and s['wooden_pickaxe']>=2 and s['cobblestone']>=8 and s['light']>=3:
            return d*9/14
        return d

def ready(log,t,p):
    if log>=5 and t>=7200:return 'tools_head' if p>=.55 else 'tools_late'
    if log>=8 and p>=.55:return 'tools_head'
    return ''

class Pickup:
    def __init__(self,s,target):
        self.goal=target
        self.until=s['ticks']+176
        self.start=(s['x'],s['z'])
        self.stuck=0;self.attempt=0;self.side=None
        self.close=0;self.best=100.
    def move(self,s):
        a,d=relative(s,self.goal)
        if s['ticks']>=self.until or math.dist(self.start,(s['x'],s['z']))>5.5 or d>7:return
        if self.side is not None:
            side=self.side;self.side=None
            return 'sneak','loot_side_'+side
        if self.stuck:
            self.attempt+=1
            self.stuck=0
            if self.attempt==1:return 'forward_jump','loot_jump'
            if self.attempt<=4:
                self.side=('left','right','right')[self.attempt-2]
                return 'back','loot_back'
            return
        if d<.85:
            self.close+=1
            if self.close==1:return 'sneak','loot_wait9'
            if self.close>=5:return
            return 'forward','loot_sweep'
        if abs(a)>22:return turn15(a)+('_big' if abs(a)>57 else ''),'loot_align9'
        return 'forward','loot_walk'
    def observe(self,s,b,m):
        if m in ('forward','forward_jump'):
            moved=math.hypot(s['x']-b['x'],s['z']-b['z'])
            self.stuck=int(moved<.2 and b['y']-s['y']<.22)
            if not self.stuck and relative(b,self.goal)[1]<self.best-.35:
                self.best=relative(b,self.goal)[1]

class Original9(Controller):
    def __init__(self,planner=None):
        super().__init__(planner=planner or Planner8())
        self.mine=Drift9();self.mine.camp=self.camp
        self.weights=read(HERE9/'heads.json')
        self.check=Evidence();self.prev9=0.
        self.tools_until=-1;self.cool=-1;self.got_kit=False
        self.collect9=None;self.hold=-1;self.ore_cool=-1;self.ore_start=-1
        self.last9=None;self.gray_count=0
    def request(self,obs,s):
        r=super().request(obs,s)
        k=r['skill'];t=s['ticks']
        p=score(tool_row(s['log'],t),self.weights['tool'])
        r.update(h8=k,tool_score=p,coal_score=0.,wide=0.,confirmed=False,h9_reason='')
        wet=any(surfaces(obs['pov'],s['pitch'])[:4])
        safe=not (wet or self.took_hit or self.falling or self.avoid or self.danger or self.swimming) and s['air']>=295 and s['life']>=10
        day=t<11120 and k not in ('shelter','workshop') and not self.camp.closed
        if s['wooden_pickaxe'] and s['wooden_sword']:self.got_kit=True
        why=''
        if self.tools_until>=0 and t>=self.tools_until:
            self.tools_until=-1;self.cool=t+160
        if not self.got_kit and day and safe and t>=self.cool:
            if t>=self.tools_until:
                why=ready(s['log'],t,p)
                if why or (k=='tools' and (s['log']>=5 or s['planks'] or s['crafting_table'])):
                    self.tools_until=t+400;self.cool=t
            if t<self.tools_until:
                k='tools';why=why or 'tools_plan'
        if self.collect9 and (not day or not safe or t>=self.collect9.until):
            self.collect9=None
            if self.pickup:self.finish(t,'loot_stop',48)
        if self.collect9:
            k='hunt';why='retrieve'
        hit=self.history[-1:] in (['chop'],['dig_down'],['attack'])
        scan=day and safe and s['wooden_pickaxe'] and not s['torch'] and not self.collect9
        q=coal_view(self.day.ore,obs['pov']) if scan and not s['coal'] else None
        previous=self.check.prev
        confirmed=self.check.push(s,q,hit)
        if scan:
            row=coal_row(self.planner.buf[-1]['v'][11],q,self.prev9,hit,bool(confirmed),s['coal'])
            pc=score(row,self.weights['coal'])
            r.update(coal_score=pc,wide=float(q[0]) if q else 0.,confirmed=bool(confirmed))
            if s['coal']:
                k='coal_torch';why='coal_inventory'
            elif not self.chasing and t>=self.ore_cool and s['hand']=='wooden_pickaxe':
                track=self.ore_track
                if self.intent=='coal_torch' and (track.collect or track.aim or track.drop_hint) and t-self.ore_start<500:
                    k='coal_torch';why='ore_follow'
                elif confirmed and pc>=.55 and t>=track.retry:
                    if self.intent!='coal_torch':self.ore_start=t
                    self.hold=t+48
                    track.gate.prev=previous
                    k='coal_torch';why='coal_head'
                elif t<self.hold and self.intent=='coal_torch':
                    k='coal_torch';why='ore_hold'
        self.prev9=0. if hit or not q else q[0]
        if self.intent=='coal_torch' and k!='coal_torch':
            self.ore_cool=t+48;self.hold=-1
        if k=='coal_torch' and self.intent!='coal_torch':self.ore_start=t
        r.update(skill=k,h9_reason=why,changed=self.last9 is not None and self.last9!=k)
        self.last9=k
        return r
    def detect(self,img):
        cached=self.cache is not None
        result=super().detect(img)
        if cached:return result
        # One ambiguous grey frame after a strike may interrupt a cow chase.
        # Hold its bearing briefly without authorizing an attack on grey.
        if self.cue=='uncertain_gray' and self.chasing and self.animal_kind=='coat' and self.hit_run:
            self.gray_count+=1
            if self.gray_count<=2:self.cue='none'
        else:self.gray_count=0
        if self.cue=='bird':
            u,v=[int(round(i*4+2)) for i in result[1:3]]
            band=img[max(v-32,0):v+33,max(u-4,0):u+5].astype(int)
            pale=(np.ptp(band,axis=2)<19)&(band[:,:,1]>105)
            if (pale.sum(1)>=4).sum()>=31:self.cue='bark'
        return result
    def execute(self,k,obs,s):
        inp,bias,phase=base=super().execute(k,obs,s)
        if self.override or self.camp.cmd is not None or self.swimming or self.danger or self.avoid or self.took_hit or self.wet or self.drop or self.deep or self.falling or self.cactus:return base
        def force(m,reason):
            if not obs['mask'][I[m]]:return base
            self.reason=reason;self.mine.cut=None
            inp['mask'][:]=False;inp['mask'][I[m]]=True
            if reason.startswith('loot_side_'):
                self.camp.act('sneak',reason,[{reason.split('_')[-1]:1,'jump':1},{}])
            return base
        if self.collect9 and k=='hunt':
            op=self.collect9.move(s)
            if op:return force(*op)
            self.collect9=None
            if self.pickup:self.finish(s['ticks'],'pickup_limit',48)
        if k=='coal_torch' and s['coal'] and not s['torch'] and not self.vein.active:
            op='craft_torch' if s['stick'] else 'craft_stick' if s['planks']>=2 else 'craft_planks'
            return force(op,'torch_recipe')
        return base
    def observe(self,s,b,m):
        old=self.collect9
        target=self.animal_fix or self.prey.after
        gain=b['xp']>s['xp'] and self.chasing and (m=='attack' or b['ticks']-self.last_attack<=80)
        if old and self.pickup:self.pickup=max(2,self.pickup)
        super().observe(s,b,m)
        if b['meat']>s['meat'] or self.took_hit or self.falling or self.swimming or b['air']<295:
            self.collect9=None
        elif old:
            old.observe(s,b,m)
        elif target and gain:
            self.collect9=Pickup(b,target)
            self.pickup=6

# H9a: wall handoff, close-range pink tracking, bird/trunk rejection.

from excavate import material
from hunt import pig_mask

def bank(img):
    r,g,b=img[88:,40:88].astype(int).transpose(2,0,1)
    return bool(((b>80)&(b>r+40)&(b>g+35)).mean()>.30)

def trunk(img,u=64,v=64):
    p=img[max(0,v-38):v+38,max(0,u-13):u+14].astype(int)
    if p.shape[0]<50:return False
    neutral=(np.ptp(p,axis=2)<18)&(p[:,:,1]>55)
    tall=(neutral.sum(0)>=38)
    return bool(tall.sum()>=5 and (neutral.sum(1)>=4).sum()>=41 and
                neutral[:25].sum()>28 and neutral[-25:].sum()>28)
def pig_turn(img,op):
    if op not in ('turn_left_big','turn_right_big'):return op
    mask=pig_mask(img)
    if mask.sum()<180:return op
    u=float(np.median(np.where(mask)[1]))-63.5
    # A large nearby silhouette can already overlap the reticle while
    # its median is far off-axis. A 60 degree correction overshoots it.
    if abs(u)<32 or (mask.mean()>.06 and mask[:,48:80].sum()>50):return turn15(u)
    return op

class RepeatedWall:
    def __init__(self):
        self.count=0;self.origin=None
    def record(self,r,m,pos):
        if r!='wall_confirm' or m!='sneak' or (self.origin and math.dist(pos,self.origin)>.22):
            self.count=0;self.origin=None
        if r=='wall_confirm' and m=='sneak':
            self.count+=1
            if not self.origin:self.origin=pos
    def resolve(self,img):
        if self.count<4:return None
        if bank(img):return 'bank'
        return 'mine' if material(img)[0] else 'leave'

from shaft import ShaftCamp

class Controller9(Original9):
    def __init__(self,planner=None):
        super().__init__(planner=planner)
        self.camp=ShaftCamp()
        self.mine.camp=self.camp
        self.repeat9=RepeatedWall()
        self.probe_until9=-1;self.bank_until9=-1
    def observe(self,s,b,m):
        super().observe(s,b,m)
        self.repeat9.record(self.reason,m,(b['x'],b['y'],b['z']))
    def request(self,obs,s):
        r=super().request(obs,s);t=s['ticks']
        r.update(h9=r['skill'],wall_repeats=self.repeat9.count)
        img=obs['pov']
        if t>=11120 or r['skill'] not in ('find_wall','mine','explore') or self.took_hit or self.falling or s['air']<298 or self.danger or s['life']<10 or not s['wooden_pickaxe']:
            self.probe_until9=self.bank_until9=-1
            return r
        fix=self.repeat9.resolve(img)
        if fix=='mine' and not any(surfaces(img,s['pitch'])[:4]):
            self.probe_until9=t+184;self.bank_until9=-1
        elif fix in ('bank','leave','mine'):
            self.bank_until9=t+104;self.probe_until9=-1
        if t<self.bank_until9:
            r.update(skill='explore',h9_reason='wall_exit')
        elif t<self.probe_until9 and not bank(img):
            r.update(skill='mine',h9_reason='wall_start')
        r['changed']=self.intent is not None and self.intent!=r['skill']
        self.last9=r['skill']
        return r
    def execute(self,k,obs,s):
        base=super().execute(k,obs,s);inp=base[0];img=obs['pov']
        if self.override or self.camp.cmd is not None or self.danger or self.falling or self.avoid or self.swimming or self.took_hit:return base
        op=None
        if self.decision['h9_reason']=='wall_exit' and bank(img) and self.reason in ('','rock','wall_confirm','explore_scan'):
            op='turn_right_big';note='wall_break'
        if k=='hunt' and self.reason=='strike' and self.cue=='bird' and trunk(img):
            self.finish(s['ticks'],'trunk_check',96);self.mem.forget('animal')
            op='sneak';note='trunk_check'
        if k=='hunt' and self.reason=='intercept' and self.cue=='pink':
            old=MACROS[int(np.argmax(np.where(inp['mask'],base[1],-np.inf)))]
            adj=pig_turn(img,old)
            if old!=adj:op=adj;note='close_turn'
        if op and obs['mask'][I[op]]:
            inp['mask'][:]=False;inp['mask'][I[op]]=True
            self.reason=note
        return base
