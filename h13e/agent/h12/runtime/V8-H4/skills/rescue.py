"""Recovery uses recent public positions, not the map or a ray trace."""
from collections import deque
import math
from landmarks import wrap
from tracking import relative, turn15

def face(a):
    return turn15(a)+('_big' if abs(a)>40 else '')

class Rescue:
    def __init__(self):
        self.moves=deque(maxlen=26)
        self.last_wet=-9999
        self.pit=None
        self.relocate=None
        self.delay=0
        self.floods=0
        self.outcome=''
        self.shore_dir=None
        self.steered=0
        self.wet_sites=[]
        self.buoy=None
    def observe(self,b,s,r,m):
        self.moves.append((r['x'],r['z'],r['y'],m))
        if b.wet or r['air']<296 or b.swimming:self.last_wet=r['ticks']
        if self.pit and m=='forward_jump' and b.reason.startswith('pit_'):
            self.pit['jumps']+=1
        if self.relocate and m=='forward_jump' and b.reason=='dry_move':
            self.steered+=1
        if b.reason=='pit_fill' and r['dirt']+r['cobblestone'] < s['dirt']+s['cobblestone']:
            self.buoy=r['ticks']
    def escape(self,b,s,flood):
        # A one-block pit is jumpable. For two or more, cut a step at eye height
        # and the block above it, leaving the block at foot level in place.
        t=s['ticks']
        if not self.pit:
            if not flood:
                # Ordinary anti-stuck must not turn the player away between
                # mining and walking into the drop. Safety actions still win.
                ore=b.ore_track
                collecting=ore.collect and t<ore.collect['end']
                aiming=ore.aim is not None and t<=ore.until
                sweeping=b.vein.active and t<b.vein.end
                if ((collecting or aiming or sweeping or ore.drop_hint)
                    and b.reason.startswith(('ore_','vein_')) and t<b.deadline-480
                    and not (b.took_hit or b.danger or b.avoid or b.swimming or b.wet
                        or b.drop or b.deep or b.falling or b.cactus)
                    and s['air']>=298 and s['life']>=10):return
                if t<self.delay or b.trial or b.swimming or b.wet or b.cactus or b.falling:return
                if not s['wooden_pickaxe'] or not b.mining_start or len(self.moves)<18:return
                if t>b.deadline-330:return
                tail=list(self.moves)[-18:]
                if sum(m in ('forward','forward_jump','sprint_jump') for *_,m in tail)<3:return
                if max(math.hypot(s['x']-x,s['z']-z) for x,z,_,_ in tail)>1.18:return
                above=any(y>s['y']+1.45 and math.hypot(x-s['x'],z-s['z'])<6 for x,z,y in b.traceback.points[-50:])
                if not above and sum(m=='forward_jump' for *_,m in tail)<4:return
            heading=s['yaw']
            for x,z,y in reversed(b.traceback.points[-60:]):
                if y>s['y']+.65 and 1<math.hypot(x-s['x'],z-s['z'])<6:
                    heading+=relative(s,(x,z))[0];break
            self.pit=dict(x=s['x'],z=s['z'],y=s['y'],start=t,dir=90*round(heading/90),
                          flood=flood,seq=[],jumps=0,attempt=0)
            self.outcome='active'
            b.probe=None;b.bail=[];b.day.queue.clear();b.return_until=0;b.climb_goal=None
            if b.chasing:b.finish(t,'trapped',300)
            b.mem.forget('animal');b.sweep=b.resume=0;b.sectors=[];b.route=None
        p=self.pit
        if flood:p['flood']=True
        dist=math.hypot(s['x']-p['x'],s['z']-p['z'])
        dry=s['air']>=298 and not b.swimming and not b.wet and b.stable and abs(round(s['y'])-s['y'])<.05
        if p['flood']:
            from repairs import water_recovery
            cmd=water_recovery(self,b,s,p,dry,dist)
            if cmd:return cmd
        if dry and dist>=1.15 and (s['y']>p['y']+.6 or dist>=2.5) and (
            not p['flood'] or s['y']>=p['y']+1.9 or (dist>5 and not b.wet and b.moved>.4)):
            self.pit=None;self.outcome='escaped';self.moves.clear();self.delay=t+80
            b.probe_next=t+400;b.day.queue.clear();b.rearm=t+160
            if p['flood']:
                self.relocate=(s['x'],s['z'],t);self.steered=0;self.buoy=None
                self.shore_dir=None
                b.dug=False;b.entry=dict(s);b.depth=0.;b.failed_caps=b.inspect=0
                return 'sneak','dry_check'
            # A long horizontal retreat may still end between the same two walls.
            if dist>=2.5 and abs(s['y']-p['y'])<.6:
                b.field.frontier.remember_exit(s,p)
            return 'sneak','pit_out'
        if not p['flood'] and (t-p['start']>640 or t>=b.deadline-105):
            self.pit=None;self.delay=t+80;self.moves.clear();self.outcome='retry'
            return
        if b.chasing:b.finish(t,'rescue',250)
        b.rearm=t+120;b.probe=None;b.trial=False;b.day.queue.clear()
        if p['flood']:
            # Keep jumping during the turn and the entire swim stroke. If
            # trapped, replace water under the feet without counting a roof.
            from camp import turn
            p.setdefault('fills',0)
            if (self.buoy is not None and s['air']>=290 and p['y']+.85<=s['y']<p['y']+1.9
                    and t-self.buoy<1100):
                if p['attempt'] and b.moved<.28:p['dir']+=90
                p['attempt']+=1
                # Water can slow the jump even after one block has been placed.
                # Open a side at eye level before trying to swim out.
                cmd=[turn(s,p['dir'],0),{}]+[{'attack':1}]*6+[{}]
                if s['dirt']+s['cobblestone']>1:
                    # Bridge the next cell at foot level, then step onto it.
                    item='dirt' if s['dirt'] else 'cobblestone'
                    cmd+=[turn(dict(s,pitch=0,yaw=p['dir']),p['dir'],54),{'place':item},
                          turn(dict(s,pitch=54,yaw=p['dir']),p['dir'],0)]
                cmd+=[{'jump':1,'forward':1}]*2+[{'jump':1}]
                return b.camp.act('forward_jump','pit_bank',cmd)
            if (dist<1.1 and p['fills']<3 and
                s['dirt']+s['cobblestone']>1 and s['air']>125):
                p['fills']+=1
                item='dirt' if s['dirt'] else 'cobblestone'
                cmd=[dict(turn(s,s['yaw'],89),jump=1),{'jump':1,'place':item},
                     {'jump':1,'place':item},{'jump':1,'place':item},
                     dict(turn(dict(s,pitch=89),s['yaw'],0),jump=1)]
                return b.camp.act('forward_jump','pit_fill',cmd)
            if (not p['attempt'] or s['air']<220 or (b.moved<.3 and s['y']<p['y']+.85)) and t-p.get('last_up',-999)>90:
                p['last_up']=t
                cmd=[turn(s,s['yaw'],-89)]+[{'attack':1}]*10
                return b.camp.act('forward_jump','pit_open',cmd+[{'jump':1}]*3)
            if p['attempt']<4 or s['air']<205 or (p['attempt']%3!=1 and not p['seq']):
                if p['attempt'] and (dist<1.2 or b.moved<.28):p['dir']+=90
                p['attempt']+=1
                cmd=[dict(turn(s,p['dir'],0),jump=1),{'jump':1}]+[{'jump':1,'forward':1}]*5+[{}]
                return b.camp.act('forward_jump','pit_swim',cmd)
        if s['air']<205:return 'forward_jump','pit_breathe'
        if s['wooden_pickaxe'] and s['hand']!='wooden_pickaxe':return 'equip_pickaxe','pit_pick'
        if not p['seq']:
            if p['attempt'] and dist<.85:p['dir']+=90
            p['attempt']+=1
            p['seq']=[0,'face','chop',-45,'chop',0,'forward_jump','forward_jump','forward_jump','sneak']
        while p['seq']:
            part=p['seq'][0]
            if part=='face':
                a=wrap(p['dir']-s['yaw'])
                if abs(a)>8:return face(a),'pit_align'
            elif isinstance(part,int):
                d=part-s['pitch']
                if abs(d)>7.6:
                    if part==0:return 'look_level','pit_level'
                    return ('look_up' if d<0 else 'look_down'),'pit_aim'
            else:
                p['seq'].pop(0)
                return part,('pit_cut' if part=='chop' else 'pit_climb')
            p['seq'].pop(0)

    def step(self,b,s,phase):
        t=s['ticks']
        if b.roof_verified:
            self.recovering=False
        if b.roof_verified or b.inspect or b.danger:return
        flood=phase=='shelter' and b.dug and (s['air']<293 or b.swimming or (b.wet and s['y']<62.8))
        if flood and not self.pit:
            self.floods+=1
            self.wet_sites.append((s['x'],s['z']))
        if self.pit or flood or phase!='shelter':
            action=self.escape(b,s,flood)
            if action:return action
        if self.relocate:
            x,z,start=self.relocate
            if getattr(self,'bank_exit',False) and not b.wet and not b.drop and not b.swimming and s['air']>=298:
                if math.hypot(s['x']-x,s['z']-z)>2.5 or t-start>=180:
                    if not b.stable or abs(s['y']-round(s['y']))>.05:
                        if t-start<250:return b.camp.act('sneak','bank_settle',[{},{}])
                    else:
                        self.relocate=None;self.bank_exit=False;b.dug=False;b.entry=dict(s);b.depth=0.
                        self.bank_safe_until=t+160
                        b.deadline=t+420
                        return 'sneak','dry_check'
                elif b.field.blocked<2:return 'forward','bank_inland'
            safe=min((math.hypot(s['x']-i,s['z']-j) for i,j in self.wet_sites),default=100)
            if ((safe>=9 and not b.swimming and not b.wet and not b.drop and b.stable) or
                (t-start>480 and not b.swimming and not b.wet and b.stable)):
                self.relocate=None;b.entry=dict(s);b.depth=0.;b.dug=False;b.failed_caps=0
                return 'sneak','dry_check'
            if b.swimming:return 'forward_jump','dry_move'
            if b.wet or b.drop or self.steered>=8 or b.field.blocked>=3:
                b.field.blocked=0
                self.steered=0
                return 'turn_right_big','dry_turn'
            if abs(s['pitch'])>15:return 'look_level','dry_check'
            return ('sneak','dry_check') if self.steered and not b.stable and not b.swimming else ('forward_jump','dry_move')
        if phase!='shelter':return
        if (t<getattr(self,'bank_safe_until',0) and not self.pit and not self.relocate and
                not b.wet and not b.drop and not b.swimming and not b.cactus and b.stable and s['air']>=298):
            return
        # Reserve a dry, high patch during the last seconds before shelter.
        if not s['wooden_pickaxe'] or t<b.deadline-480 or t>b.deadline+190 or b.dug or b.swimming or b.cactus:return
        if phase=='shelter':
            b.entry=dict(s);b.depth=0.
        if s['y']>=66 and not b.drop and not b.wet and b.stable and s['sky'] and t-self.last_wet>120:
            if phase!='shelter':return 'sneak','dry_wait'
            return
        if s['y']>=66 and not b.drop and not b.wet and t-self.last_wet>120:return
        if b.wet or b.drop or b.field.blocked>=2:
            b.field.blocked=0;self.shore_dir=None
            return 'turn_right_big','dry_turn'
        if abs(s['pitch'])>12:return 'look_level','dry_check'
        if self.shore_dir is None:
            self.shore_dir=next((v for v in reversed(b.high_ground)
                if v[2]>=66 and math.hypot(s['x']-v[0],s['z']-v[1])<=32),False)
        if hasattr(b,'choose_site13'):
            found=b.choose_site13(s)
            if found:return found
        if self.shore_dir:
            delta,d=relative(s,self.shore_dir)
            if d<1.4:self.shore_dir=False
            elif abs(delta)>25:return face(delta),'dry_align'
        if b.history[-1:]==['forward_jump'] and not b.stable:return 'sneak','dry_check'
        return 'forward_jump','dry_move'
