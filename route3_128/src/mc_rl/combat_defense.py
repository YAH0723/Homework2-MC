"""Shared, interruptible defense for teacher decisions only."""
from collections import deque
import math
from mc_rl.dry_travel import xy, project
from mc_rl.exit_planner import bearing, ExitPlanner

ENEMIES={'Zombie','Skeleton','Spider','Creeper'}


class Defense:
    def __init__(self):
        self.exits=ExitPlanner()
        self.recent=deque(maxlen=12)
        self.hits=deque(maxlen=5)
        self.last_hit_pos=None
        self.counter_aim=-1000
        self.target=None
        self.last_seen=-1000
        self.last_pos=None
        self.escape_until=-1
        self.origin=None
        self.landed_at=None
        self.descent=None
        self.attack_start=None
        self.closest=math.inf
        self.gain=0
        self.note={}

    def risk(self,point,now):
        return max((max(0., 13-math.dist(point,p)) for p,until in self.recent
                    if until>now),default=0.)

    def active_zones(self,now):
        # A zone expires on its last tick, even when no new enemy is seen.
        if any(until<=now for _,until in self.recent):
            self.recent=deque(((q,end) for q,end in self.recent if end>now),
                              maxlen=self.recent.maxlen)
        return bool(self.recent)

    def mark(self,point,now):
        # Do not replace the whole history with frames of a stationary enemy.
        self.recent=deque(((q,t) for q,t in self.recent if t>now and math.dist(point,q)>3),maxlen=12)
        self.recent.append((point,now+1600))

    def watch(self,e,s,p,prev):
        self.note={}
        self.exits.feedback(e,s)
        now=e.mem.ticks
        self.active_zones(now)
        visible=[]
        for mob in p.get('entities',()):
            if mob['name'] not in ENEMIES:continue
            h=math.hypot(mob['dx'],mob['dz'])
            if h>10 or abs(mob['dy'])>5:continue
            visible.append((mob,h))
        visible.sort(key=lambda pair:(not (pair[0]['name']=='Creeper' and pair[1]<6),
                    not (pair[0].get('id') is not None and pair[0]['id']==self.target),
                    pair[1]))
        self.visible=visible
        if visible:
            mob,d=visible[0]
            self.last_pos=s['x']+mob['dx'],s['z']+mob['dz']
            self.last_seen=now
            self.mark(self.last_pos,now)
            self.note.update(enemy=mob['name'],id=mob.get('id'),distance=round(d,2),
                             count=len(visible),position=self.last_pos)
        # Accumulate only contiguous airborne segments. An intermediate
        # supported landing ends a fall, even on a downhill staircase.
        delayed=self.landed_at
        self.landed_at=None
        ongoing=self.descent
        self.descent=None
        impact=0.
        if prev and not e.swimming and e.terrain and prev['y']-s['y']>.05:
            top=prev['y']
            if ongoing and 0<now-ongoing[0]<=8:
                top=ongoing[1]
            grounded=(abs(s['y']-round(s['y']))<.04
                      and e.terrain.stand(*e.terrain.origin))
            if grounded:
                impact=top-s['y']
                if impact>=3 and s['life']>=prev['life']-.1:
                    self.landed_at=now,xy(s),impact
            elif s['life']>=prev['life']-.1:
                self.descent=now,top
        if prev and s['life']<prev['life']-.1 and s['life']>0:
            loss=prev['life']-s['life']
            self.note['loss']=round(loss,2)
            late=(delayed is not None and 0<now-delayed[0]<=8
                  and math.dist(xy(s),delayed[1])<.35 and abs(s['y']-prev['y'])<.05)
            height=delayed[2] if late else impact
            # The crest may have occurred between two samples. Allow one
            # point of rounding error, but never absorb a second hit.
            plausible=(height>=3 and 1<=loss<=max(1,math.ceil(height-3)+1)
                and s['life']>10 and not visible and now-self.last_seen>96
                and not e.swimming and e.terrain is not None and not e.terrain.has_spikes
                and s['food']>0 and s.get('air',300)>=290
                and not any(h>=now-112 for h in self.hits))
            if plausible:
                self.note.update(possible_fall=True,fall_height=round(height,3),
                                 fall_timing='delayed' if late else 'landing')
            if (not plausible and not e.swimming and s['food']>0 and
                    (now-self.last_seen<=96 or ((prev['y']-s['y']<2 or height>=3) and loss>=1))):
                self.hits.append(now)
                self.last_hit_pos=xy(s)
                self.mark(xy(s),now)
                self.note['alarm']='受伤，先脱离暴露地点'
        if now-self.last_seen>96:
            self.target=None
            self.attack_start=None
            self.last_pos=None

    def leave(self,e,s,reason,*,extend=True):
        now=e.mem.ticks
        if self.origin is None or now>=self.escape_until:
            self.origin=xy(s)
            self.exits.clear()
        if extend:self.escape_until=now+112
        self.note.update(mode='evade',alarm=reason)
        # Route interruption invalidates a stale dig, obstacle or queued turn.
        e.queue.clear()
        e.escape_yaw=e.cut_goal=e.low_roof=e.exit_heading=e.exit_origin=e.exit_goal=None
        e.approach.exit=None
        e.recovery_anchor=e.cross_yaw=None
        e.lane=s['yaw']
        e.travel=0
        if e.landing:
            m=e.relocate(s,'紧急离岸','先离开水边，复查威胁')
            if m:return m
        # Unknown contact damage immediately after a same-level forward stride.
        # The previous safe point is behind us. Don't spend the first beat turning.
        prev=e.at_start
        if (not self.visible and self.last_pos is None and self.note.get('loss',0)>=3
                and prev and not e.landing and e.terrain and e.mem.last_macro=='forward'
                and abs(s['y']-prev['y'])<.05 and abs(s['y']-round(s['y']))<.03
                and math.dist(project(s,180,1.45),xy(prev))<.48
                and not e.hazard(s,180) and not e._wet_ahead(s,180)):
            cells,issue=e.terrain.straight(s,s['yaw']+180,1.85,{})
            if (cells and not issue and all(c[1]==e.terrain.start[1] and e.terrain.stand(*c)
                                            for c in cells)):
                self.exits.clear()
                self.note['reverse_stride']=True
                return e.note('紧急回退','平地前进后骤然受伤，沿刚走过的干地退一步再判断','back')
        # After two turns without translation, prefer a verified escape
        # stride over turning toward the same waypoint yet again.
        if e.terrain and not e.landing and min(e.still,e.looks)>=2:
            self.exits.clear()
            for offset in (0,180):
                if (e.blocked and offset==0) or e.hazard(s,offset) or e._wet_ahead(s,offset):
                    continue
                cells,bad=e.terrain.straight(s,s['yaw']+offset,1.85,{})
                if bad or not cells or not all(e.terrain.stand(*c) for c in cells):continue
                if offset and any(c[1]!=e.terrain.start[1] for c in cells):continue
                dest=project(s,offset,1.5)
                if self.last_pos and math.dist(dest,self.last_pos)<math.dist(xy(s),self.last_pos):continue
                if (e.terrain.start,cells[0]) in self.exits.fail:continue
                op='back' if offset else ('forward_jump' if any(c[1]>e.terrain.start[1] for c in cells) else 'forward')
                self.exits.pending=xy(s),(e.terrain.start,cells[0]),op
                self.note['escape_stride']=op
                return e.note('紧急撤离','连续转向未脱离，走已核验的安全通道',op)
        move=self.exits.step(e,s,'defense',self.last_pos)
        if move:return move
        # No route through unsupported blocks. In tight quarters check one
        # dry stride before resorting to the existing terrain recovery.
        choices=[]
        for d in (0,-60,60,-15,15,120,-120,180):
            if e.terrain:
                cells,issue=e.terrain.straight(s,s['yaw']+d,1.85,{})
                if issue or not cells or e.hazard(s,d) or e._wet_ahead(s,d):continue
            dest=project(s,d,1.5)
            cost=abs(d)/120+e.trail_cost(s,d)*.2
            if self.last_pos:cost-=2*math.dist(dest,self.last_pos)
            if not d and e.blocked:cost+=5
            choices.append((cost,d))
        if not choices:
            return e._break_isolation(s)
        _,d=min(choices)
        turn=e._turn_towards(s,s['yaw']+d)
        return e.note('紧急撤离',reason,turn or ('forward_jump' if e.grid is not None and e.column(s)[3]!=1 else 'forward'))

    def decide(self,e,s,p):
        now=e.mem.ticks
        if e.swimming or e.shaft_depth(s) is not None:
            return
        urgent=s['life']<=10
        repeated=len(self.hits)>=2 and now-self.hits[-2]<=112
        if not self.visible:
            # Loss of sight does not clear recent contact. Require quiet
            # and displacement. Once quiet for 192 ticks, allow shelter
            # even if the terrain made a long retreat impossible.
            if self.hits and self.last_hit_pos is not None:
                quiet=now-self.hits[-1]
                gap=math.dist(xy(s),self.last_hit_pos)
                if quiet<96 or (quiet<192 and gap<6):
                    self.note.update(quiet=quiet,from_hit=round(gap,2))
                    return self.leave(e,s,'受击后尚未拉开距离，暂缓下挖',
                                      extend=bool(self.note.get('loss')) or now>=self.escape_until)
            if (urgent and e.task.name in ('survive_day','nightfall','shelter')
                    and e.terrain and self.last_pos is None and not self.note.get('loss')
                    and e._ground(p) in ((4,5) if s['wooden_pickaxe'] else (4,))):
                # Let emergency shelter own a safe dry spot, even if an old
                # exit timer has not yet expired.
                self.exits.clear()
                self.escape_until=-1
                return
            if self.note.get('loss') and self.note.get('alarm'):
                return self.leave(e,s,'受到伤害，来向不明，先撤至安全通道')
            if now<self.escape_until and math.dist(xy(s),self.origin)<12:
                return self.leave(e,s,'危险暂时离开视野，继续拉开距离',extend=False)
            if self.attack_start is not None and now-self.last_seen<=32 and self.last_pos:
                # Do not chase hidden positions. Look once toward the last
                # bearing and then disengage, never authorise a blind swing.
                turn=e._turn_towards(s,bearing(xy(s),self.last_pos))
                if turn and not e.mem.last_macro.startswith('turn_'):
                    self.note.update(mode='check',alarm='短暂失去视野')
                    return e.note('复查威胁','回看最后方向，未确认前不挥剑',turn)
                self.attack_start=None
                return self.leave(e,s,'失去敌人视野，离开交战区')
            if self.exits.mode=='defense':self.exits.clear()
            self.origin=None
            self.escape_until=-1
            return
        mob,d=self.visible[0]
        name=mob['name']
        ray=p.get('ray') or {}
        aimed=(ray.get('hit')=='entity' and ray.get('type')==name and ray.get('distance',99)<=3.15
               and (ray.get('id')==mob.get('id') if ray.get('id') is not None
                    else sum(o['name']==name for o,_ in self.visible)==1 and d<=3.6))
        if name=='Creeper' or any(m['name']=='Creeper' and h<6 for m,h in self.visible):
            return self.leave(e,s,'避开苦力怕，不主动靠近')
        retreat=urgent or len(self.visible)>1 or not s['wooden_sword'] or repeated
        armed=s['hand']=='wooden_sword' and s['wooden_sword']
        # A confirmed close strike is also useful to create room to escape.
        # Never chase a second enemy, swing blindly or turn towards a creeper.
        if aimed and armed and (not retreat or ray.get('distance',99)<=2.25):
            self.target=mob.get('id')
            self.attack_start=self.gain=now
            self.closest=d
            self.note.update(mode='melee',confirmed_ray=True,counter=retreat,alarm='近身防御 '+name)
            return e.note('防御出剑','贴身反击，下一步复查退路' if retreat else '准星确认近敌，出剑后复查','attack')
        if retreat:
            if (armed and not aimed and len(self.visible)==1 and d<=1.6
                    and abs(mob['dy'])<=1.25 and now-self.counter_aim>=48):
                turn=e._turn_towards(s,bearing(xy(s),self.last_pos))
                pitch=math.degrees(math.atan2(1.62-mob['dy']-(.46 if name=='Spider' else 1.08),max(d,.1)))
                aim=turn or e._pitch_towards(s,pitch,8)
                if aim:
                    self.counter_aim=now
                    self.note.update(mode='check',alarm='贴身威胁')
                    return e.note('防御对准','只校准一次，重新确认准星后才能反击',aim)
            return self.leave(e,s,'血量不足、连续受击、无剑或多敌，停止常规任务')
        if now<self.escape_until and not aimed:
            return self.leave(e,s,'保持撤离，避免刚转身就折返',extend=False)
        # A distant skeleton has the range advantage. Do not charge across
        # a gully, into water, or up an obstructed ledge.
        if not aimed and (d>(5.5 if name=='Skeleton' else 6) or abs(mob['dy'])>1.5):
            return self.leave(e,s,'远程或隔层威胁，离开射线和危险区域')
        if self.attack_start is None or self.target!=mob.get('id'):
            self.target=mob.get('id')
            self.attack_start=self.gain=now
            self.closest=d
        if d<self.closest-.3:
            self.closest=d
            self.gain=now
        if not aimed and (now-self.attack_start>=160 or now-self.gain>=64):
            self.attack_start=None
            return self.leave(e,s,'交战超时或无法接近，停止追敌')
        self.note.update(mode='melee',alarm='近身防御 '+name)
        if s['hand']!='wooden_sword':
            return e.note('防御换剑','可见单个近敌，先装备木剑','equip_sword')
        yaw=bearing(xy(s),self.last_pos)
        turn=e._turn_towards(s,yaw)
        if turn:return e.note('防御对准','转向当前可见敌人',turn)
        height=.46 if name=='Spider' else 1.08
        pitch=math.degrees(math.atan2(1.62-mob['dy']-height,max(d,.1)))
        look=e._pitch_towards(s,pitch,8)
        if look:return e.note('防御对准','按敌人身体高度调整视角',look)
        if d<1.1 or e.blocked or (e.terrain and (
                e.terrain.straight(s,s['yaw'],1.85,{})[1] or e.hazard(s) or e._wet_ahead(s))):
            return self.leave(e,s,'未命中且前路不安全，脱离接触')
        step='forward_jump' if e.grid is not None and e.column(s)[3]!=1 else 'forward'
        return e.note('防御接近','只接近可见且道路安全的单个近敌',step)

    def avoid_reentry(self,e,s,reach):
        if not self.recent or not e.terrain or e.landing or e.swimming:return
        now=e.mem.ticks
        here=xy(s)
        current=self.risk(here,now)
        future=self.risk(project(s,0,reach),now)
        if future>current+.5 and future>=2:
            return self.leave(e,s,'避免折返前面的近期受袭区域')

