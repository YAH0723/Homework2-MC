"""Stateful hunting, using only the route's already filtered observations."""
import math

from mc_rl.privileged import ANIMALS, MEAT_DROPS


LOST_STEPS = 20
_MEAT = dict(zip(ANIMALS, MEAT_DROPS))


def _visible(s, p):
    for e in p.get('entities', ()):
        if e['name'] in ANIMALS + MEAT_DROPS:
            point = tuple(s[k] + e['d' + k] for k in 'xyz')
            yield e['name'], point, e.get('id')


def _distance(a, b):
    return math.sqrt(sum((x - y)**2 for x, y in zip(a, b)))


class HuntLock:
    """The caller owns urgent actions, terrain avoidance and inventory checks."""

    def reset_hunt(self):
        self.prey = self.prey_id = None
        self.prey_until = 0
        self.hunt_event = ''
        self._hunt_skip = []
        self.hunt_steps = 0
        self._source_animal = None
        self._preparation = None
        self._pending_meat = None
        self._swing_at = None
        self._swings = 0
        self._strike_anchor = None
        self._fixed_swings = 0
        self._pursuit_start = 0
        self._last_seen = None
        self._lead = (0., 0.)
        self._last_hunt_call = None
        self._seen_tick = self._strike_tick = None
        self._hunt_lost = 0
        self._hunt_scan = None
        self._scan_started = 0
        self._hunt_strike = self._hunt_proposal = -100

    def meat_collected(self,s,a,mem):
        # Inventory may update before the struck animal vanishes from the table.
        gained={kind for kind in MEAT_DROPS if s.get(kind,0)>a.get(kind,0)}
        skip=[v for v in self._hunt_skip if v[3]>mem.decisions]
        finished=[]
        if self.prey:
            name,loc=self.prey
            expected=_MEAT.get(name,name)
            if gained and expected not in gained:
                # An unrelated item on the way is not this animal's drop.
                self.step_note['other_meat']=sorted(gained)
                return
            if not gained or expected in gained:
                recent=(mem.last_macro=='attack' and self._hunt_proposal==mem.decisions-1
                        or self._strike_tick is not None and mem.ticks-self._strike_tick<=320)
                if name in MEAT_DROPS:
                    finished.append((name,loc,self.prey_id))
                    if self._source_animal:finished.append(self._source_animal)
                elif recent:
                    finished.append((name,loc,self.prey_id))
        for name,loc,uid in finished:
            skip.append((name,loc,uid,mem.decisions+(48 if uid is not None else 6)))
        self.reset_hunt()
        self._hunt_skip=skip
        self.hunt_event='肉已入包'
        self.step_note['meat_credit']=[(n,i) for n,q,i in finished]

    def hunt_candidate(self, s, p):
        """Only for initial acquisition. A closer animal cannot steal a lock."""
        now = self.mem.decisions
        self._hunt_skip = [a for a in self._hunt_skip if a[3] > now]
        pos = tuple(s[k] for k in 'xyz')
        candidates = []
        for name, point, eid in _visible(s, p):
            if any(name == n and (eid == i if eid is not None and i is not None
                                  else _distance(point, q) < 3)
                   for n, q, i, expiry in self._hunt_skip):
                continue
            candidates.append((name, point, eid))
        return min(candidates, key=lambda c: (c[0] in ANIMALS, _distance(pos, c[1])),
                   default=None)

    def _match_hunt(self, visible):
        name, anchor = self.prey
        near = []
        for n, q, eid in visible:
            if n != name:
                continue
            if self.prey_id is not None and eid is not None:
                if self.prey_id == eid:
                    return n, q, eid
                continue
            if _distance(anchor, q) <= min(4, 2.5 + self._hunt_lost):
                near.append((n, q, eid))
        return min(near, key=lambda c: _distance(anchor, c[1]), default=None)

    def _start_hunt(self, target, now):
        self._source_animal=((*self.prey,self.prey_id) if self.prey and
                self.prey[0] in _MEAT and target[0]==_MEAT[self.prey[0]] else None)
        name, point, self.prey_id = target
        self.prey = name, point
        self._hunt_lost = 0
        self._hunt_scan = None
        self._scan_started = 0
        self._hunt_strike = self._hunt_proposal = -100
        self._hunt_progress = self._pursuit_start = now
        self._last_seen = None
        self._lead = (0., 0.)
        self._swings = 0
        self._strike_anchor = None
        self._fixed_swings = 0
        self._swing_at = self._pending_meat = None
        self._seen_tick = getattr(self.mem,'ticks',0)
        self._strike_tick = None
        self._hunt_best = float('inf')
        self.hunt_event = '锁定掉落物' if name in MEAT_DROPS else '锁定猎物'

    def _recent_lead(self, s):
        if self._preparation:
            when, target = self._preparation
            if (self.mem.ticks-when <= 640 and
                    _distance(tuple(s[k] for k in 'xyz'), target[1]) <= 14):
                return target
            self._preparation = None

    def remember_during_craft(self, s, p):
        # Refresh the same animal, even if a second one comes closer.
        lead = self._recent_lead(s)
        if lead:
            seen = self._match_hunt_lead(lead, _visible(s, p))
        else:
            seen = self.hunt_candidate(s, p)
        if seen:
            self._preparation = (self.mem.ticks, seen)

    @staticmethod
    def _match_hunt_lead(lead, visible):
        name, point, uid = lead
        matches = [v for v in visible if v[0] == name and
                   (v[2] == uid if uid is not None else _distance(point, v[1]) <= 2.5)]
        return min(matches, key=lambda v: _distance(point, v[1]), default=None)

    def check_sighting(self, s, p):
        if self.prey or not self._recent_lead(s):
            return
        when, target = self._preparation
        self._preparation = None
        self._start_hunt(target, self.hunt_steps)
        self._seen_tick = when
        self.prey_until = self.hunt_steps + LOST_STEPS

    def confirm_strike(self):
        # Use the executed macro, not merely the teacher proposal. Capture
        # it even when getting out of water takes the next decision.
        if (self.prey and self.mem.last_macro == 'attack'
                and self._hunt_proposal == self.mem.decisions - 1):
            self._hunt_strike = self._hunt_progress = self.hunt_steps + 1
            self._hunt_proposal = -100
            self._swing_at = self.prey[1]
            self._swings += 1
            # Count actual strikes against an unchanged spot only. Do not
            # count proposals, a moving chase, or a long safety interruption.
            if (self._strike_anchor is None or _distance(self._strike_anchor,self.prey[1])>.45
                    or getattr(self.mem,'ticks',0)-(self._strike_tick or 0)>64):
                self._strike_anchor = self.prey[1]
                self._fixed_swings = 0
            self._fixed_swings += 1
            self._strike_tick = getattr(self.mem,'ticks',0)
            self._last_seen = None
            self._lead = (0., 0.)
            # The previous closest approach says nothing about a new chase.
            self._hunt_best = float('inf')

    def _hunt_detour(self,s,phase,reason):
        # _new_course chooses a heading. relocate also needs a live window
        # to execute the turn and the subsequent stride.
        if not getattr(self,'terrain',None) or self.landing:
            return
        if self.escape_yaw is None or self.mem.decisions >= self.escape_until:
            self._new_course(s,False,True)
            self.escape_until=self.mem.decisions+6
        return self.relocate(s,phase,reason)

    def _chase_level(self,s,point,seen):
        # Use only the last observed position, never the hidden animal table.
        if not getattr(self,'terrain',None) or self.swimming or self.landing:return
        dx,dy,dz=(v-s[k] for k,v in zip('xyz',point))
        if abs(dy)<1.6 or abs(s['y']-round(s['y']))>.05:return
        dist=math.hypot(dx,dz)
        planner=self.guard.exits
        goal=tuple(map(math.floor,point))
        if planner.mode=='hunt' and planner.way_goal!=goal:
            planner.clear()
        planner.way_goal=goal
        self.step_note['hunt_height_gap']=round(dy,2)
        # A ledge above a nearby last sighting is out of a level camera's view.
        if (not seen and dist<=4.5 and self._hunt_lost<=5
                and not (planner.mode=='hunt' and planner.path)):
            yaw=math.degrees(math.atan2(-dx,dz))
            turn=self._turn_towards(s,yaw)
            if dist>.6 and turn:return self.note('追猎换层','先看向最后发现猎物的方向',turn)
            angle=math.degrees(math.atan2(.9-dy,max(.5,dist)))
            aim=self._pitch_towards(s,max(-45,min(50,angle)),12)
            if aim:return self.note('追猎换层','按记录高度仰视或俯视，复查同一目标',aim)
        move=planner.step(self,s,'hunt')
        if move:
            self._hunt_scan=None
            return move

    def forage(self, s, p):
        self.confirm_strike()
        if self._last_hunt_call != self.mem.decisions:
            self.hunt_steps += 1
            self._last_hunt_call = self.mem.decisions
        now = self.hunt_steps
        ticks = getattr(self.mem,'ticks',0)
        self.hunt_event = ''
        if not self.prey:
            seen = self.hunt_candidate(s, p)
            if not seen:
                self.hunt_event = '搜索'
                return self.explore_route(s, p, '寻找动物', run=s['food'] >= 10)
            self._start_hunt(seen, now)
        else:
            visible = list(_visible(s, p))
            seen = self._match_hunt(visible)
            name, anchor = self.prey
            # Meat can precede the disappearance of the animal by a frame.
            # Cache the physical drop even while the same animal is still visible.
            if (name in _MEAT and now - self._hunt_strike <= LOST_STEPS+12 and
                    self._strike_tick is not None and ticks-self._strike_tick<=320):
                anchors = (anchor, self._swing_at)
                meat = [c for c in visible if c[0] == _MEAT[name]
                        and min(_distance(c[1], a) for a in anchors) <= 4]
                if meat:
                    pos = tuple(s[k] for k in 'xyz')
                    self._pending_meat = (now, min(meat, key=lambda c: _distance(c[1], pos)))
                if not seen and self._pending_meat and now - self._pending_meat[0] <= 4:
                    then, candidate = self._pending_meat
                    self._start_hunt(candidate, now)
                    self.prey_until = now + LOST_STEPS
                    seen = candidate if then == now else None
            if seen:
                self.prey = seen[:2]
                if seen[2] is not None:
                    self.prey_id = seen[2]
                if self._hunt_lost:
                    self._hunt_progress = now
                    self._hunt_best = float('inf')
                self.hunt_event = self.hunt_event or ('重新捕获' if self._hunt_lost else '跟踪')
                self._hunt_lost = 0
                self._hunt_scan = None
            else:
                self._hunt_lost += 1
                self.hunt_event = self.hunt_event or '暂时丢失'

        name, point = self.prey
        x, y, z = (v - s[k] for k, v in zip('xyz', point))
        d = math.hypot(x, z)
        self.step_goal = point
        drop = name in MEAT_DROPS
        phase = '拾取' if drop else '狩猎'
        if seen:
            self._seen_tick = ticks
            self.prey_until = now + LOST_STEPS
            if d < self._hunt_best - .2:
                self._hunt_progress, self._hunt_best = now, d
        age = ticks - self._seen_tick if self._seen_tick is not None else 0
        if hasattr(self,'step_note'):
            self.step_note.update(unseen_ticks=age, hunt_lost=self._hunt_lost)
        # Short bounded lead from consecutive visible samples only. Never
        # use a predicted position for attack authorization or drop matching.
        if seen and not drop:
            self._lead = (0., 0.)
            if self._last_seen and self._last_seen[0] == self.mem.decisions-1:
                prev = self._last_seen[1]
                vx, vz = point[0]-prev[0], point[2]-prev[2]
                speed = math.hypot(vx,vz)
                if .12 < speed < 2.5:
                    scale = min(.85, .95/speed)
                    self._lead = vx*scale, vz*scale
            self._last_seen = self.mem.decisions, point
        ray = p.get('ray') or {}
        turn = self._turn_towards(s, math.degrees(math.atan2(-x, z)))
        equip = (not drop and s['wooden_sword'] and s['hand'] != 'wooden_sword'
                 and not (getattr(self,'feedback',None) and self.feedback.blocked('equip_sword')))
        identified = self.prey_id is not None and ray.get('id') is not None
        aligned = (ray['id'] == self.prey_id if identified else
                   not turn and abs(d - ray.get('distance', 99)) <= 1.2)
        if seen and aligned and not identified and not drop:
            # Without an entity ID a ray alone cannot disambiguate two
            # overlapping animals. Keep the lock but do not swing blindly.
            for other, q, uid in _visible(s,p):
                if other != name or (other,q,uid) == seen:
                    continue
                dx,dz = q[0]-s['x'], q[2]-s['z']
                if (not self._turn_towards(s,math.degrees(math.atan2(-dx,dz)))
                        and abs(math.hypot(dx,dz)-ray.get('distance',99)) <= 1.2):
                    aligned = False
                    self.hunt_event += '·准星歧义'
                    move=self._hunt_detour(s,phase,'两只动物在准星附近重叠，换站位复核原目标')
                    if move:return move
                    break
        if (seen and not drop and aligned
                and ray.get('type') == name
                and ray.get('distance', 99) <= 3.15):
            if equip:
                return self.note(phase, '先装备木剑，保留同一目标', 'equip_sword')
            if (self._fixed_swings >= (6 if s['hand']=='wooden_sword' else 12)
                    and _distance(self._strike_anchor,point)<=.45
                    and getattr(self,'terrain',None) and not self.landing):
                self._fixed_swings=0
                self.step_note['hunt_reposition']=self.prey_id
                self.hunt_event+='·复查站位'
                cells,bad=self.terrain.straight(s,s['yaw']+180,2.4,{})
                if (not bad and cells and all(self.terrain.stand(*c) for c in cells)
                        and not self.hazard(s,180) and not self._wet_ahead(s,180)):
                    return self.note(phase,'同一位置连续挥击，退一步复核原目标','back')
                move=self._hunt_detour(s,phase,'后方不安全，换角度复核原目标')
                if move:return move
            self.low_roof = None
            self._hunt_proposal = self.mem.decisions
            self.hunt_event += '·攻击'
            return self.note(phase, '准星命中锁定动物，挥击并复查', 'attack')
        # Missing is counted in actual tracking decisions. A safety
        # interruption does not consume the search window.
        # Extra recovery only for an actual strike or a level change. Do not
        # refresh the deadline on every invisible frame or extend stale flat locks.
        if not seen and self._hunt_lost and self._hunt_lost<=32:
            extra=12 if abs(y)>=1.6 or self._hunt_strike>=now-self._hunt_lost-1 else 0
            if extra:
                self.prey_until=max(self.prey_until,now-self._hunt_lost+LOST_STEPS+extra)
        if not seen and now > self.prey_until:
            self._hunt_skip.append((*self.prey, self.prey_id, self.mem.decisions + 32))
            self.hunt_event = '丢失超时'
            self.low_roof = None
            self.prey = self.prey_id = None
            self.prey_until = 0
            if self._hunt_scan:
                self.lane=s['yaw']
                self.travel=0
                self._hunt_scan=None
            return self.explore_route(s, p, '结束追踪', run=s['food'] >= 10)

        if getattr(self,'terrain',None) and self.guard.exits.mode=='hunt' and (abs(y)<1.6 or seen and d<2.5):
            self.guard.exits.clear()
        if seen and now-self._hunt_progress>=18:
            # Change the approach, not the target. A real attack, drop or
            # fresh sighting has priority over the movement watchdog.
            self._hunt_progress=now
            self.hunt_event+='·换位'
            move=self._hunt_detour(s,phase,'接近受阻，换个角度继续追同一目标')
            if move:return move
        if getattr(self,'low_roof',None) is not None:
            # Recheck the original animal and corresponding drop on EVERY
            # clearance frame. Don't consume the chase in a nested terrain loop.
            pending = self.approach.note.get('block_removed')
            if drop or pending or (not seen and age>=80):
                self.low_roof=None
                if abs(s['pitch'])>22:
                    return self.note(phase,'清障后先回平，复查原目标及掉落物','look_level')
            else:
                move=self.clear_low_roof(s)
                if move:return move
        if equip:
            return self.note(phase, '先装备木剑，保留同一目标', 'equip_sword')

        if not (seen and d<=2.5 and abs(y)<2.1) and (seen or self._hunt_lost<=24):
            move=self._chase_level(s,point,seen)
            if move:return move

        # A clear shot above wins. Otherwise commit to a checked detour
        # through the first actual stride, even if the animal is still visible.
        if (getattr(self, 'escape_yaw', None) is not None and self.escape_origin
                and self.mem.decisions < self.escape_until
                and math.dist((s['x'],s['z']), self.escape_origin) < .35):
            move = self.relocate(s,'绕障','保留目标，先沿已选安全通道移动再转回')
            if move:
                return move
        if seen and not drop and d > 2.5:
            dx, dz = self._lead
            self.step_goal = (point[0]+dx, point[1], point[2]+dz)
            bearing = math.degrees(math.atan2(-x-dx, z+dz))
            err = (bearing-s['yaw']+180)%360-180
            # Coarse movement follows the intercept point. Aim precisely only
            # for close combat; do not spend five turns chasing a moving bearing.
            current = (math.degrees(math.atan2(-x,z))-s['yaw']+180)%360-180
            # Don't steer for a one-frame lateral swing when both the target
            # and the interception point remain in the travel corridor.
            if d > 3.15 and abs(err) <= 27 and abs(current) <= 23:
                turn = None
            elif abs(err) >= 32 and (dx or dz):
                turn = 'turn_right_big' if err > 0 else 'turn_left_big'
            elif d > 3.15:
                turn = self._turn_towards(s, bearing)
        # Once at the last location, it is an observation post, not a
        # heading to restore after every search turn. Keep the original ID.
        if not seen and not drop and ((d<=1.4 and abs(y)<1.6) or age>=64) and self._hunt_scan is None:
            if age>=64:
                self.step_goal=None
                self.hunt_event+='·坐标过期'
            diff=(math.degrees(math.atan2(-x,z))-s['yaw']+180)%360-180
            self._hunt_scan='turn_right_big' if diff>=0 else 'turn_left_big'
            self._scan_started=now
        if self._hunt_scan:
            self.step_goal=None
        if turn and d > .45 and self._hunt_scan is None:
            return self.note(phase, '转向当前猎物' if seen else '转向目标最后可见的位置', turn)
        if (getattr(self,'terrain',None) and self._hunt_scan is None
                and not (seen and not drop and d<=3.2 and not self.blocked)
                and (seen or d>2.8 or now-self._hunt_strike>8)):
            move=self.pursuit_route(s,self.step_goal,drop)
            if move:return move
        if drop:
            self.hunt_event += '·捡肉'
            return self.walk(s, p, phase, '走过掉落点，下一帧检查背包')
        if not seen:
            if now - self._hunt_strike <= 8 and d <= 2.8 and self._hunt_lost <= 2:
                ground = math.degrees(math.atan2(1.42 - y, max(d, .35)))
                if s['pitch'] < ground - 13 and (d <= 1.4 or self._hunt_lost <= 2):
                    return self.note(phase, '刚挥击，低头检查附近掉落物', 'look_down')
            if self._hunt_scan:
                # Six 60-degree turns cover a full sweep. Change vantage
                # point instead of spending the remaining window spinning.
                if now-self._scan_started>=6:
                    self.hunt_event+='·换位搜索'
                    if getattr(self,'terrain',None):
                        move=self.relocate(s,phase,'一圈未找回，检查安全通路后换位搜索原目标')
                        if move:return move
                    return self.walk(s,p,phase,'换位复查原目标，保留编号')
                if abs(s['pitch'])>22:
                    return self.note(phase,'回到平视，核对附近是否还有原目标','look_level')
                return self.note(phase,'已到最后位置或坐标过期，单向查看原目标',self._hunt_scan)
            return self.walk(s, p, phase, '靠近最后看到猎物的位置')
        if d <= 3.2:
            height = 1.26 if name in ('Chicken', 'Rabbit') else .9
            aim = self._pitch_towards(s, math.degrees(math.atan2(height - y, max(d, .25))), 9)
            if aim:
                return self.note(phase, '瞄准锁定动物的身体', aim)
            # walk() levels steep cameras. If the body is already centred but
            # the ray still misses, levelling just undoes the previous aim.
            if abs(s['pitch'])>27 and getattr(self,'terrain',None):
                move=self._hunt_detour(s,phase,'已对准但准星未确认猎物，换位复核')
                if move:return move
        return self.walk(s, p, phase, '跟随同一猎物，按移动方向靠近，准星确认后出剑')
