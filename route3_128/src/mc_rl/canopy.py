"""Local descent for the teacher. No new macro or student observations."""
import math
from collections import deque

from mc_rl.contact import encounter
from mc_rl.dry_travel import project
from mc_rl.terrain import SOLID
from mc_rl.woodcraft import face_cell, wrap

TREE = (2, 3)


def on_tree(t):
    return any(t.block(a, h-1, b) in TREE for a, h, b in (t.rim or [t.origin]))


def check_path(t, s, offset, jump):
    """Validate a complete walk or a step up onto the adjacent canopy.

    Only the *initial* unsupported centre is allowed. The footprint must
    keep touching its original support until the centre crosses onto a block.
    Never interpret the bottom of the observed grid as a landing.
    """
    length = 3.15 if jump else 2.3
    if encounter(t, s, offset, length):
        return
    x, y, z = t.origin
    contact = not t.rim
    climbed = False
    high = low = y
    landing = None
    for i in range(1, math.ceil(length/.075)+1):
        r = min(i*.075, length)
        u, v = project(s, offset, r)
        a, b = math.floor(u), math.floor(v)
        for m in (math.floor(u-.3), math.floor(u+.3)):
            for n in (math.floor(v-.3), math.floor(v+.3)):
                if any(t.block(m, h, n) in (7, 8, 12) for h in range(y-3, y+2)):
                    return
                if any(t.block(m, y+h, n) != 1 for h in (range(1,4) if jump else (0,1))):
                    return
        if not contact and (a,b)==(x,z):
            if r>.65 or not any(abs(m+.5-u)<.8 and abs(n+.5-v)<.8 for m,_,n in t.rim):
                return
            continue
        contact = True
        h = next((q for q in range(y+int(jump), y-3, -1) if t.stand(a,q,b)), None)
        if h is None or (not jump and h>low):
            return
        high, low = max(h,high), min(h,low)
        if high-low>2:
            return
        climbed |= h>y and r<1.8
        # Rank the expected stop, not the furthest safety sample. Continue
        # sweeping the full braking distance even after choosing this cell.
        if landing is None and r >= (1.95 if jump else 1.65):
            landing = a,h,b
    if landing and (not jump or climbed):
        return landing


class Descent:
    def __init__(self):
        self.until = self.holds = 0
        self.heading = self.pending = None
        self.recent = deque(maxlen=8)
        self.cooldown = 0
        self.departures = deque(maxlen=10)
        self.dig_target = None
        self.failed = {}
        self.cuts = {}

    def observe(self, e, s, before, previous):
        if not before:
            return
        m = e.mem.last_macro
        moved = math.dist([s[k] for k in 'xyz'], [before[k] for k in 'xyz'])
        self.holds = self.holds+1 if previous=='脱困' and m=='sneak' and moved<.04 else 0
        if self.pending:
            key, op = self.pending
            if m == op:
                now = e.mem.ticks
                self.failed = {k:v for k,v in self.failed.items() if v>now}
                # A stride should not re-enter the same facing/position pair.
                self.failed[key] = now + (320 if moved<.16 else 160)
                self.departures.append((before['x'],before['y'],before['z'],now))
                if moved>=.3:
                    self.release(e)
                    self.until = 0
                    self.cooldown = now+64
            self.pending = None
        if self.dig_target and (previous!='逐层下树' or m not in ('look_down','attack','chop')):
            self.dig_target = None
        if self.dig_target and s['y'] < before['y']-.25:
            self.dig_target = None
            self.release(e)

    def dig(self, e, s, p):
        t = e.terrain
        x,y,z = t.origin
        if t.rim or t.block(x,y-1,z) not in TREE:
            return
        if any(abs(s[k]%1-.5)>.19 for k in ('x','z')):
            return
        # At least one verified floor beneath the target, with no intervening
        # unknown material, liquid or hazard. Look down without auto-centring.
        below = t.block(x,y-2,z)
        if below not in SOLID and not (below==1 and t.block(x,y-3,z) in SOLID):
            return
        cell = x,y-1,z
        if self.cuts.get(cell,0)>=3:
            return
        if t.block(*cell)==2 and below not in (2,5,6):
            return
        if s['pitch']<85:
            return e.note('逐层下树','站稳后向脚下瞄准，每次只检查当前层','look_down')
        ray = p.get('ray') or {}
        if (ray.get('hit')!='block' or ray.get('type') not in ('log','leaves','log2','leaves2')
                or not 0<ray.get('distance',99)<2 or face_cell(s,ray)!=cell):
            return
        self.dig_target = cell
        self.cuts[cell] = self.cuts.get(cell,0)+1
        # Releasing after 8 ticks avoids multi-layer tunnelling in leaves.
        # A log needs sustained work. Do not hold attack over fragile leaves.
        e.step_note['tree_cut'] = cell
        return e.note('逐层下树','复核下层支撑与准星，挖后重新检查高度','attack' if t.block(*cell)==3 else 'chop')

    def choose(self, e, s, p):
        t = e.terrain
        now = e.mem.ticks
        if (not t or e.swimming or e.shaft_anchor or s.get('sealed')
                or abs(s['y']-t.origin[1])>.01 or not on_tree(t)):
            self.until = 0
            self.heading = None
            return
        if now>=self.until:
            # Never own normal travel just because a stale anchor exists.
            if now < self.cooldown and self.holds<2:
                return
            if not (self.holds>=2 or e.loop_event or
                    (t.rim and e.still>=4) or e.blocked>=2):
                return
            self.until = now+240
            self.heading = None
        x,y,z = t.origin
        self.dig_target = None
        if not self.recent or self.recent[-1]!=t.origin:
            self.recent.append(t.origin)
        # Prefer a real descent, then a safe route off the lip. Only climb
        # when a lower landing is unavailable. Keep one heading through turns.
        best = None
        for jump in (False,True):
            for i in range(-12,12):
                d = i*15
                yaw = (s['yaw']+d)%360
                k = t.origin,round(yaw/15)%24,jump
                if self.failed.get(k,0)>now:
                    continue
                land = check_path(t,s,d,jump)
                if not land:
                    continue
                a,h,b = land
                if e.guard.risk((a+.5,b+.5),now):
                    continue
                # Position after coasting can straddle two cells. Compare
                # continuous coordinates, not only voxel ids, to reject A-B-A.
                u,v = project(s,d,1.95 if jump else 1.7)
                if any(now-tick<=240 and abs(h-py)<.5 and math.hypot(u-px,v-pz)<.95
                       for px,py,pz,tick in self.departures):
                    continue
                cost = (h-y)*6 + int(jump)*3 + abs(i)*.12 + 9*self.recent.count(land)
                if t.block(a,h-1,b) not in TREE:
                    cost -= 5
                if self.heading is not None and abs(wrap(yaw-self.heading))<2:
                    cost -= 3
                if best is None or cost<best[0]:
                    best = cost,yaw,land,k
        if not t.rim and (not best or best[2][1]>=y and best[0]>=0):
            op = self.dig(e,s,p)
            if op:
                return op
        if best is None:
            self.heading = None
            self.until = 0
            return
        _,yaw,land,key = best
        self.heading = yaw
        e.step_note['tree_landing'] = land
        turn = e._turn_towards(s, yaw)
        if turn:
            return e.note('主动下树','对准可站立的树冠或低处，转后复查',turn)
        self.heading = None
        if s['pitch']>45:
            return e.note('主动下树','恢复平视复核下一个落点','look_level')
        op = 'forward_jump' if key[-1] else 'forward'
        self.pending = key,op
        e.step_note['tree_move'] = op
        return e.note('主动下树','整步复查支撑，先离开枝叶边缘再沿低处下降',op)

    @staticmethod
    def release(e):
        # Drop the old anchor on movement or exhausted exits. Never renew
        # a stale escape goal because the player is still on a tree.
        e.recovery_anchor = e.cross_yaw = e.cross_goal = None
        e.recovery_level = e.leg_moves = 0
        e.rim_heading = None
        e.ledge_target = None
        e.queue.clear()
        e.track.steps.clear()
        e.loop_event = ''

    def replan(self, e, s):
        self.release(e)
        self.until = 0
        self.heading = None
        e.step_note['stationary_replan'] = True
        return e.note('重选出口','两次制动没有位移，释放旧路线并从侧面重新观察','turn_right_big')
