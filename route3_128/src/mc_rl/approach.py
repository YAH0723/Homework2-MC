"""Feedback for the teacher. Never infer a movement failure from idle frames."""
import math
from collections import deque

STRIDES = {'forward', 'forward_jump', 'sprint_jump'}


def ground(s):
    return s['x'], s['z']


def centre(key):
    return key[1]+.5, key[3]+.5


class Approach:
    """Record completed approaches, not proposed actions or camera rotations."""
    def __init__(self):
        self.window = deque(maxlen=12)
        self.failed = []
        self.exit = None
        self.note = {}

    def observe(self, s, before, key, macro, now, cleared=False):
        self.note = {}
        self.failed = [f for f in self.failed if now < f[2]]
        if before is None:
            return
        pos = ground(s)
        motion = math.dist(ground(before), pos)
        if macro in STRIDES or macro == 'back':
            self.note['stride'] = 'moved' if motion >= .15 else 'blocked'
        gained = [k for k in ('log','meat','coal','torch','wooden_sword','wooden_pickaxe')
                  if s.get(k,0) > before.get(k,0)]
        if gained:
            self.note['gain'] = gained
        if cleared:
            self.note['block_removed'] = True
            self.failed = [f for f in self.failed if math.dist(pos,f[0]) > 3]
        if self.exit and (now >= self.exit[1] or math.dist(pos,self.exit[0]) >= 4
                          or cleared or 'log' in gained):
            self.note['exit_end'] = 'deadline' if now >= self.exit[1] else 'progress'
            self.exit = None
        if (not key or key[0] not in ('log','leaves') or macro=='chop'
                or gained or cleared or macro not in STRIDES | {'back','look_up','look_down',
                  'look_level','turn_left','turn_right','turn_left_big','turn_right_big'}):
            self.window.clear()
            return
        if self.window and self.window[-1][0] != key:
            self.window.clear()
        self.window.append((key,ground(before),macro))

    def stalled(self, s, key, alarm):
        if not alarm or len(self.window) < 12 or key != self.window[-1][0]:
            return False
        if sum(m in STRIDES for _,_,m in self.window) < 2:
            return False
        distance = math.dist(ground(s),centre(key))
        return distance > 4 and math.dist(self.window[0][1],centre(key))-distance <= .35

    def reject(self, s, key, now, why):
        origin = ground(s)
        self.failed.append((origin,centre(key),now+320))
        self.exit = origin,now+160
        self.window.clear()
        self.note.update(failed_entry=key, trigger=why, from_point=origin)

    def excludes(self, s, key):
        pos, goal = ground(s),centre(key)
        if key[0]=='log' and math.dist(pos,goal)<=4:
            return False
        for origin, trunk, _ in self.failed:
            # Only the same approach, not the whole tree or the forest beyond.
            if math.dist(pos,origin)>6 or math.dist(goal,trunk)>3.5:
                continue
            dot=sum((a-t)*(b-t) for a,b,t in zip(pos,origin,trunk))
            if dot > .5*math.dist(pos,trunk)*math.dist(origin,trunk):
                return True
        return False
