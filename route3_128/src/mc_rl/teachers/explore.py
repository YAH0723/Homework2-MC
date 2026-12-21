import math
from .base import TaskTeacher


class ExploreTeacher(TaskTeacher):
    def choose(self, s, p, t):
        e = self.e
        target = next((n for n in (8,16,32) if t.max_dist < n),32)
        self.plan = f'离出生点达到 {target} 格，争取结束时生命至少 18'
        move = self.travel(s)
        if move:return move
        if s['dist'] >= 24:
            rest = self.recover_health(s,18)
            if rest:return rest
        # Do not count distance walked along a loop as displacement. Allow
        # local detours to finish; only reorient on an open, safe corridor.
        if (e.birth and e.terrain and not e.blocked and t.max_dist >= 8
                and s['dist'] < t.max_dist-2 and not e.field.regions.loop_size):
            yaw = math.degrees(math.atan2(e.birth[0]-s['x'],s['z']-e.birth[1]))
            d = (yaw-s['yaw']+180)%360-180
            if e.field.regions.corridor(e,s,d):
                e.lane = yaw
        return e.explore_route(s,p)
