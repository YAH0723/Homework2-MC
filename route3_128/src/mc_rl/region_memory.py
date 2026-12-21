"""Long-range exploration memory. Only a free scout may request a new course."""
import math
from collections import Counter, deque

from mc_rl.contact import encounter
from mc_rl.day_safety import lava_contact
from mc_rl.dry_travel import project, xy
from mc_rl.woodcraft import wrap


def zone(xz):
    return tuple(math.floor(v / 8) for v in xz)


class RegionMemory:
    def __init__(self):
        self.visited = Counter()
        self.entries = deque(maxlen=64)
        self.exit_yaw = None
        self.until = -1
        self.loop_size = 0

    def clear_exit(self):
        self.exit_yaw = None
        self.until = -1
        self.loop_size = 0

    def observe(self, s, step):
        point = xy(s)
        cell = zone(point)
        if step > self.until or (self.entries and abs(self.entries[-1][2]-s['y']) > 4):
            self.clear_exit()
        if self.entries:
            last, start, _ = self.entries[-1]
            if cell == last or math.dist(start, point) < 2:
                return
        if not self.visited[cell]:
            self.clear_exit()
        else:
            # A coastline can force a long out-and-back along the same cells.
            # Skip short reversals, but keep looking back for a longer circuit.
            covered = set()
            radius = 0
            for earlier, position, y in reversed(self.entries):
                covered.add(earlier)
                radius = max(radius, math.dist(position, point))
                if earlier != cell or abs(y - s['y']) > 4:
                    continue
                if len(covered) >= 4 and radius >= 10:
                    if not self.loop_size:
                        self.until = step + 12
                    self.loop_size = len(covered)
                    break
        self.entries.append((cell, point, s['y']))
        self.visited[cell] += 1

    @staticmethod
    def corridor(e, s, d):
        if (e.hazard(s,d) or e._wet_ahead(s,d,3.65) or
                lava_contact(e.terrain,s,d,3.6) or encounter(e.terrain,s,d,3.6)):
            return False
        cells, bad = e.terrain.straight(s, s['yaw'] + d, 3.6, {})
        if bad or not cells or any(not e.terrain.stand(*c) for c in cells):
            return False
        now = e.mem.ticks
        return e.guard.risk(project(s,d,3.6),now) <= e.guard.risk(xy(s),now)

    def steer(self, e, s, p, phase):
        if not self.loop_size or not e.terrain or e.mem.decisions > self.until:
            return
        if (e.prey or e.wall or e.shaft_anchor or e.swimming or e.landing or e.field.committed
                or e.exit_origin is not None or e.cross_yaw is not None or e.escape_yaw is not None):
            self.clear_exit()
            return
        if e.blocked or e.looks >= 4:
            self.clear_exit()
            return
        e.step_note['region_loop'] = self.loop_size
        # A bearing is a preference. Re-check every actual stride; the ground
        # eight blocks away is *not* presumed known or traversable.
        if self.exit_yaw is None:
            choices = []
            for d in (0,30,-30,60,-60,90,-90,120,-120,150,-150,180):
                ahead = zone(project(s,d,8.))
                if self.visited[ahead] or not self.corridor(e,s,d):
                    continue
                near = zone(project(s,d,4.))
                score = abs(d)/60 + min(3,self.visited[near]) + e.trail_cost(s,d)
                choices.append((score,d))
            if not choices:
                e.step_note['region_fallback'] = 'no_clear_new_exit'
                self.clear_exit()
                return
            self.exit_yaw = s['yaw'] + min(choices)[1]
        d = wrap(self.exit_yaw - s['yaw'])
        turn = e._turn_towards(s, self.exit_yaw)
        if not self.corridor(e, s, d if turn else 0):
            self.clear_exit()
            return
        e.step_note['region_exit_yaw'] = self.exit_yaw
        e.lane = self.exit_yaw
        e.travel = 0
        if turn:
            return e.note(phase,'跨区回到旧路线，朝未访问区域转向',turn)
        return e.walk(s,p,phase,'复核近处落脚点，走向未访问区域')
