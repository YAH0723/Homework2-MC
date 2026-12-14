"""Short, feedback-controlled routes for the privileged full-day teacher only."""
from collections import Counter, deque
from heapq import heappop, heappush
import math

from mc_rl.features import HORIZONTAL_MOVES
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, GRID_MIN, GRID_MAX, grid_index

from mc_rl.teacher_sight import SUPPORT

AIR = BLOCK_CODES["air"]
SOLID = frozenset(BLOCK_CODES[k] for k in (
    "log", "leaves", "dirt", "stone", "coal_ore", "sand", "crafting_table")) | {SUPPORT}
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def world(state, point):
    return tuple(state[k] + v for k, v in zip("xyz", point))


def delta(state, point):
    return tuple(v - state[k] for k, v in zip("xyz", point))


class Terrain:
    """World cells (x, feet y, z). Unsupported or unobserved cells are not ground."""

    def __init__(self, state, grid):
        self.grid = grid
        self.origin = tuple(math.floor(state[k]) for k in "xyz")
        x, y, z = self.origin
        self.start = next(((x, h, z) for h in (y, y-1, y-2) if self.stand(x, h, z)), self.origin)

    def block(self, x, y, z):
        ox, oy, oz = self.origin
        x, y, z = x-ox, y-oy, z-oz
        if not (GRID_MIN[0] <= x <= GRID_MAX[0] and GRID_MIN[1] <= y <= GRID_MAX[1]
                and GRID_MIN[2] <= z <= GRID_MAX[2]):
            return 0
        return int(self.grid[grid_index(x, y, z)])

    def stand(self, x, y, z):
        return (self.block(x, y-1, z) in SOLID and self.block(x, y, z) == AIR
                and self.block(x, y+1, z) == AIR)

    def neighbors(self, pos):
        x, y, z = pos
        for dx, dz in DIRECTIONS:
            a, b = x+dx, z+dz
            for step in (0, 1, -1, -2):
                h = y + step
                if not self.stand(a, h, b):
                    continue
                if step > 0 and self.block(x, y+2, z) != AIR:
                    continue
                if step < 0 and any(self.block(a, j, b) != AIR for j in range(h+2, y+2)):
                    continue
                yield (a, h, b), 1 + .45*abs(step) + (.65 if step == -2 else 0)
                break

    def route(self, goal, radius, forbidden, *, partial=False):
        """A* to a standing spot in range, or an improving frontier for distant entities."""
        gx, gy, gz = goal
        def remaining(p):
            return max(0., math.hypot(p[0]+.5-gx, p[2]+.5-gz)-radius)
        def rank(p):
            return remaining(p) + max(0., abs(p[1]-gy)-1.6)
        start = self.start
        best = start
        parent = {start: None}
        cost = {start: 0.}
        heap = [(remaining(start), 0., start)]
        while heap:
            _, g, u = heappop(heap)
            if g > cost[u]:
                continue
            if rank(u) < rank(best):
                best = u
            if remaining(u) < 1e-5 and abs(u[1]-gy) <= 1.6:
                best = u
                break
            for v, step in self.neighbors(u):
                if (u, v) in forbidden or g+step >= cost.get(v, math.inf):
                    continue
                cost[v], parent[v] = g+step, u
                heappush(heap, (g+step+remaining(v), g+step, v))
        else:
            if not partial or best == start:
                return None
        path = []
        while best != start:
            path.append(best)
            best = parent[best]
        return path[::-1]


class Navigator:
    """Keep steering across decisions. Only observed, executed moves penalize edges."""

    def __init__(self):
        self.recent = deque(maxlen=12)
        self.failed = {}
        self.avoid = {}
        self.visited = Counter()
        self.trail = deque(maxlen=90)
        self.relocate = None
        self.relocate_until = 0
        self.walked = 0
        self.next_glance = 10
        self.glance_right = True
        self.goal = self.edge = self.roam = self.lock = None
        self.animal = None
        self.anchor = None
        self.still = self.failures = 0
        self.terrain = None
        self.note = {}

    def observe(self, s, priv, last):
        self.note = {}
        self.terrain = None
        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return
        self.terrain = Terrain(s, grid)
        self.now = s["ticks"]
        self.failed = {k:t for k,t in self.failed.items() if t > self.now}
        self.avoid = {k:t for k,t in self.avoid.items() if t > self.now}
        x, z = s["x"], s["z"]
        cell = (math.floor(x), math.floor(z))
        if not self.trail or cell != self.trail[-1][:2]:
            self.visited[cell] += 1
            self.trail.append((*cell, self.terrain.start[1], s["sky"]))
            self.walked += 1
        if self.walked >= 28 and len(self.trail) >= 28:
            past = list(self.trail)
            recent = past[-28:]
            # Distinct paths can still circle the same patch. Prefer a previous
            # exit, never a point on an unseen map.
            if len({a[:2] for a in recent}) <= 15:
                outside = [q for q in past[:-28] if 4 <= math.hypot(q[0]-x,q[1]-z) <= 8]
                if outside:
                    a,b,h,_ = max(outside,key=lambda q:(q[3],-self.visited[q[:2]]))
                    self.relocate = (a+.5,h,b+.5)
                    self.relocate_until = self.now+224
                    self.roam = None
                self.walked = 0
                self.next_glance = 10
        # Crafting, shelter and deliberate waits do not constitute a stalled route.
        if last not in HORIZONTAL_MOVES and not (last or "").startswith(("turn_", "fine_", "look_")):
            self.goal = None
        if (self.anchor is None or self.goal is None or
                math.hypot(x-self.anchor[0], z-self.anchor[1]) >= .85):
            self.anchor, self.still, self.failures = (x,z), 0, 0
        else:
            self.still += 1
        if last in HORIZONTAL_MOVES and s["stuck"] >= 1:
            self.failures += 1
            if self.edge is not None and self.terrain.start == self.edge[0]:
                self.failed[self.edge] = self.now + 88
                self.note["replan"] = "blocked_edge"
        if last in HORIZONTAL_MOVES and self.edge and self.goal:
            # The eight-tick macro can overshoot a corner by a whole cell.
            # Repeated real motion along the same approach can be a loop even
            # when the displacement-based "stuck" flag is always zero.
            step = (self.goal, self.edge)
            self.recent.append((self.now, step))
            if sum(k == step and self.now-t <= 240 for t,k in self.recent) >= 3:
                self.note.update(replan="route_cycle", skipped=self.goal)
                self.avoid[self.goal] = self.now + 320
                self.failed[self.edge] = self.now + 88
                self.roam = self.lock = self.animal = self.goal = None
                self.recent.clear()
        self.edge = None
        if self.failures >= 4 or (self.goal is not None and self.still >= 14):
            self.note["replan"] = "no_progress"
            if self.goal is not None:
                self.avoid[self.goal] = self.now+240
            self.roam = self.lock = self.animal = self.goal = None
            self.still = self.failures = 0

    def plan(self, s, kind, goal, radius, partial=False):
        """Return a macro, 'arrived', or None. No plan crosses unobserved terrain."""
        key = (kind, *map(math.floor, goal))
        if key in self.avoid:
            return None
        t = self.terrain
        path = t.route(goal, radius, self.failed, partial=partial)
        if path is None:
            if s["pitch"] < 20 and not any(t.neighbors(t.start)):
                self.note.update(kind=kind, goal=goal, replan="inspect_ground")
                return "look_down"
            self.avoid[key] = self.now+96
            return None
        self.goal = key
        self.note.update(kind=kind, goal=goal, path=path[:10], length=len(path))
        if not path:
            return "arrived"
        self.edge = (t.start, path[0])
        x, y, z = t.start
        a, h, b = path[0]
        dx, dz = a-x, b-z
        straight = 1
        for j, v in enumerate(path[1:5], 2):
            if v != (x+j*dx, h, z+j*dz):
                break
            straight += 1
        # The 8-tick forward macro moves more than one cell. Follow a straight
        # stretch and avoid changing heading solely to recenter by a fraction.
        yaw = math.degrees(math.atan2(-dx, dz))
        angle = (yaw-s["yaw"]+180) % 360 - 180
        if abs(angle) > 100 and len(path) <= 2 and h == y and abs(angle) >= 165:
            return "back"
        if abs(angle) >= 40:
            return "turn_right_big" if angle > 0 else "turn_left_big"
        if abs(angle) >= 12:
            return "turn_right" if angle > 0 else "turn_left"
        if abs(s["pitch"]) > 40:
            return "look_level"
        if h > y:
            return "forward_jump"
        if len(path) == 2 and h == y and path[1][1] == y:
            # Aim for the last two flat cells in one shorter diagonal stride.
            # Only cut an open corner or slide along a confirmed solid wall.
            ex, _, ez = path[1]
            if abs(ex-x) == abs(ez-z) == 1:
                side = (ex-dx, y, ez-dz)
                clear = t.stand(*side) or t.block(*side) in SOLID
                if clear and (t.start, side) not in self.failed:
                    self.note["corner"] = True
                    return "forward_right" if dx*(ez-z)-dz*(ex-x) > 0 else "forward_left"
        if (kind == "scout" and straight >= 5 and h == y and s["food"] >= 12
                and not s["stuck"] and all(t.block(x+j*dx,y+2,z+j*dz) == AIR for j in range(6))):
            return "sprint_jump"
        return "forward"

    def scout(self, s, priv):
        """Commit to a reachable local destination, favor new ground and daylight."""
        t = self.terrain
        if self.relocate and self.now < self.relocate_until:
            action = self.plan(s, "return_trail", self.relocate, 1.4, partial=True)
            if action and action != "arrived":
                self.note["source"] = "footprints"
                return action
            self.relocate = None
        if self.walked >= self.next_glance and abs(s["pitch"]) < 40:
            self.next_glance = self.walked+12
            self.glance_right = not self.glance_right
            self.note["replan"] = "scan_horizon"
            return "turn_right_big" if self.glance_right else "turn_left_big"
        if self.roam and math.hypot(self.roam[0]-s["x"], self.roam[2]-s["z"]) > 1.4:
            action = self.plan(s, "scout", self.roam, .6)
            if action and action != "arrived":
                return action
        self.roam = None
        x, y, z = t.start
        candidates = []
        for radius in (6, 4, 3):
            for angle in range(0, 360, 30):
                r = math.radians(angle)
                a, b = x-round(radius*math.sin(r)), z+round(radius*math.cos(r))
                for dy in (0, -1, 1, -2, 2):
                    if not t.stand(a,y+dy,b):
                        continue
                    goal = (a+.5,y+dy,b+.5)
                    turn = abs((angle-s["yaw"]+180)%360-180)
                    seen = sum(self.visited[(a+i,b+j)] for i,j in DIRECTIONS+((0,0),))
                    cost = min(20,seen)*2 + turn/50 - radius*.35 + abs(dy)*.45
                    if t.block(a,y+dy-1,b) == BLOCK_CODES["leaves"]:
                        cost += 1.5
                    candidates.append((cost,goal))
                    break
        for _, goal in sorted(candidates)[:10]:
            action = self.plan(s, "scout", goal, .6)
            if action and action != "arrived":
                self.roam = goal
                return action
        # Inspect the near ground when the current view only shows the horizon.
        if s["pitch"] < 20:
            self.note["replan"] = "inspect_ground"
            return "look_down"
        # Confined space: open a confirmed face or walk out in a checked direction.
        ray = priv.get("ray") or {}
        if ray.get("type") in ("leaves", "log") and ray.get("distance",9) < 2.4:
            self.note["replan"] = "clear_exit"
            return "chop"
        for v, _ in t.neighbors(t.start):
            action = self.plan(s, "exit", (v[0]+.5,v[1],v[2]+.5), .1)
            if action and action != "arrived":
                return action
        self.note["replan"] = "no_walkable_exit"
        return "look_level" if abs(s["pitch"]) > 45 else "turn_right_big"
