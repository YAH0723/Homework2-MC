"""Short, feedback-controlled routes for the privileged full-day teacher only."""
from collections import Counter, deque
from heapq import heappop, heappush
import math

from mc_rl.features import HORIZONTAL_MOVES
from mc_rl.macros import WALK_TURNS
from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, GRID_MIN, GRID_MAX, grid_index

from mc_rl.teacher_sight import SUPPORT

AIR = BLOCK_CODES["air"]
SOLID = frozenset(BLOCK_CODES[k] for k in (
    "log", "leaves", "dirt", "stone", "coal_ore", "sand", "crafting_table", "furnace")) | {SUPPORT}
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def world(state, point):
    return tuple(state[k] + v for k, v in zip("xyz", point))


def delta(state, point):
    return tuple(v - state[k] for k, v in zip("xyz", point))


# Horizontal distance to known water. Cells at least three blocks inland
# carry no extra cost. Always use the teacher's filtered grid.
BANK_OFFSETS = sorted((math.hypot(i,j),i,j) for i in range(-2,3) for j in range(-2,3))


class Terrain:
    """World cells (x, feet y, z). Unsupported or unobserved cells are not ground."""

    def __init__(self, state, grid):
        self.grid = grid
        self.origin = tuple(math.floor(state[k]) for k in "xyz")
        x, y, z = self.origin
        self.has_water = BLOCK_CODES["water"] in grid
        self._banks = {}
        # A player can remain at the old Y on the edge of the block just
        # removed. A floor seen two cells below is not the player's height.
        self.rim = []
        if abs(state["y"]-y)<.01 and self.block(x,y-1,z)==AIR:
            for dx,dz in DIRECTIONS:
                a,b = x+dx,z+dz
                if (abs(a+.5-state["x"])<.80 and abs(b+.5-state["z"])<.80
                        and self.stand(a,y,b)):
                    self.rim.append((a,y,b))
        self.start = self.origin if self.rim else next(
            ((x,h,z) for h in (y,y-1,y-2) if self.stand(x,h,z)), self.origin)

    def bank_cost(self, cell):
        """Soft dry-land preference. It must never block the only path or swimming."""
        if not self.has_water:
            return 0.
        if cell not in self._banks:
            x,y,z = cell
            self._banks[cell] = next((3.-d for d,i,j in BANK_OFFSETS
                                      if any(self.block(x+i,h,z+j)==BLOCK_CODES["water"]
                                             for h in (y-1,y-2,y))), 0.)
        return self._banks[cell]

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

    def straight(self, s, yaw, length, failed):
        """Probe the intended stride. No path search or reading outside the filtered grid."""
        theta = math.radians(yaw)
        x,y,z = self.start
        cells = []
        last = self.start
        for i in range(1, 11):
            a = math.floor(s["x"]-math.sin(theta)*i*length/10)
            b = math.floor(s["z"]+math.cos(theta)*i*length/10)
            if (a,b)==(last[0],last[2]):
                continue
            if a!=last[0] and b!=last[2]:
                if not self.stand(a,y,last[2]) or not self.stand(last[0],y,b):
                    return cells,"corner"
            ground,feet,head = (self.block(a,y+dy,b) for dy in (-1,0,1))
            if any(c in (7,8) for c in (ground,feet,head)):
                return cells,"liquid"
            if feet in SOLID:
                if head in SOLID or self.block(a,y+2,b) in SOLID or self.block(x,y+2,z) in SOLID:
                    return cells,"wall"
                if head!=AIR or self.block(a,y+2,b)!=AIR or self.block(x,y+2,z)!=AIR:
                    return cells,"headroom"
                cell = (a,y+1,b)
            elif head in SOLID:
                return cells,"wall"
            elif self.stand(a,y,b):
                cell = (a,y,b)
            elif head==AIR and self.stand(a,y-1,b):
                cell = (a,y-1,b)
            else:
                return cells,"unseen" if 0 in (feet,head,ground) else "drop"
            if (last,cell) in failed or (self.start,cell) in failed:
                return cells,"blocked"
            cells.append(cell)
            if cell[1]!=y:
                break
            last = cell
        return cells,None

    def water_surface(self, x, h, z):
        # Water costs more than an ordinary step. Unknown headroom is not a lane.
        return (self.block(x,h-1,z) == BLOCK_CODES["water"] and
                self.block(x,h,z) == AIR and self.block(x,h+1,z) == AIR)

    def neighbors(self, pos, *, water=False):
        x, y, z = pos
        for dx, dz in DIRECTIONS:
            a, b = x+dx, z+dz
            for step in (0, 1, -1, -2):
                h = y + step
                wet = water and self.water_surface(a,h,b)
                if not wet and not self.stand(a, h, b):
                    continue
                if step > 0 and self.block(x, y+2, z) != AIR:
                    continue
                if step < 0 and any(self.block(a, j, b) != AIR for j in range(h+2, y+2)):
                    continue
                shore = 0. if water else self.bank_cost((a,h,b))
                yield (a, h, b), (9 if wet else 1) + .45*abs(step) + (.65 if step == -2 else 0) + shore
                break

    def route_start(self, water):
        # Keep the surface height across the jump into the top water block.
        x,y,z = self.start
        if water and self.water_surface(x,y+1,z):
            return (x,y+1,z)
        return self.start

    def route(self, goal, radius, forbidden, *, partial=False, water=False, landing=None):
        """One graph for walking and crossings. With any landing, use zero heuristic."""
        gx, gy, gz = goal
        def remaining(p):
            if landing is not None:
                return 0.
            return max(0., math.hypot(p[0]+.5-gx, p[2]+.5-gz)-radius)
        def rank(p):
            return remaining(p) + max(0., abs(p[1]-gy)-1.6)
        start = self.route_start(water)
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
            if (landing(u) if landing is not None else
                    remaining(u) < 1e-5 and abs(u[1]-gy) <= 1.6):
                best = u
                break
            for v, step in self.neighbors(u, water=water):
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


class CoalSearch:
    """Carry a search bearing across short, terrain-checked waypoints."""

    def __init__(self):
        self.areas = Counter()
        self.area = None
        self.heading = None
        self.resume_heading = None
        self.track = deque(maxlen=80)
        self.last_tick = -math.inf
        self.turn_until = 0
        self.last_progress = 0

    @staticmethod
    def tile(x, z):
        return math.floor(x/8),math.floor(z/8)

    def _revisit(self, x, z, yaw, distance):
        # Project a bearing onto our own footprints only. Unknown terrain
        # is never assumed walkable and no extra world data is requested.
        a = math.radians(yaw)
        cell = self.tile(x-distance*math.sin(a),z+distance*math.cos(a))
        return min(3,self.areas[cell]) if cell != self.area else 0

    def _redirect(self, s):
        x,z = s["x"],s["z"]
        def cost(yaw):
            repeats = sum(self._revisit(x,z,yaw,d) for d in (6,12,18,24))
            turn = abs((yaw-s["yaw"]+180)%360-180)
            old = abs((yaw-self.heading+180)%360-180)
            return 5*repeats + turn/90 + (5 if old<55 else 0)
        self.heading = min((s["yaw"]+a for a in range(0,360,30)),key=cost)%360
        self.turn_until = s["ticks"]+32

    def pause(self, yaw):
        """Remember the search bearing, not a waypoint behind a moving target."""
        if self.resume_heading is None:
            self.resume_heading = self.heading if self.heading is not None else yaw % 360

    def update(self,s):
        now = s["ticks"]
        x,z = s["x"],s["z"]
        cell = self.tile(x,z)
        if cell!=self.area:
            self.areas[cell]+=1
            self.area=cell
        if self.resume_heading is not None or now-self.last_tick>96:
            # Hunt travel is neither a coal-search loop nor a new bearing.
            self.track.clear()
            self.last_progress = now
            if self.resume_heading is not None:
                self.heading, self.resume_heading = self.resume_heading, None
                self.turn_until = now + 32
            else:
                self.heading = s["yaw"] % 360
                self.turn_until = 0
        self.last_tick = now
        if not self.track:
            self.track.append((0.,x,z))
            return None
        length,a,b = self.track[-1]
        step = math.hypot(x-a,z-b)
        if step>=.35:
            self.last_progress = now
            length += step
            self.track.append((length,x,z))
        reason = None
        if any(length-prev>=22 and math.hypot(x-u,z-v)<=4.5
               for prev,u,v in self.track):
            reason = "coal_loop"
        elif now-self.last_progress>=192:
            reason = "coal_blocked"
        elif length-self.track[0][0]>=36:
            start,u,v=self.track[0]
            # A wide arc can miss the origin by several blocks.
            if math.hypot(x-u,z-v)<.45*(length-start):
                reason = "coal_loop"
            else:
                # Keep enough history to detect a large return arc.
                while len(self.track)>1 and length-self.track[0][0]>64:
                    self.track.popleft()
        if reason:
            self._redirect(s)
            self.track.clear()
            self.track.append((0.,x,z))
            self.last_progress = now
        return reason

    def cost(self,s,goal):
        x,z = s["x"],s["z"]
        yaw = math.degrees(math.atan2(x-goal[0],goal[2]-z))
        error = abs((yaw-self.heading+180)%360-180)
        return error/16 + 2*self._revisit(x,z,yaw,8) + self._revisit(x,z,yaw,16)


class Navigator:
    """Keep steering across decisions. Only observed, executed moves penalize edges."""

    def __init__(self):
        self.recent = deque(maxlen=12)
        self.failed = {}
        self.avoid = {}
        self.visited = Counter()
        self.coal = CoalSearch()
        self.trail = deque(maxlen=90)
        self.relocate = None
        self.relocate_until = 0
        self.walked = 0
        self.next_glance = 10
        self.glance_right = True
        self.looks = deque(maxlen=4)
        self.outside = None
        self.outside_tick = self.sky_run = self.exit_moves = self.exit_retry = 0
        self.goal = self.edge = self.roam = self.lock = None
        self.animal = None
        self.detour = None
        self.anchor = None
        self.still = self.failures = 0
        self.terrain = None
        self.note = {}

        self.no_exit = 0

    def observe(self, s, priv, last):
        # Count failed exit scans, not ordinary turns, attacks or deliberate waits.
        if self.note.get("replan") == "no_walkable_exit":
            self.no_exit += 1
        elif last in HORIZONTAL_MOVES or self.note.get("replan") not in ("coal_reorient","cross_water"):
            self.no_exit = 0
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
        self.looks.append(last)
        # A repeated reversal with no intervening step is a contested target,
        # not a movement collision. Release it rather than spinning to face it.
        yaw_loop = (len(self.looks) == 4 and all((m or "").startswith("turn_") for m in self.looks)
                    and all(("left" in a) != ("left" in b)
                            for a,b in zip(self.looks,list(self.looks)[1:])))
        if yaw_loop or tuple(self.looks) in (("look_down","look_up")*2, ("look_up","look_down")*2):
            if yaw_loop and self.goal:
                self.avoid[self.goal] = self.now+120
            if self.lock:
                self.avoid[self.lock] = self.now + 120
            self.goal = self.lock = self.roam = None
            self.looks.clear()
            self.note["replan"] = "yaw_conflict" if yaw_loop else "lost_lock"
        # Preserve the last surface approach, not the map behind it. Brief
        # flashes of sky through a shaft do not overwrite the higher waypoint.
        self.sky_run = self.sky_run + 1 if s["sky"] else 0
        if self.outside and (self.now-self.outside_tick > 2400 or
                math.hypot(x-self.outside[0],z-self.outside[2]) > 20):
            self.outside = None
        if (s["sky"] and abs(s["y"]-round(s["y"])) < .06 and
                (not self.outside or s["y"] >= self.outside[1] or self.sky_run >= 6)):
            self.outside = (x,round(s["y"]),z)
            self.outside_tick = self.now
            self.exit_moves = 0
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
        if last in HORIZONTAL_MOVES and not s["stuck"]:
            self.detour = None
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

    def _lane(self, s, offset, sweep=0., distance=1.85, *, inland=False):
        """Check a short flat footprint, including the insides of diagonal corners."""
        t = self.terrain
        x, y, z = t.start
        if abs(s["y"]-y) > .1 or s["stuck"]:
            return None
        a, b = s["x"], s["z"]
        n = max(8, math.ceil(distance/.2))
        checked = {t.start}
        last = t.start
        edge = None
        for j in range(1,n+1):
            theta = math.radians(s["yaw"] + offset + sweep*j/n)
            a -= distance/n*math.sin(theta)
            b += distance/n*math.cos(theta)
            pos = (math.floor(a),y,math.floor(b))
            if pos != last:
                if (last,pos) in self.failed:
                    return None
                edge = edge or (last,pos)
                last = pos
            for u in (math.floor(a-.29),math.floor(a+.29)):
                for v in (math.floor(b-.29),math.floor(b+.29)):
                    cell = (u,y,v)
                    if cell not in checked:
                        if not t.stand(*cell) or (t.start,cell) in self.failed:
                            return None
                        if inland and t.bank_cost(cell):
                            return None
                        checked.add(cell)
        return edge

    def _stride(self, s, kind, path, straight):
        """Look beyond grid elbows. Keep the camera near a target while sidestepping."""
        x, y, z = self.terrain.start
        if path[0][1] != y or abs(s["pitch"]) > 40 or s["stuck"]:
            return None
        # Do not turn a clear long sprint or a precise short pickup into a curve.
        if (kind == "scout" and straight >= 5 and self.walked < self.next_glance
                and abs((math.degrees(math.atan2(x-path[0][0],path[0][2]-z))-s["yaw"]+180)%360-180) < 12):
            return None
        for a,h,b in reversed(path[:5]):
            if h != y:
                continue
            dx, dz = a+.5-s["x"], b+.5-s["z"]
            d = math.hypot(dx,dz)
            if d < 1.3:
                continue
            heading = math.degrees(math.atan2(-dx,dz))
            diff = (heading-s["yaw"]+180)%360-180
            if not self._lane(s,diff,distance=d):
                continue
            # Commit to the first clear line, never shortcut a cliff to keep speed.
            moves = []
            opposite = "walk_turn_left" if diff > 0 else "walk_turn_right"
            reverse = self.looks and self.looks[-1] == opposite
            # Don't steer 30 degrees to correct half that error. After a
            # curve, keep the bearing if the next stride is safe and useful.
            tolerance = (27 if reverse else 19) if kind == "scout" else 13
            if abs(diff) <= tolerance:
                moves.append(("forward",0,0))
            if WALK_TURNS and 12 <= abs(diff) <= 41 and not (reverse and kind == "scout"):
                sweep = 30 if diff > 0 else -30
                moves.append(("walk_turn_right" if diff>0 else "walk_turn_left",0,sweep))
            if 29 <= abs(diff) <= 61:
                moves.append(("forward_right" if diff>0 else "forward_left",45 if diff>0 else -45,0))
            if 72 <= abs(diff) <= 108 and (kind in ("animal","pickup") or d < 2.65):
                moves.append(("strafe_right" if diff>0 else "strafe_left",90 if diff>0 else -90,0))
            for action,offset,turn in moves:
                edge = self._lane(s,offset,turn)
                if edge:
                    self.edge = edge
                    self.note.update(aim=(a,h,b), steer=action)
                    return action
            break
        return None

    def _bend(self, s, path):
        """Follow a tight elbow into the next tile instead of overshooting it."""
        t = self.terrain
        x,y,z = t.start
        a,h,b = path[0]
        u,k,v = path[1]
        if (h != y or k != y or abs(x-u) != 1 or abs(z-v) != 1
                or abs(s["y"]-y) > .1 or s["stuck"]):
            return None
        side = (x+u-a, y, z+v-b)
        if (t.start,side) in self.failed or not (t.stand(*side) or t.block(*side) in SOLID):
            return None
        # The inside corner must be walkable or a wall to slide along.
        # Both landing cells must be level. Reject liquid and unseen ground.
        bearing = math.degrees(math.atan2(x-u, v-z))
        diff = (bearing-s["yaw"]+180)%360-180
        for angle,move in ((0,"forward"),(45,"forward_right"),(-45,"forward_left"),
                           (90,"strafe_right"),(-90,"strafe_left")):
            if abs(diff-angle) > 12:
                continue
            theta = math.radians(s["yaw"]+angle)
            end = (math.floor(s["x"]-1.75*math.sin(theta)),y,
                   math.floor(s["z"]+1.75*math.cos(theta)))
            if end != path[1] and not (t.stand(*end) or t.block(*end) in SOLID):
                continue
            self.note.update(corner=True,steer="bend",aim=path[1])
            return move
        return None

    def _direct(self, s, key, goal, radius):
        """Travel by bearing until the next stride requires a detour."""
        t = self.terrain
        dx,dy,dz = delta(s,goal)
        distance = math.hypot(dx,dz)
        if distance <= radius:
            if abs(dy)<=1.6:
                return "arrived"
            self.note["obstacle"] = "height"
            return None
        if self.detour and self.detour[0]==key and self.now<self.detour[1]:
            self.note["obstacle"] = "bypass"
            return None
        yaw = math.degrees(math.atan2(-dx,dz))
        diff = (yaw-s["yaw"]+180)%360-180
        tolerance = 19 if key[0]=="scout" else 13
        length = min(1.85,distance)
        line,problem = t.straight(s,yaw,length,self.failed)
        if s["stuck"] or problem in ("liquid","drop","wall","blocked","corner"):
            self.note["obstacle"] = "blocked" if s["stuck"] else problem
            return None
        if abs(diff)>tolerance:
            opposite = "walk_turn_left" if diff>0 else "walk_turn_right"
            if (WALK_TURNS and abs(diff)<=48 and distance>=1.6 and not problem
                    and (not self.looks or self.looks[-1]!=opposite)):
                self.edge = self._lane(s,0,30 if diff>0 else -30)
                if self.edge:
                    return "walk_turn_right" if diff>0 else "walk_turn_left"
            if 32<=abs(diff)<=55 and not problem:
                self.edge = self._lane(s,45 if diff>0 else -45)
                if self.edge:
                    return "forward_right" if diff>0 else "forward_left"
            if abs(diff)>=40:
                return "turn_right_big" if diff>0 else "turn_left_big"
            return "turn_right" if diff>0 else "turn_left"
        if abs(s["pitch"])>40 and key[0] not in ("animal", "pickup", "last_seen"):
            return "look_level"
        # Check the heading that the selected macro will actually execute.
        line,problem = t.straight(s,s["yaw"],length,self.failed)
        if problem=="unseen" and s["pitch"]<25:
            self.note["replan"] = "inspect_ground"
            return "look_down"
        if problem=="headroom" and s["pitch"]>=0:
            self.note["replan"] = "inspect_ceiling"
            return "look_up"
        if problem or not line:
            self.note["obstacle"] = problem or "edge"
            return None
        self.edge = (t.start,line[0])
        self.note.update(path=line,length=len(line))
        if line[-1][1] > t.start[1] and not (
                key[0] in ("log","coal_ore") and len(line)>1 and
                (line[-1][0],line[-1][2]) == (key[1],key[3])):
            return "forward_jump"
        return "forward"

    def plan(self, s, kind, goal, radius, partial=False):
        """Return a macro, 'arrived', or None. No plan crosses unobserved terrain."""
        key = (kind, *map(math.floor, goal))
        if key in self.avoid:
            return None
        t = self.terrain
        self.note.update(kind=kind,goal=goal)
        direct = self._direct(s,key,goal,radius)
        if direct:
            self.goal = key
            self.note.update(mode="direct",steer="close_in" if kind in ("log","coal_ore")
                             and direct=="forward" and radius<=1.2 else direct)
            return direct
        self.note["mode"] = "local_astar"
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
        if self.note.get("obstacle")!="bypass":
            self.detour = (key,self.now+32)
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
        # Already aimed at a visible trunk but the ray missed: approach on
        # that bearing rather than turning away to face the centre of a tile.
        if kind in ("log","coal_ore") and len(path) == 1 and h == y and abs(angle) <= 23:
            edge = self._lane(s,0,distance=1.15)
            if edge and edge[1] == path[0]:
                self.note["steer"] = "close_in"
                return "forward"
        if len(path) >= 2 and (kind in ("scout","return_surface","return_trail") or len(path) > 2):
            move = self._stride(s,kind,path,straight)
            if move:
                return move
        if len(path) >= 2 and kind in ("scout","return_surface","return_trail"):
            bend = self._bend(s,path)
            if bend:
                return bend
        # Side-step one known edge to keep sight of a moving target. Do not
        # blindly move a second cell if the route steps down or ends at water.
        if kind in ("animal","pickup") and 74 <= abs(angle) <= 106 and h == y:
            edge = self._lane(s,90 if angle>0 else -90)
            if edge and edge[1] == path[0]:
                self.note["steer"] = "strafe"
                return "strafe_right" if angle>0 else "strafe_left"
        if abs(angle) > 100 and len(path) <= 2 and h == y and abs(angle) >= 165:
            return "back"
        if 12 <= abs(angle) <= 21 and h > y and not s["stuck"]:
            theta = math.radians(s["yaw"])
            if (math.floor(s["x"]-math.sin(theta)), math.floor(s["z"]+math.cos(theta))) == (a,b):
                self.note["steer"] = "rise"
                return "forward_jump"
        if abs(angle) >= 40:
            return "turn_right_big" if angle > 0 else "turn_left_big"
        if abs(angle) >= 12:
            return "turn_right" if angle > 0 else "turn_left"
        if abs(s["pitch"]) > 40 and kind not in ("animal", "pickup", "last_seen"):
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
                and not s["stuck"] and all(t.block(x+j*dx,y+2,z+j*dz) == AIR
                                           and not t.bank_cost((x+j*dx,y,z+j*dz)) for j in range(6))):
            return "sprint_jump"
        return "forward"

    def shore_path(self, preferred, avoid, can_mine_stone, cut_avoid):
        """Return a path of traversable cells and a separate candidate bank."""
        t = self.terrain
        def centre(cell):
            x,y,z = cell
            return (x+.5,y,z+.5)
        def valid(cell):
            x,y,z = cell
            return (cell != t.start and t.stand(x,y,z)
                    and t.block(x,y-1,z) in (2,4,5,9,SUPPORT)
                    and avoid.get(centre(cell),-1) <= self.now)
        if preferred and valid(tuple(map(math.floor, preferred))):
            path = t.route(preferred,.1,self.failed,water=True)
            if path:
                return path,preferred
        path = t.route(t.start,0,self.failed,water=True,landing=valid)
        if path:
            return path,centre(path[-1])

        # A two-high face isn't a walkable edge. Plan only up to the last
        # water cell. Expert must verify both blocks again before mining.
        def face(cell):
            x,y,z = cell
            if not t.water_surface(x,y,z):
                return None
            for dx,dz in DIRECTIONS:
                a,b = x+dx,z+dz
                goal = (a+.5,y+2,b+.5)
                block = t.block(a,y+1,b)
                if (block in (4,5,9) and (block!=5 or can_mine_stone)
                        and t.block(a,y,b) in (4,5,9) and t.block(a,y+2,b) in (0,AIR)
                        and avoid.get(goal,-1)<=self.now
                        and cut_avoid.get((a,y+1,b),-1)<=self.now):
                    return goal
            return None
        path = t.route(t.start,0,self.failed,water=True,landing=face)
        if path is not None:
            return path,face(path[-1] if path else t.route_start(True))

        # A ledge can hide the first water block below the player. Require
        # visible water on all four sides and a fully checked route out.
        x,y,z = t.start
        def water_side(dx,dz):
            for j in (1,2):
                a,b = x+j*dx,z+j*dz
                if any(t.block(a,h,b)==BLOCK_CODES["lava"] for h in range(y-3,y+2)):
                    return False
                if any(t.water_surface(a,h,b) for h in (y,y-1,y-2)):
                    return True
            return False
        if self.no_exit>=6 and all(water_side(*d) for d in DIRECTIONS):
            def open_water(cell):
                a,h,b = cell
                return t.water_surface(a,h,b) and (a-x)**2+(b-z)**2>=9
            path = t.route(t.start,0,self.failed,water=True,landing=open_water)
            if path:
                return path,None
        return None

    def _toward_surface(self, s, priv):
        # Try to retrace a descent after local work, only while scouting.
        if (not s.get("wooden_pickaxe") or self.outside is None or self.now < self.exit_retry or
                self.now-self.outside_tick < 96 or s["y"] > self.outside[1]-1.5):
            return None
        if self.exit_moves >= 30:
            self.exit_retry = self.now + 160
            self.exit_moves = 0
            return None
        self.exit_moves += 1
        dx,dy,dz = delta(s,self.outside)
        dist = math.hypot(dx,dz)
        yaw = math.degrees(math.atan2(-dx,dz))
        diff = (yaw-s["yaw"]+180)%360-180
        self.note.update(source="surface_memory",entry=self.outside,age=self.now-self.outside_tick)
        # Look toward the remembered way out before asking for a path.
        if abs(diff) >= 42 and dist > 1.0 and self.exit_moves == 1:
            return "turn_right_big" if diff>0 else "turn_left_big"
        action = self.plan(s,"return_surface",self.outside,.85,partial=True)
        if action and action != "arrived":
            return action
        if abs(diff) >= 12 and dist > .5:
            return ("turn_right_big" if diff>0 else "turn_left_big") if abs(diff)>40 else (
                "turn_right" if diff>0 else "turn_left")
        if abs(s["pitch"]) > 10:
            return "look_level"
        ray = priv.get("ray") or {}
        # A two-high lip can be cut back at eye level. Require a confirmed
        # visible face, not an inferred block in the unobserved hillside.
        if (dist < 3.5 and abs(diff)<15 and ray.get("hit")=="block"
                and ray.get("type") in ("dirt","stone","log")
                and ray.get("distance",9)<1.65 and self.exit_moves <= 12):
            self.note["replan"] = "clear_lip"
            return "chop"
        self.exit_retry = self.now+80
        self.exit_moves = 0
        return None

    def _scout_goal(self, s, candidates):
        """Score directions with a straight probe, without running A* for each point."""
        best,score = None,math.inf
        for base,goal in sorted(candidates)[:10]:
            if ("scout",*map(math.floor,goal)) in self.avoid:
                continue
            dx,dy,dz = delta(s,goal)
            yaw = math.degrees(math.atan2(-dx,dz))
            line,problem = self.terrain.straight(s,yaw,min(2.3,math.hypot(dx,dz)),self.failed)
            cost = base + (5 if problem else 0)
            if line:
                cost += 3*self.terrain.bank_cost(line[-1])
            if cost<score:
                best,score = goal,cost
        return best

    def scout(self, s, priv, *, coal=False):
        """Commit to a reachable local destination, favor new ground and daylight."""
        t = self.terrain
        if t.bank_cost(t.start):
            self.note["water_distance"] = round(3-t.bank_cost(t.start),2)
        if self.note.get("replan") == "lost_lock":
            return "turn_right_big"
        if coal:
            reason = self.coal.update(s)
            self.note.update(coal_heading=self.coal.heading, coal_area=self.coal.area,
                             coal_areas=len(self.coal.areas))
            if reason:
                self.note["coal_redirect"] = reason
                self.roam = self.relocate = self.detour = None
            if self.now < self.coal.turn_until:
                diff = (self.coal.heading-s["yaw"]+180)%360-180
                if abs(diff)>=40:
                    self.note["replan"] = "coal_reorient"
                    return "turn_right_big" if diff>0 else "turn_left_big"
                self.coal.turn_until = 0
        # Do not retrace an entire hillside just because a low canopy hid the sky.
        surface = (self._toward_surface(s,priv) if not coal or
                   (self.outside and self.outside[1]-s["y"]>=3 and not s["sky"]) else None)
        if surface:
            self.roam = None
            return surface
        self.note.pop("source",None)
        self.note.pop("entry",None)
        self.note.pop("age",None)
        if not coal and self.relocate and self.now < self.relocate_until:
            action = self.plan(s, "return_trail", self.relocate, 1.4, partial=True)
            if action and action != "arrived":
                self.note["source"] = "footprints"
                return action
            self.relocate = None
        # After recovering a workbench the camera can stay on the feet for
        # an entire expedition. Keep the horizon in view on clear ground.
        if 32 < s["pitch"] <= 55 and self._lane(s,0):
            self.note["replan"] = "lift_gaze"
            return "look_up"
        if self.walked >= self.next_glance and abs(s["pitch"]) < 40:
            self.next_glance = self.walked+12
            self.glance_right = not self.glance_right
            # A glance is part of the next leg. Do not immediately turn back
            # to a stale waypoint, and skip the glance if there is no safe arc.
            if WALK_TURNS:
                sign = 1 if self.glance_right else -1
                if coal:
                    error = (self.coal.heading-s["yaw"]+180)%360-180
                    if abs(error)>25:
                        sign = 1 if error>0 else -1
                edge = self._lane(s,0,30*sign,distance=2.3 if t.has_water else 1.85,inland=True)
                opposite = "walk_turn_left" if sign > 0 else "walk_turn_right"
                if edge and (not self.looks or self.looks[-1] != opposite):
                    self.edge = edge
                    self.roam = self.goal = None
                    self.note.update(replan="scan_horizon",kind="scout",steer="glance")
                    return "walk_turn_right" if sign>0 else "walk_turn_left"
            else:
                self.roam = None
                self.note["replan"] = "scan_horizon"
                return "turn_right_big" if self.glance_right else "turn_left_big"
        # Reconsider a waypoint if a newly visible bank is on its approach.
        # Retain a committed inland detour and the long-term search bearing.
        if self.roam and t.has_water:
            end = tuple(map(math.floor,self.roam))
            dx,_,dz = delta(s,self.roam)
            line,_ = t.straight(s,math.degrees(math.atan2(-dx,dz)),min(2.3,math.hypot(dx,dz)),self.failed)
            if t.bank_cost(end) or (line and t.bank_cost(line[-1])>t.bank_cost(t.start)):
                self.note["bank_reselect"] = True
                self.roam = None
        if self.roam and math.hypot(self.roam[0]-s["x"], self.roam[2]-s["z"]) > 1.4:
            action = self.plan(s, "scout", self.roam, .6)
            if action and action != "arrived":
                return action
        self.roam = None
        x, y, z = t.start
        candidates = []
        for radius in (6, 4, 3):
            # Sample relative to the actual heading, not world-aligned 30°
            # bins that can force a correction on every new waypoint.
            for offset in range(0, 360, 30):
                angle = s["yaw"] + offset
                r = math.radians(angle)
                a, b = x-round(radius*math.sin(r)), z+round(radius*math.cos(r))
                for dy in (0, -1, 1, -2, 2):
                    if not t.stand(a,y+dy,b):
                        continue
                    goal = (a+.5,y+dy,b+.5)
                    turn = abs((angle-s["yaw"]+180)%360-180)
                    seen = sum(self.visited[(a+i,b+j)] for i,j in DIRECTIONS+((0,0),))
                    # Keep a broad bearing instead of zigzagging to the least
                    # visited individual cell. Prefer unbroken ground ahead.
                    cost = min(10,seen)*1.25 + turn/28 - radius*.40 + abs(dy)*.55
                    cost += 5*t.bank_cost((a,y+dy,b))
                    if coal:
                        cost += self.coal.cost(s,goal)
                    if t.block(a,y+dy-1,b) == BLOCK_CODES["leaves"]:
                        cost += 1.5
                    candidates.append((cost,goal))
                    break
        goal = self._scout_goal(s, candidates)
        if goal is not None:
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
        # Foliage is handled by Expert before scouting, including floor safety.
        if ray.get("type") == "log" and ray.get("distance",9) < 2.4:
            self.note["replan"] = "clear_exit"
            return "chop"
        for v, _ in t.neighbors(t.start):
            action = self.plan(s, "exit", (v[0]+.5,v[1],v[2]+.5), .1)
            if action and action != "arrived":
                return action
        self.note["replan"] = "no_walkable_exit"
        return "look_level" if abs(s["pitch"]) > 45 else "turn_right_big"
