"""V20 Terrain, limited to dry one-macro collision checks, never a target sensor."""
import math
from mc_rl.privileged import BLOCK_CODES, GRID_MIN, GRID_MAX, grid_index
from mc_rl.teacher_sight import SUPPORT
AIR = 1
SOLID = frozenset((2, 3, 4, 5, 6, 9, SUPPORT))
DIRECTIONS = ((1,0),(0,1),(-1,0),(0,-1))

# Horizontal distance to known water. Cells at least three blocks inland
# carry no extra cost. Always use the teacher's filtered grid.
BANK_OFFSETS = sorted((math.hypot(i,j),i,j) for i in range(-2,3) for j in range(-2,3))


class Terrain:
    """World cells (x, feet y, z). Unsupported or unobserved cells are not ground."""

    def __init__(self, state, grid):
        self.grid = grid
        self.origin = tuple(math.floor(state[k]) for k in "xyz")
        x, y, z = self.origin
        self.has_spikes = BLOCK_CODES['cactus'] in grid
        self.has_water = BLOCK_CODES["water"] in grid
        self._banks = {}
        # A player can remain at the old Y on the edge of the block just
        # removed. A floor seen two cells below is not the player's height.
        self.rim = []
        if abs(state["y"]-y)<.01 and self.block(x,y-1,z)==AIR:
            # The 0.6-wide footprint can overlap only a diagonal support.
            for dx,dz in DIRECTIONS+((1,1),(-1,1),(1,-1),(-1,-1)):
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

    def _step(self, last, a, b):
        """Find a landing within one rise or a total descent of two blocks."""
        x,y,z = last
        ground,feet,head = (self.block(a,y+dy,b) for dy in (-1,0,1))
        if self.has_spikes and BLOCK_CODES['cactus'] in (ground,feet,head):
            return None,'cactus'
        if any(c in (7,8) for c in (ground,feet,head)):
            return None,"liquid"
        if head in SOLID:
            return None,"wall"
        if feet in SOLID:
            ceiling = self.block(x,y+2,z), self.block(a,y+2,b)
            if any(c in (7,8) for c in ceiling):
                return None,"liquid"
            if any(c in SOLID for c in ceiling):
                return None,"wall"
            # The upper edge of the camera often cuts off the space above
            # our own head. A visible step is enough to try one jump.
            if head != AIR:
                return None,"headroom"
            return (a,y+1,b),None
        if feet != AIR:
            return None,"unseen"
        lowest = max(y,self.start[1])-2
        for h in range(y,lowest-1,-1):
            floor = self.block(a,h-1,b)
            if floor in SOLID:
                return (a,h,b),None
            if floor in (7,8):
                return None,"liquid"
            if floor != AIR:
                # Separate occlusion below an already visible first step
                # from an unseen block at foot level or a visible hazard.
                if y>self.start[1] and h==self.start[1]:
                    if self.block(a,h-2,b) in (7,8):
                        return None,"liquid"
                    return None,"behind_step"
                return None,"unseen"
        return None,"drop"

    def straight(self, s, yaw, length, failed):
        """Sweep one macro. Continue past the first step, including downhill."""
        theta = math.radians(yaw)
        cells = []
        last = self.start
        for i in range(1, 11):
            a = math.floor(s["x"]-math.sin(theta)*i*length/10)
            b = math.floor(s["z"]+math.cos(theta)*i*length/10)
            if (a,b)==(last[0],last[2]):
                continue
            if a!=last[0] and b!=last[2]:
                if self._step(last,a,last[2])[1] or self._step(last,last[0],b)[1]:
                    return cells,"corner"
            cell,problem = self._step(last,a,b)
            if problem:
                return cells,problem
            if (last,cell) in failed or (self.start,cell) in failed:
                return cells,"blocked"
            cells.append(cell)
            last = cell
        return cells,None
