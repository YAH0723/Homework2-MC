"""Bound the teacher's sensors. Never pass this memory to the student or to scoring."""
import math
import numpy as np

from mc_rl.privileged import (ANIMALS, BLOCK_CODES, GRID_CELLS, GRID_MAX, GRID_MIN,
                              GRID_SHAPE, grid_index, summarize_privileged)

EYE = 1.62
LIMIT = 10.
HALF_ANGLE = 40.
SLOPE = math.tan(math.radians(HALF_ANGLE))
HISTORY = 240
SUPPORT = 11  # remembered occupied cell, not a mineable resource
AIR = BLOCK_CODES["air"]
LO, HI = np.array(GRID_MIN), np.array(GRID_MAX)
STRIDE = np.array([1, GRID_SHAPE[0]*GRID_SHAPE[2], GRID_SHAPE[0]])
U, V = np.meshgrid(*[np.linspace(-SLOPE, SLOPE, 31)]*2)
RAYS = np.stack((U.ravel(), V.ravel(), np.ones(U.size)), axis=1)
RAYS /= np.linalg.norm(RAYS, axis=1, keepdims=True)


def camera(s):
    yaw, pitch = map(math.radians, (s["yaw"], s["pitch"]))
    a, b, c, d = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
    return np.array([(b, 0, a), (-a*c, d, b*c), (-a*d, -c, b*d)])


def cast(grid, eye, directions, limits, visible=None, hits=None):
    """Voxel DDA. Stop at first non-air cell, including unknown, leaves and water."""
    start = np.floor(eye).astype(int)
    cells = np.tile(start, (len(directions), 1))
    sign = np.sign(directions).astype(int)
    step = 1 / np.maximum(np.abs(directions), 1e-12)
    boundary = (np.where(sign > 0, start+1-eye, eye-start))*step
    active = np.arange(len(directions))
    clear = np.zeros(len(active), dtype=bool)
    while active.size:
        axis = boundary[active].argmin(axis=1)
        t = boundary[active,axis]
        inside = t < limits[active]
        clear[active[~inside]] = True
        active, axis = active[inside], axis[inside]
        cells[active,axis] += sign[active,axis]
        boundary[active,axis] += step[active,axis]
        pos = cells[active]
        active = active[((pos>=LO) & (pos<=HI)).all(axis=1)]
        index = (cells[active]-LO) @ STRIDE
        if visible is not None:
            visible[index] = True
        if hits is not None:
            # Keep only the first surface along each visible ray.
            solid = grid[index] != AIR
            hits[active[solid]] = index[solid]
        active = active[grid[index] == AIR]
    return clear


# The extra scan is teacher-only. A ray to a cell centre must reach that
# surface first. It never reveals a block through a wall or populates memory.
CENTRES = np.array([(x,y,z) for y in range(GRID_MIN[1],GRID_MAX[1]+1)
                    for z in range(GRID_MIN[2],GRID_MAX[2]+1)
                    for x in range(GRID_MIN[0],GRID_MAX[0]+1)], dtype=np.int32)


def surroundings(grid, eye, origin):
    ids = np.flatnonzero(grid != AIR)
    vectors = CENTRES[ids]+.5-eye
    dist = np.linalg.norm(vectors,axis=1)
    # Match the front ray limit: distance to the first face, not its centre.
    eligible = (dist <= LIMIT + math.sqrt(3)/2) & (dist > 1.e-6)
    ids,dist = ids[eligible],dist[eligible]
    if not len(ids):
        return {}
    hits = np.full(len(ids),-1,dtype=int)
    cast(grid,eye,vectors[eligible]/dist[:,None],np.minimum(dist,LIMIT),hits=hits)
    return {tuple(map(int,origin+CENTRES[i])):int(grid[i]) for i in ids[hits==ids]}


class TeacherSight:
    """Keep seen terrain briefly in world coordinates. Never refresh it through walls."""
    def __init__(self):
        self.memory = {}
        self.around = {}
        self.audit = {}

    def observe(self, s, raw, *, panorama=False):
        self.audit = {}
        self.around = {}
        if not raw:
            return raw
        # The symbolic mock does not supply occluders. Still apply range
        # and camera orientation there, without enabling 3-D routing.
        symbolic = raw.get("grid") is None
        grid = np.ones(GRID_CELLS,dtype=np.int8) if symbolic else np.asarray(raw["grid"]).reshape(-1)
        if len(grid) != GRID_CELLS:
            return {}
        xyz = np.array([s[k] for k in "xyz"])
        origin = np.floor(xyz).astype(int)
        eye = xyz-origin + [0,EYE,0]
        basis = camera(s)
        seen = np.zeros(GRID_CELLS, dtype=bool)
        hits = np.full(len(RAYS), -1, dtype=int)
        directions = RAYS @ basis
        if not symbolic:
            cast(grid, eye, directions, np.full(len(RAYS), LIMIT), seen, hits)
            if panorama:
                self.around = surroundings(grid,eye,origin)
        now = s.get("ticks", 0)
        view = np.zeros(GRID_CELLS, dtype=np.int8)
        for key, (block, tick) in list(self.memory.items()):
            x, y, z = (key[j]-int(origin[j]) for j in range(3))
            if now-tick>HISTORY or not (GRID_MIN[0]<=x<=GRID_MAX[0] and GRID_MIN[1]<=y<=GRID_MAX[1] and GRID_MIN[2]<=z<=GRID_MAX[2]):
                del self.memory[key]
                continue
            idx = grid_index(x,y,z)
            if not seen[idx]:
                view[idx] = block
        remembered = np.count_nonzero(view)
        view[seen] = grid[seen]
        # The two occupied cells are contact information, not a scan below the feet.
        for dy in (0,1):
            idx = grid_index(0,dy,0)
            if not seen[idx]:
                view[idx] = grid[idx] if grid[idx] in (7,8) else AIR
        # Forget stale resources as targets even when the solidity is remembered.
        logs, leaves, observed, log_aim = [], [], {}, {}
        for idx in np.flatnonzero(seen):
            key = (int(origin[0]+idx%GRID_SHAPE[0]+LO[0]),
                   int(origin[1]+idx//STRIDE[1]+LO[1]),
                   int(origin[2]+idx//STRIDE[2]%GRID_SHAPE[2]+LO[2]))
            code = int(grid[idx])
            observed[key] = code
            if code == BLOCK_CODES["log"]:
                logs.append(tuple(np.asarray(key)+.5-xyz))
                # A trunk's centre may be hidden by foliage. Aim at the visible
                # patch, choosing a real sampled ray even for a split patch.
                patch = directions[hits == idx]
                vx,vy,vz = patch[(patch @ patch.mean(axis=0)).argmax()]
                log_aim[key] = (math.degrees(math.atan2(-vx, vz)),
                                math.degrees(math.atan2(-vy, math.hypot(vx,vz))))
            elif code == BLOCK_CODES["leaves"]:
                leaves.append(tuple(np.asarray(key)+.5-xyz))
            self.memory[key] = (SUPPORT if code in (2,6,10) else code, now)
        if symbolic:
            for point in raw.get("logs", ()):
                rel = np.asarray(point)-[0,EYE,0]
                u,v,w = basis @ rel
                if w>0 and max(abs(u),abs(v))<=SLOPE*w and np.linalg.norm(rel)<=LIMIT:
                    logs.append(tuple(point))
        entities = []
        for obj in raw.get("entities", ()):
            # Test a point on the body, not the ground below it.
            h = .2 if obj["name"] not in ANIMALS else (.35 if obj["name"] in ("Rabbit","Chicken") else .78)
            if obj['name'] in ('Zombie','Skeleton','Creeper','Spider'):
                h=.46 if obj['name']=='Spider' else 1.08
            rel = np.array([obj["dx"], obj["dy"]+h-EYE, obj["dz"]])
            dist = np.linalg.norm(rel)
            if not .001 < dist <= LIMIT:
                continue
            u,v,w = basis @ rel
            if w<=0 or max(abs(u),abs(v)) > SLOPE*w:
                continue
            if cast(grid,eye,(rel/dist)[None,:],np.array([dist]))[0]:
                entities.append(dict(obj))
        ray = raw.get("ray")
        if ray and not 0 <= ray.get("distance",math.inf) <= LIMIT:
            ray = None
        self.audit = dict(visible_cells=int(seen.sum()), remembered_cells=int(remembered),
                          logs=len(logs), leaves=len(leaves), entities=entities, coal=int((view==6).sum()))
        # These are visible teacher annotations for auditing/auxiliary labels.
        # Never append these fields or any panoramic hint to the student vector.
        self.audit.update(stone=int(np.count_nonzero(seen & (grid==5))),
                          around_surfaces=len(self.around))
        return summarize_privileged(dict(grid=None if symbolic else view, grid_offset=tuple(origin-xyz),
                                         logs=logs, leaves=leaves, log_aim=log_aim, observed=observed,
                                         entities=entities, ray=ray))
