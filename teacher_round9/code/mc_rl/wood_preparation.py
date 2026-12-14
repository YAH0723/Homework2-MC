"""Inventory-based startup for the mining teacher; observed targets only."""
import math


class WoodPreparation:
    def __init__(self):
        self.since = None
        self.collection_done = False
        self.last_logs = None
        self.column = None
        self.column_since = self.progress_at = 0
        self.best_distance = math.inf
        self.avoid = {}
        self.last_cut = None
        self.cut_at = -1000
        self.peeks = 0
        self.drop = None
        self.drop_until = 0
        self.pack_since = None
        self.table_carried = False
        self.minimum = self.preferred = 0
        self.stop_reason = None

    def observe(self, s, p):
        if self.since is None:
            self.since = s['ticks']
        if self.last_logs is not None and s['log'] > self.last_logs:
            self.progress_at = s['ticks']
        self.last_logs = s['log']
        self.avoid = {k: until for k, until in self.avoid.items() if until > s['ticks']}
        drops = [e for e in p.get('entities', [])
                 if e['name'] in ('log', 'log2') and abs(e['dy']) <= 1.5
                 and math.hypot(e['dx'], e['dz']) <= 4]
        if drops:
            e = min(drops, key=lambda e: math.hypot(e['dx'], e['dz']))
            self.drop = tuple(s[k] + e['d'+k] for k in 'xyz')
            self.drop_until = s['ticks'] + 120

    @staticmethod
    def requirements(s):
        """Missing recipes plus three spare picks, a replacement table and raw wood."""
        sword, pick = int(s['wooden_sword'] < 1), int(s['wooden_pickaxe'] < 1)
        table = int(s['crafting_table'] < 1 and not s.get('table_near', 0))
        tool_sticks = sword + 2 * pick
        stick_batches = max(0, math.ceil((tool_sticks - s['stick']) / 4))
        leftovers = s['stick'] + 4 * stick_batches - tool_sticks
        torch_sticks = max(0, 4 - int(s['torch'] // 4)) if s['torch'] < 16 else 0
        torch_batches = max(0, math.ceil((torch_sticks - leftovers) / 4))
        essentials = 2*sword + 3*pick + 4*table + 2*stick_batches + 2*torch_batches
        # Three spare picks (5 each), another table (4), four logs in reserve (16).
        return essentials, essentials + 35

    def ready(self, s):
        self.minimum, self.preferred = self.requirements(s)
        stock = s['planks'] + 4*s['log']
        if stock >= self.preferred:
            self.collection_done = True; self.stop_reason = 'recipe_and_extended_stock'
        return self.collection_done

    def select_column(self, s, p, logs, nav):
        now = s['ticks']
        if self.column is not None:
            distance = math.hypot(s['x']-self.column[0]-.5, s['z']-self.column[1]-.5)
            if distance < self.best_distance - .35:
                self.best_distance = distance; self.progress_at = now
            if now-self.progress_at > 240 or now-self.column_since > 600:
                self.avoid[self.column] = now+400
                nav.note['wood_release'] = 'no_collection_or_approach_progress'
                if nav.lock and (nav.lock[1], nav.lock[3]) == self.column:
                    nav.lock = None
                self.column = None
        candidates = []
        for point in logs:
            x,y,z = (math.floor(s[k]+d) for k,d in zip('xyz',point))
            if (x,z) in self.avoid or not -1.1 <= point[1] <= 4.1:
                continue
            candidates.append((x,z))
        if self.column not in candidates and candidates:
            self.column = min(candidates, key=lambda k: math.hypot(s['x']-k[0]-.5,s['z']-k[1]-.5))
            self.column_since = self.progress_at = now; self.best_distance = math.inf
        if self.column in candidates:
            logs = [q for q in logs if (math.floor(s['x']+q[0]),math.floor(s['z']+q[2])) == self.column]
            if nav.lock and (nav.lock[1],nav.lock[3]) != self.column:
                nav.lock = None
        else:
            logs = [q for q in logs if (math.floor(s['x']+q[0]),math.floor(s['z']+q[2])) not in self.avoid]
        return logs

    def pickup(self, e, s, p):
        """Remember a seen drop briefly while the camera turns; no unseen item query."""
        if self.drop is None or s['ticks'] >= self.drop_until:
            self.drop = None; return None
        dx,dy,dz = (self.drop[j]-s[k] for j,k in enumerate('xyz'))
        distance = math.hypot(dx,dz)
        if distance <= .65:
            self.drop = None
            return 'sneak'  # Allow the next real inventory observation to confirm collection.
        if distance > 4 or abs(dy)>1.7 or s['stuck']>=4:
            self.drop = None; return None
        if e.nav.terrain is not None:
            move = e.nav.plan(s, 'pickup', self.drop, .65, partial=False)
            if move and move != 'arrived':
                return move
            self.drop = None
            return 'sneak' if move == 'arrived' else None
        yaw = math.degrees(math.atan2(-dx,dz))
        return e._turn_towards(s,yaw) or (None if e._hazard_ahead(s,p) else 'forward')

    def peek(self, e, s, p):
        """After a trunk block disappears, inspect above it before scouting elsewhere."""
        ray = p.get('ray') or {}
        same_column=any((math.floor(s['x']+q[0]),math.floor(s['z']+q[2])) == self.column
                        for q in p.get('logs', []))
        if (not self.last_cut or s['ticks']-self.cut_at>100 or self.peeks>=2
                or ray.get('type') == 'log' or same_column):
            return None
        if p.get('observed',{}).get(self.last_cut) != 1:
            return None
        if math.hypot(s['x']-self.last_cut[0]-.5,s['z']-self.last_cut[2]-.5)>4:
            return None
        self.peeks += 1
        return 'look_up' if s['pitch'] > -65 else None

    def record_cut(self, s, p, nav, action):
        if action == 'chop' and (p.get('ray') or {}).get('type') == 'log' and nav.lock:
            key = nav.lock[1:]
            if key != self.last_cut:
                self.last_cut = key; self.peeks = 0
            self.cut_at = s['ticks']

    def info(self, s):
        return dict(elapsed=(s['ticks']-self.since)/20 if self.since is not None else 0,
                    minimum_planks=self.minimum,preferred_planks=self.preferred,
                    collection_done=self.collection_done,stop_reason=self.stop_reason,
                    tree_column=self.column,table_carried=self.table_carried)
