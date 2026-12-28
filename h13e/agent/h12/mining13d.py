"""Resolve only the three excavation intents. The planner's label remains unchanged."""
import math

FAMILY = ('find_wall', 'mine', 'trench')
SEARCH = 60 * 20


class Mining:
    def __init__(self):
        self.search = 0
        self.since = None
        self.counting = False
        self.route = ''
        self.anchor = None
        self.swings = 0
        self.last_cut = -1000
        self.peak = 0
        self.stalls = 0
        self.trials = 0

    def select(self, b, s, k):
        t = s['ticks']
        if self.counting:
            self.search += t - self.since
        self.since = t
        self.counting = False
        self.route = ''
        m = b.mine
        if k not in FAMILY:
            return k
        if b.probe is not None:
            # A new view can flip mine/trench while aiming down. Keep the
            # original geometry, timeout and distance budget of this probe.
            pending = bool(m.steps) or m.step_y is not None
            short_trial = m.source == 'ground' and m.depth < 2.95 and m.landing < 5
            if k != 'find_wall' or pending or short_trial:
                self.route = 'continue'
                return 'mine' if m.source == 'wall' else 'trench'
            return k
        if not s['wooden_pickaxe'] or s['coal'] or s['torch']:
            return k
        self.counting = k == 'find_wall'
        if (self.search >= SEARCH and t >= max(b.probe_next, m.paused_until)
                and s['food'] >= 10 and b.safe10(s) and s['sky']
                and not (b.return_until or b.climb_goal or b.chasing or b.pickup
                         or b.ore_track.collect or b.ore_track.aim is not None
                         or b.field.rescue.pit or b.camp.started)):
            # Excavation.action still checks rock, dirt, footing and hazards.
            self.route = 'trial'
            return 'trench'
        return k

    def started(self):
        if self.route == 'trial':
            self.trials += 1
        self.search = 0
        self.counting = False

    def stalled(self, s):
        # Ignore camera rotation and sub-block jitter. Retain across brief
        # re-entries so cancelling a probe cannot refresh the swing budget.
        pos = (s['x'], s['y'], s['z'])
        stock = (s['cobblestone'], s['dirt'], s['coal'])
        if (self.anchor is None or math.dist(pos, self.anchor) >= .4
                or stock != self.stock or s['ticks'] - self.last_cut > 180):
            self.anchor, self.stock, self.swings = pos, stock, 0
        if self.swings < 6:
            return False
        self.stalls += 1
        self.anchor = None
        return True

    def observe(self, s, op, reason):
        if op == 'chop' and reason in ('mine_drift', 'mine_stairs'):
            self.swings += 1
            self.peak = max(self.peak, self.swings)
            self.last_cut = s['ticks']
