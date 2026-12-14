"""Teacher-only recovery when a nearby living entity prevents task progress."""
from collections import deque
import math

from mc_rl.features import HORIZONTAL_MOVES

LIVING = frozenset(('Horse','Donkey','Mule','Llama','Cow','Pig','Sheep','Chicken','Rabbit',
                    'Zombie','Skeleton','Spider','Creeper','mob'))


class EntityBlocker:
    def __init__(self):
        self.anchor = None
        self.since = 0
        self.hits = deque()
        self.last_tick = None
        self.attacks = 0
        self.cooldown = 0
        self.note = {}

    def decide(self, state, priv, proposal, enabled=True):
        self.note = {}
        if not enabled or not all(k in state for k in ('ticks', 'x', 'z')):
            self.anchor = None
            self.hits.clear()
            self.attacks = 0
            return None
        now = state['ticks']
        position = (state['x'], state['z'])
        if self.anchor is None or math.dist(position, self.anchor) >= .35:
            self.anchor, self.since = position, now
            self.hits.clear()
            self.attacks = 0
        while self.hits and now-self.hits[0] > 96:
            self.hits.popleft()
        ray = (priv or {}).get('ray') or {}
        close = (ray.get('hit') == 'entity' and ray.get('type') in LIVING
                 and 0 <= ray.get('distance', 99) <= 2.8)
        # Repeated turns can clear the standard stuck counter without moving.
        # Count separate near-entity observations while the task remains blocked.
        if close and self.last_tick != now:
            self.hits.append(now)
        self.last_tick = now
        intentional = (proposal in HORIZONTAL_MOVES or proposal in ('chop','mine_hold','equip_pickaxe','equip_air')
                       or proposal.startswith(('turn_','look_','fine_')))
        if not (close and intentional and len(self.hits) >= 3 and now-self.since >= 16
                and now >= self.cooldown):
            return None
        self.note = dict(entity=ray['type'],distance=ray['distance'],stationary_ticks=now-self.since,
                         recent_hits=len(self.hits),resume_proposal=proposal,attacks=self.attacks)
        if self.attacks >= 6:
            self.cooldown = now+80
            self.attacks = 0
            self.hits.clear()
            self.note['event'] = 'entity_blocker_cooldown'
            return None
        if state.get('wooden_sword',0) and state['hand'] != 'wooden_sword':
            self.note['event'] = 'entity_blocker_equip'
            return 'equip_sword'
        self.attacks += 1
        self.note.update(event='entity_blocker_attack',attacks=self.attacks)
        return 'attack'
