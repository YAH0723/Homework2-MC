"""Episode-local receipts for immediate actions, independent of teacher intent.

Walking, mining, tool recipes at a bench, placing blocks and sealing a shaft
have their own physical checks. A long chop or a quiet night is not a failure.
"""

# Each key names just the evidence relevant to that attempt. A changed input
# or a delayed result releases a retry immediately, even during backoff.
_EVIDENCE = {
    'craft_planks': ('planks', 'log'),
    'craft_stick': ('stick', 'planks'),
    'craft_table': ('crafting_table', 'planks'),
    'craft_torch': ('torch', 'coal', 'stick', 'sealed'),
    'equip_pickaxe': ('hand', 'wooden_pickaxe'),
    'equip_sword': ('hand', 'wooden_sword'),
    'equip_meat': ('hand', 'meat'),
    'eat': ('food', 'meat', 'hand'),
}


class ActionFeedback:
    def __init__(self):
        self.failures = {}

    @staticmethod
    def key(op, s):
        return tuple(s[k] for k in _EVIDENCE[op])

    def observe(self, before, s, mem, note):
        for op, (old, _, until) in list(self.failures.items()):
            if self.key(op, s) != old or mem.decisions >= until:
                del self.failures[op]
        op = mem.last_macro
        if op not in _EVIDENCE:
            return
        key = self.key(op, s)
        previous = self.key(op, before)
        if op.startswith('craft_'):
            gain = key[0] > previous[0]
        elif op == 'eat':
            gain = key[0] > previous[0] or key[1] < previous[1]
        else:
            gain = key[0] != previous[0]
        note['receipt'] = (op, 'changed' if gain else 'unconfirmed')
        if gain or previous != key:
            self.failures.pop(op, None)
            return
        count = self.failures.get(op, (None, 0, 0))[1] + 1
        self.failures[op] = (key, count, mem.decisions + (8 if count >= 2 else 4))
        if count >= 2:
            note['retry_deferred'] = op

    def blocked(self, op):
        return op in self.failures and self.failures[op][1] >= 2
