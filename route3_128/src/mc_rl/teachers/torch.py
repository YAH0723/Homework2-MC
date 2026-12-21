from .base import TaskTeacher


class TorchTeacher(TaskTeacher):
    """Secure the torch first when needed, then recover a missing stone sample."""
    def choose(self, s, p, t):
        e = self.e
        cobble_due = 'cobble' not in t.done and not t.collected['cobblestone']
        # Course events persist after an item pops back into inventory.
        # Don't clear the face or resume mining during the pickup window.
        if e.lamp.pending:
            self.plan = '等待火把落稳'
            return e.note('复核照明','观察火把是否掉落回包','sneak')
        placed = e.lamp.confirmed or (bool(t.events.get('torch_placed')) and not e.lamp.failed)
        earned_pick = bool(s['wooden_pickaxe'] or t.collected['wooden_pickaxe'])

        # A drop may arrive before we have tools. Keep it, but do not let
        # early coal bypass the recipe prerequisite for the remaining chain.
        if not (e.wall or s['coal'] or s['torch'] or placed):
            pickup = e.field.pickup_coal(e,s,p)
            if pickup:
                self.plan = '先捡可见煤炭，仍需完成木镐和圆石'
                return pickup

        if not earned_pick or (not s['wooden_pickaxe'] and
                               (placed or not (s['coal'] or s['torch']))):
            self.plan = '准备木镐并为火把留一根木棍'
            move = self.build(s,p,t,'torch')
            if move:return move

        if not placed and (s['coal'] or s['torch']):
            # A nearby safe rock can complete the chain now. Do not lose the
            # placement milestone by postponing it for a distant stone search.
            if cobble_due and not e.lamp.failed and s['wooden_pickaxe'] and not e.wall and not e.landing:
                move = e._try_stone(s,p,ray_only=True)
                if move:
                    self.plan = '先取准星下的安全裸石，补齐圆石'
                    return move
            self.plan = '合成并放置火把，复查实际消耗'
            return e.light(s,p,t)
        if placed and cobble_due:
            self.plan = '已放置火把，只补缺少的圆石'
            return e.prospect(s,p,stone_only=True)
        self.plan = '寻找煤矿并试挖石壁'
        return self.mine(s,p,t)
