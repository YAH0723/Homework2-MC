from .base import TaskTeacher


class ToolsTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '先收齐三根原木并实际放台，再做剑、持剑和制镐'
        if t.collected['log'] < 3:
            return self.gather(s,p)
        if t.events.get('hold_sword') and s['wooden_pickaxe'] and not t.events.get('table_placed'):
            return self.build(s,p,t,'craft') or self.gather(s,p)
        return self.build(s, p, t, 'tools') or self.gather(s, p)
