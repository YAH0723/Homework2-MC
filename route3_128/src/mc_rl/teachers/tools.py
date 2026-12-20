from .base import TaskTeacher


class ToolsTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '制作并装备木剑' if not s['wooden_sword'] else '制作木镐'
        return self.build(s, p, t, 'tools') or self.gather(s, p)
