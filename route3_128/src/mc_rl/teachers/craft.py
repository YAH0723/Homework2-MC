from .base import TaskTeacher


class CraftTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '准备木板木棍并放置工作台'
        return self.build(s, p, t, 'craft') or self.gather(s, p)
