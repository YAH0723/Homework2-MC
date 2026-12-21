from .base import TaskTeacher


class WoodTeacher(TaskTeacher):
    def choose(self, s, p, t):
        count = int(t.collected['log'])
        goal = 1 if count < 1 else 3 if count < 3 else 5
        self.plan = f'已累计 {count} 根原木，继续拾取或采集至 {goal} 根'
        return self.gather(s, p)
