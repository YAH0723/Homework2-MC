from .base import TaskTeacher


class WoodTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '锁定树干并收集原木' if self.e.tree else '寻找可采原木'
        return self.gather(s, p)
