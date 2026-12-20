from .base import TaskTeacher


class ShelterTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '确认竖井并封顶驻留' if self.e.shaft_anchor else '选取安全地面'
        return self.protect(s, p, t)
