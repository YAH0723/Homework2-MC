from .base import TaskTeacher


class ShelterTeacher(TaskTeacher):
    def choose(self, s, p, t):
        if 'sealed' in t.done:
            left = max(0,400-t.sealed_ticks)
            self.plan = f'复查封顶并驻留，还需 {left} 刻' if left else '留在安全竖井'
        elif self.e.shaft_anchor:
            self.plan = '争取安全下挖三格并封顶'
        else:
            self.plan = '优先寻找能连续下挖三格的井位'
        return self.protect(s, p, t)
