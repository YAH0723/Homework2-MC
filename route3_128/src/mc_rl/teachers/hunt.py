from .base import TaskTeacher


class HuntTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '准备狩猎工具'
        if not s['wooden_sword']:
            self.e.remember_during_craft(s, p)
        move = self.build(s, p, t, 'hunt')
        if move:
            return move
        self.plan = '追猎并拾取肉' if self.e.prey else '寻找可见猎物或肉'
        self.e.check_sighting(s, p)
        return self.pursue(s, p)
