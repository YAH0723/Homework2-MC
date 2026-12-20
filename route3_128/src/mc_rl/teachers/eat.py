from .base import TaskTeacher


class EatTeacher(TaskTeacher):
    def choose(self, s, p, t):
        e = self.e
        if s['meat']:
            self.plan = '装备并实际吃下肉'
            move = e.meal_priority(s, p, t)
            if move:
                return move
            self.plan = '已有肉，寻找可跑的干地'
            return self.travel(s) or e.meal(s, p, t)
        self.plan = '为获取食物准备木剑'
        move = self.build(s, p, t, 'eat')
        if move:
            return move
        self.plan = '获取第一份肉'
        return self.pursue(s, p)
