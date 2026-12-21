from .base import TaskTeacher


class EatTeacher(TaskTeacher):
    def choose(self, s, p, t):
        e = self.e
        if s['meat']:
            # The first confirmed bite ends this task. Do not sprint once a
            # gap exists, or confuse holding food with having consumed it.
            self.plan = '持肉后立即进食，争取结束时饥饿值至少 18'
            e.step_note['food_before_meal'] = s['food']
            move = e.meal_priority(s, p, t)
            if move:
                if e.feedback.blocked(move) and s['food'] < 20:
                    return e.note('进食复核','餐食未确认，停止消耗饥饿值并等待背包反馈','sneak')
                return move
            self.plan = '已有肉，寻找可跑的干地'
            return self.travel(s) or e.meal(s, p, t)
        follow = self.hunt_ready(s,p)
        if follow:return follow
        self.plan = '为获取食物准备木剑'
        move = self.build(s, p, t, 'eat')
        if move:
            return move
        self.plan = '获取第一份肉'
        e.check_sighting(s,p)
        return self.pursue(s, p)
