from .base import TaskTeacher


class HuntTeacher(TaskTeacher):
    def choose(self, s, p, t):
        count = int(t.collected['meat'])
        self.plan = '准备狩猎工具'
        if count and s['life'] < 14 and not self.e.prey:
            if (s['meat'] and s['food'] < 18
                    and not self.e.feedback.blocked(self.e.eat(s))):
                self.plan = '已有狩猎收获，补充食物以恢复生命'
                return self.e.note('狩猎补给','吃掉库存不影响累计获得的肉量',self.e.eat(s))
            rest = self.recover_health(s,14)
            if rest:return rest
        follow = self.hunt_ready(s,p)
        if follow:return follow
        move = self.build(s, p, t, 'hunt')
        if move:
            return move
        self.plan = f'累计获得 {count} 块肉，继续寻找猎物或拾取至 3 块'
        self.e.check_sighting(s, p)
        return self.pursue(s, p)
