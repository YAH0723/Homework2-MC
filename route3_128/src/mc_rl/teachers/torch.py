from .base import TaskTeacher


class TorchTeacher(TaskTeacher):
    def choose(self, s, p, t):
        if s['coal'] or s['torch']:
            self.plan = '合成并放置火把'
            return self.e.light(s, p, t)
        self.plan = '准备木镐和木棍'
        move = self.build(s, p, t, 'torch')
        if move:
            return move
        self.plan = '寻找煤矿并试挖石壁'
        return self.mine(s, p, t)
