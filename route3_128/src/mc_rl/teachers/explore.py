from .base import TaskTeacher


class ExploreTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '增大与出生点的距离'
        return self.travel(s) or self.e.explore_route(s, p)
