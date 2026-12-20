from .base import TaskTeacher


class NightfallTeacher(TaskTeacher):
    """Short horizon: build the bench, prepare a shelter and hold until 16000."""
    def choose(self, s, p, t):
        e = self.e
        ticks = e.mem.ticks
        protect=e.field.settle(e,s,p,t,min(9700,e.shelter_tick))
        if protect:return protect
        if s['meat'] and s['food'] < 17:
            self.plan = '入夜前恢复饥饿值'
            return e.note('进食', '入夜前补充饥饿值', e.eat(s))
        if not t.events.get('table_placed'):
            self.plan = '入夜前备料放台'
            return self.build(s, p, t, 'craft') or self.gather(s, p)
        if ticks < 6200 and not s['wooden_pickaxe']:
            self.plan = '准备挖掘工具'
            return self.build(s, p, t, 'torch') or self.protect(s, p, t)
        if ticks < 7400 and not s['dirt'] and s['log'] < 2:
            self.plan = '补足木材'
            return self.gather(s, p)
        self.plan = '提早选址并封顶'
        return self.protect(s, p, t)
