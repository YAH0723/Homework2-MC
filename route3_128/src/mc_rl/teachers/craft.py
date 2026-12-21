from .base import TaskTeacher


class CraftTeacher(TaskTeacher):
    def choose(self, s, p, t):
        self.plan = '收齐三根原木，再完成木板、木棍、工作台和实际放置'
        e = self.e
        if t.collected['log'] < 3:
            return self.gather(s,p)
        # A student can place the bench before making sticks. Restore the
        # missing step instead of starting an endless second logging trip.
        if t.events.get('table_placed'):
            if t.collected['planks'] < 4 and s['log']:
                return e.note('补合成','已放工作台，补齐木板里程碑','craft_planks')
            if not t.collected['stick']:
                if s['planks'] >= 2:
                    return e.note('补合成','已放工作台，补齐木棍里程碑','craft_stick')
                if s['log']:
                    return e.note('补合成','为缺少的木棍补木板','craft_planks')
        return self.build(s, p, t, 'craft') or self.gather(s, p)
