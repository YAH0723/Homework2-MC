from .base import TaskTeacher


class SurviveDayTeacher(TaskTeacher):
    """Full-day scheduler. Respect game ticks, including time spent in water."""
    def __init__(self, expert):
        super().__init__(expert)
        self.pick_target = None

    def choose(self, s, p, t):
        e = self.e
        ticks = e.mem.ticks
        protect=e.field.settle(e,s,p,t,min(e.shelter_tick,12000))
        if protect:
            if e.prey:
                e.step_note['hunt_shelter_stop']=(e.prey[0],e.prey_id)
                e.reset_hunt()
                e.hunt_event='庇护接管'
            return protect
        # The cutoff applies only to taking a NEW target. Enemy defense,
        # air and footing checks run upstream of this scheduler.
        if e.prey is not None:
            self.plan='追击原目标并确认肉入包'
            e.step_note['hunt_continued']=e.prey_id
            return self.pursue(s,p)
        if s['meat'] and s['food'] < 19:
            self.plan = '优先进食'
            return e.note('进食', '有食物且饥饿值低于 19', e.eat(s))
        if e.wall and not s['wooden_pickaxe']:
            self.plan='离开矿道后补镐'
            return e._retreat(s,'木镐耗尽，保留石壁记忆，先原路出洞')
        # Only provision a pair on the initial build. Once observed, use
        # the spare until it too breaks, without returning for every loss.
        picks = int(s['wooden_pickaxe'])
        if self.pick_target is None:
            self.pick_target = 1 if picks else 2
        if picks >= 2:
            self.pick_target = 1
        e.step_note.update(pick_stock=picks, pick_target=self.pick_target)
        if picks < self.pick_target or not s['wooden_sword']:
            self.plan = '开局备木剑和两把木镐' if self.pick_target == 2 else '补充损耗工具'
            move = self.build(s, p, t, 'day')
            if move:
                return move
        if e.wall and (s['coal'] or s['torch']):
            self.plan='带煤离开矿道'
            return e._retreat(s,'已有照明材料，先沿原路出矿道')
        if s['coal'] and s['stick'] and not s['torch']:
            self.plan = '留存火把用于庇护照明'
            return e.note('火把', '煤炭入包，先合成火把留作庇护照明', 'craft_torch')
        drop=any(m['name']=='coal' for m in p.get('entities',()))
        recalled=any(e.field.safe_seam(e,q) for q in e.field.seams)
        if e.wall or ((e.probe_origin or drop or recalled or 6 in e.field.places.values()) and not s['torch']):
            self.plan='先完成矿道或可见煤矿操作'
            return self.mine(s,p,t,day=True)
        # Finish the current pursuit, but do not chain a new hunt before
        # revisiting a known outcrop. First complete the safe inland stride.
        if e.field.outcrops.sites and not s['torch'] and s['wooden_pickaxe']:
            if e.landing:
                self.plan="上岸后先离开水边，再复查石壁"
                move=e.relocate(s,'离岸','先离开水边，再从陆地复查石壁')
                if move:return move
            if e.field.outcrops.select(e,s):
                self.plan='复查已发现石壁'
                return self.mine(s,p,t,day=True)
        if ticks < e.hunt_until and s['meat'] < 2 and e.hunt_candidate(s, p):
            self.plan = '沿途狩猎，拾取食物'
            return self.pursue(s, p)
        if s['meat'] and s['food'] == 19:
            self.plan = '补充食物'
            return e.note('进食', '饥饿值出现缺口，利用食物', e.eat(s))
        if s['torch']:
            self.plan = '白天巡查'
            return self.travel(s) or e.explore_route(s, p, '巡查地形', run=True)
        self.plan = '白天搜煤并准备照明'
        return self.mine(s, p, t, day=True)
