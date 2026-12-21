from mc_rl.privileged import MEAT_DROPS
from .base import TaskTeacher


class SurviveDayTeacher(TaskTeacher):
    """Full-day scheduler. Respect game ticks, including time spent in water."""
    local_wood_only = True

    def __init__(self, expert):
        super().__init__(expert)
        self.pick_target = None

    def prepare_hunt(self, s, p, t, target):
        e = self.e
        # Only build the sword if it can be completed from current supplies.
        # Keep the original lead through the recipe, even across a camera turn.
        if target and target[0] in MEAT_DROPS:
            e._preparation = None
            self.plan = '先拾取已掉落的肉'
            return self.pursue(s,p)
        placed = t.events.get('table_placed') and not e.new_table
        boards = 2 + (0 if s['stick'] else 2) + (0 if placed or s['crafting_table'] else 4)
        # Before leaving the workbench, finish affordable picks. A long
        # chase can put the table out of reach and waste the remaining wood.
        if (placed and s['table_near']>.5 and s['wooden_sword'] and
                not (s['torch'] or s['coal']) and s['wooden_pickaxe']<(self.pick_target or 1)
                and s['planks']>=3 and s['stick']>=3):
            e.remember_during_craft(s,p)
            self.plan='离开工作台前备好木镐，保留猎物线索'
            wanted = self.pick_target or 1
            if s['planks'] < 3*(wanted-s['wooden_pickaxe']) or s['stick'] < 2*(wanted-s['wooden_pickaxe'])+1:
                wanted = int(s['wooden_pickaxe'])+1
            self.pick_target=wanted
            move=self.build(s,p,t,'day')
            if move:return move
        if not s['wooden_sword']:
            e.remember_during_craft(s,p)
            ready = s['planks'] + 4*s['log'] >= boards
            # A visible cow must not lure an unarmed player away from the
            # only local tree. Keep the normal stock plan while it is viable.
            # No travel solely to satisfy an arbitrary log quota.
            if not (s['wooden_pickaxe'] or s['torch'] or s['coal']) and not (
                    not ready and (p.get('ray') or {}).get('hit')=='entity'):
                self.plan = '记住猎物位置，利用附近木材准备工具'
                if self.pick_target is None:
                    self.pick_target = 2
                move = self.build(s,p,t,'day')
                if move and not e.feedback.blocked(move):
                    return move
            if ready:
                self.plan = '保留猎物位置，先用现有材料做木剑'
                move = self.build(s,p,t,'hunt')
                if move and not e.feedback.blocked(move):
                    return move
        e.check_sighting(s,p)
        self.plan = '沿途狩猎，拾取食物'
        return self.pursue(s,p)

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
            # Pause for a critical meal, keeping the prior tracking window.
            if s['food'] <= 6 and s['meat'] and not e.feedback.blocked(e.eat(s)):
                self.plan='低饥饿值，保留追猎目标先补给'
                return e.note('进食','已有食物，先恢复行动能力',e.eat(s))
            self.plan='追击原目标并确认肉入包'
            e.step_note['hunt_continued']=e.prey_id
            return self.pursue(s,p)
        can_eat = s['meat'] and s['food'] < 20 and not e.feedback.blocked(e.eat(s))
        if can_eat and s['food'] < 19:
            self.plan = '优先进食'
            return e.note('进食', '有食物且饥饿值低于 19', e.eat(s))
        if e.wall:
            if s['coal'] or s['torch']:
                self.plan='带煤离开矿道'
                return e._retreat(s,'已有照明材料，先沿原路出矿道')
            if not s['wooden_pickaxe']:
                self.plan='离开矿道后补镐'
                return e._retreat(s,'木镐耗尽，保留石壁记忆，先原路出洞')
            self.plan='继续当前矿道'
            return self.mine(s,p,t,day=True)

        if s['coal'] and not s['torch'] and (s['stick'] or s['planks']>=2 or s['log']):
            self.plan='先利用已有材料合成火把'
            move=e.light(s,p,t,day=True)
            if move and not e.feedback.blocked(move):
                return move
        if not (s['coal'] or s['torch']):
            pickup=e.field.pickup_coal(e,s,p)
            if pickup:
                self.plan='先拾取眼前的煤'
                return pickup

        target = e.hunt_candidate(s,p) if s['meat'] < 2 else None
        if ticks >= e.hunt_until:
            e._preparation = None
            if target and target[0] not in MEAT_DROPS:
                target = None
        if (target and target[0] in MEAT_DROPS) or (not s['meat'] and (target or e._recent_lead(s))):
            return self.prepare_hunt(s,p,t,target)

        if s['torch']:
            if target:
                return self.prepare_hunt(s,p,t,target)
            if can_eat:
                self.plan = '已有照明材料，利用食物补充饥饿缺口'
                return e.note('进食','有食物且饥饿值出现缺口',e.eat(s))
            self.plan='白天巡查'
            return self.travel(s) or e.explore_route(s,p,'巡查地形',run=True)
        if s['coal']:
            # With no stick, only look for its ingredients. Do not replace a
            # broken pick or start a second mine for coal already in the bag.
            if not (s['stick'] or s['planks']>=2 or s['log']):
                self.plan='找木材补充火把所需木棍'
                move=self.gather(s,p)
                if move:return move
            self.plan='保留煤炭，沿途观察'
            return self.travel(s) or e.explore_route(s,p,'探索地形')
        # Only provision a pair on the initial build. Once observed, use
        # the spare until it too breaks, without returning for every loss.
        picks = int(s['wooden_pickaxe'])
        if self.pick_target is None:
            self.pick_target = 1 if picks else 2
        if picks >= 2:
            self.pick_target = 1
        e.step_note.update(pick_stock=picks, pick_target=self.pick_target)
        if picks < self.pick_target or not s['wooden_sword']:
            self.plan = '备木剑和两把木镐' if self.pick_target == 2 else '备齐木剑和一把木镐'
            move = self.build(s, p, t, 'day')
            if move and not e.feedback.blocked(move):
                return move
        recalled=any(e.field.safe_seam(e,q) for q in e.field.seams)
        can_mine=bool(s['wooden_pickaxe']) and not s['coal'] and not s['torch']
        if can_mine and (e.probe_origin or recalled or 6 in e.field.places.values()):
            self.plan='先完成矿道或可见煤矿操作'
            return self.mine(s,p,t,day=True)
        # Finish the current pursuit, but do not chain a new hunt before
        # revisiting a known outcrop. First complete the safe inland stride.
        if can_mine and e.field.outcrops.sites:
            if e.landing:
                self.plan="上岸后先离开水边，再复查石壁"
                move=e.relocate(s,'离岸','先离开水边，再从陆地复查石壁')
                if move:return move
            if e.field.outcrops.select(e,s):
                self.plan='复查已发现石壁'
                return self.mine(s,p,t,day=True)
        if target:
            return self.prepare_hunt(s,p,t,target)
        if can_eat:
            self.plan = '补充食物'
            return e.note('进食', '饥饿值出现缺口，利用食物', e.eat(s))
        if can_mine:
            self.plan = '白天搜煤并准备照明'
            return self.mine(s, p, t, day=True)
        self.plan = '附近木材不足，沿途找食物，遇树再采'
        return self.travel(s) or e.explore_route(s, p, '探索地形')
