"""Reusable skill calls. The current teacher decides when to use each one."""
from mc_rl.privileged import MEAT_DROPS


class TaskTeacher:
    local_wood_only = False

    def __init__(self, expert):
        self.e = expert
        self.plan = ''
        self.rest = None

    def recover_health(self, s, threshold):
        # A final-step health requirement cannot be fixed after TaskEnv
        # terminates. Pause only on verified dry ground with food to heal.
        e = self.e
        now = e.mem.ticks
        if s['life'] >= threshold:
            self.rest = None
            return
        if (s['food'] < 18 or e.prey or e.landing or e.guard.visible
                or not e.terrain or e.terrain.rim or e.guard.active_zones(now)
                or e.task.horizon-now < 200 or not e.terrain.stand(*e.terrain.start)):
            return
        if self.rest is None or s['life'] > self.rest[0]:
            self.rest = (s['life'], now)
        # No regeneration observed within a normal healing window: resume.
        if now-self.rest[1] < 96:
            return e.note('恢复生命', '安全地面短暂停留，检查生命是否恢复', 'sneak')

    def travel(self, s):
        """Recover during free movement only, never before choosing a task."""
        e = self.e
        if e.loop_event:
            e.queue.clear()
            e.lane = e.escape_yaw = None
        if e.cut_goal:
            move=e.continue_cut(s)
            if move:return move
        move = e.clear_low_roof(s)
        if move:
            return move
        if (e.loop_event and e.exit_origin is None and e.terrain and not e.swimming
                and not e.landing and e.cross_yaw is None and not e.approach.exit):
            memory=e.guard.exits.branches
            memory.begin(e,s)
            if memory.route:
                e.exit_origin=(s['x'],s['z'])
                e.exit_until=memory.until
        if e.exit_origin is not None:
            move=e.leave_loop(s)
            if move:return move
        if e.grid is not None and (e.recovery_anchor is not None or e.cross_yaw is not None
                or e.loop_event):
            return e._break_isolation(s)
        if e.landing is not None:
            move = e.relocate(s, '离岸', '沿干地走向内陆，避免重回水中')
            if move:
                return move
        if e.escape_yaw is not None:
            move = e.relocate(s, '绕障', '绕过阻挡，再恢复原任务')
            if move:
                return move
        if e.queue:
            return e.note('调整方向', '换一个角度继续', e.queue.popleft())
        if e.looks >= 5:
            return e.detour(s, '连续观察没有执行移动，重新选路')
        return None

    def gather(self, s, p):
        e = self.e
        # Check front evidence before an old detour. An inland landing remains a safety goal.
        ray=p.get('ray') or {}
        if e.landing is not None and not e.tree and ray.get('type')!='log':
            move=self.travel(s)
            if move:return move
        if e.cut_goal and ray.get('type')!='log':
            move=e.continue_cut(s)
            if move:return move
        return e.wood_route(s, p, local_only=self.local_wood_only)

    def build(self, s, p, t, recipe):
        e = self.e
        return e.workshop(s, p, t, recipe)

    def hunt_ready(self, s, p):
        # Do not leave dropped meat or an ongoing pursuit to make a new sword.
        e = self.e
        candidate = e.hunt_candidate(s,p)
        if e.prey or (candidate and candidate[0] in MEAT_DROPS):
            e._preparation = None
            self.plan = '继续锁定原目标或拾取肉'
            return self.pursue(s,p)
        if not s['wooden_sword']:
            e.remember_during_craft(s,p)

    def pursue(self, s, p):
        e = self.e
        if e.prey is not None or e.hunt_candidate(s, p):
            # Reobserve and check for a shot/drop before pricing any terrain work.
            return e.forage(s, p)
        return self.travel(s) or e.forage(s, p)

    def mine(self, s, p, t, *, day=False):
        e = self.e
        # Mining owns the approach, two-block bore and actual walk back.
        return e.light(s, p, t, day=day)

    def protect(self, s, p, t):
        # Inspect the present site before acting on an old travel alarm.
        return self.e.cover(s,p,t)


class ExtensionTeacher(TaskTeacher):
    def choose(self,s,p,t):
        # Keep optional lesson logic, but run the shared safety checks first.
        e=self.e
        name=e.task.name
        self.plan='扩展任务 '+name
        if name=='combat':
            move=e.combat(s,p,e.mem,t)
        elif name in ('homing','cook'):
            move=getattr(e,name)(s,p,t)
        else:
            raise ValueError('Unknown teacher '+name)
        return e.note(self.plan,'继续原扩展任务',move)
