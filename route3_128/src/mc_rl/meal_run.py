"""Teacher-only eat task. Run on clear ground until food actually drops."""
from mc_rl.features import MEAT_ITEMS
from mc_rl.macros import action_mask, MACRO_INDEX
from mc_rl.navigation import ANGLES, SOLID, delta


class MealRun:
    def reset_meal(self):
        self.run_yaw = None

    def meal_priority(self, s, p, t):
        """Called on dry ground before ordinary detours, only for the eat task."""
        if not s['meat'] or not any(s.get(k, 0) >= 1 for k in MEAT_ITEMS):
            self.reset_meal()
            return None
        mask = action_mask(s)
        if mask[MACRO_INDEX['equip_meat']]:
            self.queue.clear()
            return self.note('装备食物', '肉已入包，先换到主手，不必等饥饿值下降', 'equip_meat')
        if mask[MACRO_INDEX['eat']]:
            return self.note('进食', '主手有肉且饥饿值已低于 20，按住使用键', 'eat')
        return None

    def _runway(self, s, d):
        # A 16-tick sprint jump often covers five blocks. Allow a single
        # step up or a gentle descent, but reject walls, liquids and drops.
        clear = 0.
        last = None
        for r in (.65, 1.2, 1.85, 2.5, 3.15, 3.8, 4.45, 5.1, 5.75, 6.4):
            q = self.column(s, d, r)
            floor = next((i for i in (3, 2, 1, 0) if q[i] != 1), None)
            if (floor is None or q[floor] not in SOLID or q[4] != 1
                    or (floor == 3 and q[5] != 1)
                    or (last is not None and abs(floor - last) > 1)):
                break
            last = floor
            clear = r
        return clear

    def meal(self, s, p, t):
        # EatTeacher calls this only after verified pickup and a full food bar.
        phase = '消耗饱和度'
        if self.grid is None:
            return self.walk(s, p, phase, '尝试沿当前方向疾跑跳', run=True)
        if abs(s['pitch']) > 27:
            return self.note(phase, '恢复平视，观察可跑的地面', 'look_level')

        # Keep moving on a usable heading. Do not interrupt a run merely
        # because the periodic resource search would normally scan sideways.
        clear = self._runway(s, 0)
        if self.blocked == 0 and clear >= 5.75:
            self.run_yaw = None
            return self.note(phase, '前方开阔，保持方向持续疾跑跳', 'sprint_jump')
        if self.blocked == 1 and clear >= 1.85:
            return self.note(phase, '实测位移不足，短跳验证落脚点', 'forward_jump')

        # Finish a multi-turn alignment before choosing a different lane.
        # Validate again against the current grid, including after a detour.
        if self.run_yaw is not None:
            off = delta(self.run_yaw - s['yaw'])
            turn = self._turn_towards(s, self.run_yaw)
            if turn and self.looks < 4 and self._runway(s, off) >= 5.75:
                return self.note('寻找开阔地', '继续对准选中的跑道', turn)
            self.run_yaw = None
        if self.looks < 4:
            options = []
            for d in ANGLES:
                if d == 0 or (self.blocked and abs(d) < 45):
                    continue
                if self._runway(s, d) < 5.75:
                    continue
                width = sum(self._runway(s, d + side) >= 4.45 for side in (-15, 15))
                options.append((width - abs(d) / 60., d))
            if options:
                _, d = max(options)
                self.run_yaw = s['yaw'] + d
                return self.note('寻找开阔地', '选择附近可连续跑跳的干地', self._turn_towards(s, self.run_yaw))
        if self.blocked < 2 and clear >= 2.5:
            return self.note(phase, '干地不足一次疾跑，先短跳再观察', 'forward_jump')
        return self.detour(s, '跑道受阻，换到可通行方向')
