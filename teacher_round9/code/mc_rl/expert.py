"""模仿学习的老师：看特权观测（方块网格、实体、准星）的脚本专家。

输出宏动作名字。学生策略只拿标准观测去模仿它，所以评测时不需要特权信息。
没有特权观测时退化成盲走 + 时钟循环。
"""

import math
from collections import defaultdict

import numpy as np

from mc_rl.features import MEAT_ITEMS
from mc_rl.teacher_navigation import Navigator, delta, world
from mc_rl.teacher_sight import TeacherSight
from mc_rl.privileged import ANIMALS, MEAT_DROPS

EYE = 1.62
REACH = 4.0
NIGHT_START = 13000
MORNING_LOG_TARGET = 15
PREY_LOOT = dict(Cow="beef", Pig="porkchop", Sheep="mutton", Chicken="chicken", Rabbit="rabbit")


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def target_angles(dx, dy, dz):
    """MC 约定：yaw 0 朝 +z，yaw 90 朝 -x；pitch 正值向下看。"""
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = math.hypot(dx, dz)
    pitch = math.degrees(math.atan2(EYE - dy, max(horiz, 1e-3)))
    return yaw, pitch, horiz


class Expert:
    def __init__(self, seed=0, eat_below=15, shelter_tick=10800, hunt_until=10500, safe_shelter_tick=2400):
        self.rng = np.random.default_rng(seed)
        self.safe_shelter_tick = safe_shelter_tick
        self.eat_below = eat_below
        self.shelter_tick = shelter_tick
        self.hunt_until = hunt_until

    def reset(self, task):
        from mc_rl.entity_blocker import EntityBlocker
        self.entity_blocker = EntityBlocker()
        from mc_rl.macros import MINING_PROTOCOL
        from mc_rl.mining_camp import MiningCamp
        self.mining_camp = MiningCamp() if MINING_PROTOCOL else None
        self.nav = Navigator()
        self.sight = TeacherSight()
        self.leaf_face = None
        self.leaf_tries = 0
        self.leaf_aims = 0
        self.trunk_views = []
        self.tree_progress = None
        self.canopy_checks = 0
        self.tree_search = 0
        self.prey_retry = None
        self._end_encounter()
        self.survey_yaw = None
        self.survey_leg = 0
        self.survey_origin = None
        self.focus = None
        self.day_stage = None
        self.day_reason = None
        self.day_coal_since = None
        self.stone_trials = set()
        self.wall_approach = None
        self.wall_deadline = 0
        self.wall_avoid = {}
        self.stone_target = None
        self.stone_until = self.stone_swings = 0
        self.aim_retry_after = 0
        self.reserve_moves = 0
        self.reserve_until = 0
        self.day_site_checks = 0
        self.site_search = 0
        self.day_coal_water_entries = 0
        self.day_light_tries = 0
        self.day_light_before = None
        self.task = task
        self.wander_turns = 0
        self.wander_steps = 0
        self.seal_tries = 0
        self.target = None
        self.best_dist = 0.0
        self.no_progress = 0
        self.chops = 0
        self.blacklist = set()
        self.attempts = defaultdict(int)
        self.last_gain = 0.0
        self.pickup_until = -1
        self.pickup_cooldown = -1
        self.pickup_active = False
        self.turn_dir = 1
        self.hazard_turns = 0
        self.hazard_cooldown = 0
        self.water_escape = False
        self.dry_steps = 0
        self.bank = None
        self.bank_best = math.inf
        self.bank_stall = 0
        self.bank_avoid = {}
        self.bank_cut = None
        self.cut_avoid = {}
        self.cut_support = False
        self.cut_until = self.cut_moves = 0
        self.water_scan = None
        self.water_leg_until = 0
        self.water_stalls = 0
        self.spawn_in_water = None
        self.escape_heading = None
        self.hunt_detour_steps = 0
        self.place_tries = 0
        self._reset_workbench(0)
        self.mem = None
        self.shaft_anchor = None
        self.pit = self.bad_shaft = None
        self.committed = False
        self.ground_search = 0

    # ------------------------------------------------------------ 基础动作
    def _turn_towards(self, state, yaw_target):
        diff = wrap(yaw_target - state["yaw"])
        if abs(diff) >= 40:
            return "turn_right_big" if diff > 0 else "turn_left_big"
        if abs(diff) >= 9:
            return "turn_right" if diff > 0 else "turn_left"
        return None

    def _pitch_towards(self, state, pitch_target, tolerance=10.0):
        diff = pitch_target - state["pitch"]
        if diff > tolerance:
            return "look_down"
        if diff < -tolerance:
            return "look_up"
        return None

    def _go(self, state, priv=None):
        if state["stuck"] < 2:
            return "forward"
        # 非移动动作会结束连续受阻计数。两次跳进仍无水平进展时直接换方向。
        if state["stuck"] >= 4:
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        ray = (priv or {}).get("ray")
        if ray and ray["hit"] == "block" and ray["type"] in ("leaves", "dirt", "sand") and ray["distance"] <= 2.0:
            return "chop"
        return "forward_jump"

    def _hazard_ahead(self, state, priv):
        """正前方是水、岩浆，或者紧挨着一个至少 4 格深的坑。连续转了一圈都有危险就不再管（避免原地打转）。"""
        from mc_rl.privileged import GRID_MIN, GRID_SHAPE, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]:
            return False
        if self.hazard_turns >= 6:
            self.hazard_cooldown = 12
            self.hazard_turns = 0
        if self.hazard_cooldown > 0:
            self.hazard_cooldown -= 1
            return False
        yaw = math.radians(state["yaw"])
        hazard = False
        for dist in (1.2, 2.2):
            gx = int(math.floor(-math.sin(yaw) * dist + state["x"])) - int(math.floor(state["x"]))
            gz = int(math.floor(math.cos(yaw) * dist + state["z"])) - int(math.floor(state["z"]))
            column = [int(grid[grid_index(gx, gy, gz)]) for gy in (-3, -2, -1, 0)]
            if column[2] in (7, 8) or column[3] in (7, 8):
                hazard = True
            if dist < 2 and all(code == 1 for code in column):
                hazard = True
        self.hazard_turns = self.hazard_turns + 1 if hazard else 0
        return hazard

    def go_home(self, state, mem):
        """在水里或掉到出生点以下太深：朝出生点方向边跳边走（跳可以游泳、爬坡）。"""
        if mem is None or mem.spawn is None:
            return "forward_jump"
        dx, dz = mem.spawn[0] - state["x"], mem.spawn[2] - state["z"]
        turn = self._turn_towards(state, math.degrees(math.atan2(-dx, dz)))
        if turn and math.hypot(dx, dz) > 2:
            return turn
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "forward_jump"

    def sprint_jump(self, state, priv):
        if self.in_danger(state):
            return self.go_home(state, self.mem)
        if self._hazard_ahead(state, priv):
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        if state["stuck"] >= 2:
            return self._go(state, priv)
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "sprint_jump"

    def in_danger(self, state):
        return state["air"] < 290 or state["dy"] < -8

    def _escaping_water(self, state, priv):
        from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index

        grid = (priv or {}).get("grid")
        has_grid = grid is not None and len(grid) == GRID_CELLS
        in_water = has_grid and any(
            grid[grid_index(0, y, 0)] == BLOCK_CODES["water"] for y in (0, 1)
        )
        if self.spawn_in_water is None:
            self.spawn_in_water = in_water
        # A jump from an island can make contact with the surface without
        # submerging the body. Keep the chosen destination across that jump.
        on_water = has_grid and grid[grid_index(0,-1,0)] == BLOCK_CODES["water"]
        if state["air"] < 290 or in_water or (on_water and self.escape_heading is not None):
            self.water_escape = True
            self.dry_steps = 0
        if self.water_escape:
            # Bobbing above the water is not a landing, even with full air.
            level = not has_grid or abs(state["y"] - round(state["y"])) < .06
            dry = level and state["air"] >= 299 and not (in_water or on_water)
            self.dry_steps = self.dry_steps + 1 if dry else 0
            if self.dry_steps >= (2 if has_grid else 3):
                self.water_escape = False
                self.dry_steps = 0
                self.escape_heading = None
                self.bank = None
                self.bank_avoid.clear()
                self.bank_cut = None
                self.water_scan = None
                self.water_leg_until = self.water_stalls = 0
                self.bank_stall = 0
        return self.water_escape

    def _shore_move(self, s):
        """Use the ordinary local route graph before entry and while swimming."""
        nav = self.nav
        t = nav.terrain
        if t is None:
            return None
        plan = nav.shore_path(self.bank,self.bank_avoid,s["wooden_pickaxe"],self.cut_avoid)
        if not plan:
            return None
        path,bank = plan
        if not self.water_escape:
            if not path or not t.water_surface(*path[0]):
                return None  # The normal dry planner can handle this.
            # Do not pick the launch block as the landing after the first jump.
            a,b,c = t.start
            self.bank_avoid[(a+.5,b,c+.5)] = nav.now+160
        if bank != self.bank:
            self.bank, self.bank_stall = bank, 0
        # Once immediately adjacent to a high wall, try the jump before digging.
        a,b,c = path[0] if path else tuple(map(math.floor,bank))
        yaw = target_angles(a+.5-s["x"],0,c+.5-s["z"])[0]
        self.escape_heading = yaw
        nav.note.update(kind="shore",goal=bank,path=path[:10],length=len(path),
                        replan="cross_water" if not self.water_escape else "reach_bank")
        nav.roam = None
        turn = self._turn_towards(s,yaw)
        if turn:
            return turn
        nav.edge = (t.route_start(True),path[0]) if path else None
        return "forward_jump"

    def _bank_step(self, s, priv, failed):
        """Cut only a verified upper face. Keep the lower support and verify the result."""
        from mc_rl.privileged import BLOCK_CODES
        t,now = self.nav.terrain, self.nav.now
        if s["air"] < 290 or t is None:
            self.bank_cut = None
            return None
        ray = priv.get("ray") or {}
        hit = None
        if ray.get("hit")=="block" and 0 <= ray.get("distance", math.inf) <= REACH:
            a,b = map(math.radians,(s["yaw"],s["pitch"]))
            d = ray["distance"]+.02
            hit = (math.floor(s["x"]-math.sin(a)*math.cos(b)*d),
                   math.floor(s["y"]+EYE-math.sin(b)*d),
                   math.floor(s["z"]+math.cos(a)*math.cos(b)*d))
        if self.bank_cut is None:
            if not failed:
                return None
            x,y,z = map(math.floor, (s["x"],s["y"],s["z"]))
            choices = []
            for dx,dz in ((0,1),(0,-1),(1,0),(-1,0)):
                a,b = x+dx,z+dz
                key = (a,y+1,b)
                if self.cut_avoid.get(key,0)>now:
                    continue
                if t.block(*key) not in (4,5,9) or t.block(a,y,b) not in (0,4,5,9):
                    continue
                if not t.block(a,y,b) and hit!=key and self.bank!=(a+.5,y+2,b+.5):
                    continue
                yaw,_,dist = target_angles(a+.5-s["x"],0,b+.5-s["z"])
                if dist<=1.55 and abs(wrap(yaw-s["yaw"]))<=48:
                    choices.append((abs(wrap(yaw-s["yaw"])),key))
            if not choices:
                return None
            self.bank_cut = min(choices)[1]
            self.cut_support = False
            self.cut_until, self.cut_moves = now+168, 0

        x,h,z = self.bank_cut
        block = t.block(x,h,z)
        above = t.block(x,h+1,z)
        support = t.block(x,h-1,z)
        yaw,pitch,dist = target_angles(*delta(s,(x+.5,h+.5,z+.5)))
        nearby = [t.block(x+dx,h+dy,z+dz) for dx,dz in ((0,1),(0,-1),(1,0),(-1,0))
                  for dy in (-1,0,1)]
        if (now>=self.cut_until or dist>1.75 or support not in (0,4,5,9)
                or above not in (0,1) or block not in (1,4,5,9)
                or (block==5 and not s["wooden_pickaxe"]) or 8 in nearby
                or not -.1<=h-s["y"]<=1.3):
            self.cut_avoid[self.bank_cut] = now+160
            self.bank_cut = None
            return None
        note = self.nav.note
        note.update(kind="shore",bank_block=self.bank_cut,goal=(x+.5,h,z+.5))
        if support in (4,5,9) or (hit==(x,h-1,z) and BLOCK_CODES.get(ray.get("type")) in (4,5,9)):
            self.cut_support = True
        if not self.cut_support:
            # Water can hide the lower face from the sampled grid. Inspect it
            # with the actual crosshair. Unknown support must never authorize a cut.
            note["replan"] = "inspect_support"
            if s["pitch"] < 80:
                return self._turn_towards(s,yaw) or "look_down"
            self.cut_avoid[self.bank_cut] = now+160
            self.bank_cut = None
            return None
        if above==0:
            # At very close range the top and foot may not fit in one view.
            if s["pitch"] > -40:
                note["replan"] = "inspect_bank"
                return self._turn_towards(s,yaw) or "look_up"
            self.bank_cut = None
            return None
        if block==1:
            self.bank = (x+.5,h,z+.5)
            self.bank_cut = None
            self.water_stalls = self.water_leg_until = 0
            self.water_scan = None
            self.escape_heading = yaw
            note["replan"] = "climb_step"
            return self._turn_towards(s,yaw) or "forward_jump"
        if self.cut_moves>=12:
            self.cut_avoid[self.bank_cut] = now+200
            self.bank_cut = None
            return None

        if hit==self.bank_cut and BLOCK_CODES.get(ray.get("type"))==block:
            note["replan"]="cut_bank"
            if block==5 and s["hand"]!="wooden_pickaxe":
                return "equip_pickaxe"
            if block!=5 and s["hand"] not in ("air","none"):
                return "equip_air"
            self.cut_moves += 1
            return "mine_hold"
        note["replan"]="aim_bank"
        return self._turn_towards(s,yaw) or self._pitch_towards(s,pitch,7)

    def _water_exit(self, s, priv, mem):
        """Use actual swim progress even after the bank leaves the camera frustum."""
        from mc_rl.privileged import BLOCK_CODES
        from mc_rl.teacher_navigation import SOLID
        t = self.nav.terrain
        if t is None:
            return None
        now = s["ticks"]
        ray = priv.get("ray") or {}
        wall = (ray.get("hit")=="block" and ray.get("type") not in ("air","water")
                and ray.get("distance",9)<1.1 and abs(s["pitch"])<40)
        if getattr(mem,"last_macro",None)=="forward_jump":
            self.water_stalls = self.water_stalls+1 if s["stuck"] else 0
        failed = max(self.water_stalls, int(s["stuck"]))
        note = self.nav.note
        note["blocked_jumps"] = failed
        if not self.dry_steps and self.water_scan is None:
            cut = self._bank_step(s, priv, failed)
            if cut:
                return cut
        if self.water_scan is None and failed >= (2 if wall else 3):
            if self.bank is not None:
                self.bank_avoid[self.bank] = now+200
            self.bank = self.escape_heading = None
            self.bank_stall = self.water_stalls = self.water_leg_until = 0
            self.water_scan = dict(start=s["yaw"], turns=0, best=None)
        if self.water_scan is not None:
            scan = self.water_scan
            note.update(replan="scan_bank",scan_turns=scan["turns"])
            if abs(s["pitch"])>30:
                return "look_level"
            if not scan["turns"]:
                scan["turns"] = 1
                return "turn_right_big"
            # Inspect each new view, using only first surfaces and contact cells.
            # A solid face at eye height is not a one-block landing.
            def lane(yaw,limit):
                a = math.radians(yaw)
                eye = math.floor(s["y"]+EYE)
                for j in range(1,13):
                    d = min(j*.25,limit)
                    x = math.floor(s["x"]-math.sin(a)*d)
                    z = math.floor(s["z"]+math.cos(a)*d)
                    if t.block(x,eye,z) in SOLID or BLOCK_CODES["lava"] in (
                            t.block(x,eye,z),t.block(x,eye-1,z)):
                        return d-.25
                    if d>=limit:
                        break
                return limit
            options = []
            for (x,y,z),code in priv.get("observed",{}).items():
                if code not in (4,5,9,2) or not t.stand(x,y+1,z):
                    continue
                dest = (x+.5,y+1,z+.5)
                dx,dy,dz = delta(s,dest)
                heading,_,dist = target_angles(dx,dy,dz)
                if (self.bank_avoid.get(dest,-1)>now or not -.8<=dy<=1.5 or not .3<dist<=3
                        or abs(wrap(heading-scan["start"]))<40 or lane(heading,dist)<dist):
                    continue
                options.append((dist+abs(dy),heading,dest))
            clear = min(lane(s["yaw"],3.),ray.get("distance",7.)
                        if ray.get("type") not in ("air","water") else 7.)
            if not scan["best"] or clear>scan["best"][0]:
                scan["best"] = (clear,s["yaw"])
            if options:
                _,self.escape_heading,self.bank = min(options)
                self.bank_best = math.inf
            elif scan["turns"] < (2 if s["air"]<240 else 5) and clear<2.75:
                scan["turns"] += 1
                return "turn_right_big"
            else:
                self.escape_heading = scan["best"][1]
                if scan["best"][0]<.6:
                    self.escape_heading = scan["start"]+180
            self.water_scan = None
            self.water_leg_until = now+64
        if self.water_leg_until>now and not self.dry_steps:
            note.update(replan="new_water_lane",exit_yaw=self.escape_heading)
            return self._turn_towards(s,self.escape_heading) or "forward_jump"
        if self.dry_steps:
            return None
        move = self._shore_move(s)
        if move:
            return move
        # No complete route in sight. Stay afloat along the current bearing.
        # Failed jumps still trigger the wall check / bounded scan above.
        if self.escape_heading is None:
            self.escape_heading = s["yaw"]
        note.update(replan="surface", exit_yaw=self.escape_heading)
        return self._turn_towards(s,self.escape_heading) or "forward_jump"

    def swim_to_land(self, state, priv, mem):
        """有可站立岸块时朝岸上游；水域出生且看不见岸时沿同一方向探索。"""
        from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, GRID_MIN, GRID_SHAPE

        grid = (priv or {}).get("grid")
        if grid is not None and len(grid) == GRID_CELLS:
            sx, sy, sz = GRID_SHAPE
            cells = np.asarray(grid).reshape(sy, sz, sx)
            ground = np.isin(cells[:-2], [BLOCK_CODES[name] for name in ("dirt", "stone", "sand", "log")])
            clear = (cells[1:-1] == BLOCK_CODES["air"]) & (cells[2:] == BLOCK_CODES["air"])
            banks = np.argwhere(ground & clear).astype(np.float64)
            if banks.size:
                offsets = (priv or {}).get("grid_offset", (0., 0., 0.))
                dy = banks[:, 0] + GRID_MIN[1] + 1 + offsets[1]
                dz = banks[:, 1] + GRID_MIN[2] + 0.5 + offsets[2]
                dx = banks[:, 2] + GRID_MIN[0] + 0.5 + offsets[0]
                distance = np.hypot(dx, dz)
                # Do not drop the nearest bank in the last metre. Track its world
                # cell across camera turns and changes of the local grid origin.
                usable = (distance > .15) & (dy >= -1.0) & (dy <= 3.0)
                now = state.get("ticks", 0)
                ids = [(round(state["x"] + x, 2), round(state["y"] + y, 2),
                        round(state["z"] + z, 2)) for x, y, z in zip(dx, dy, dz)]
                if self.bank in ids:
                    j = ids.index(self.bank)
                    if distance[j] < self.bank_best - .15:
                        self.bank_best, self.bank_stall = distance[j], 0
                    elif getattr(mem, "last_macro", None) == "forward_jump":
                        self.bank_stall += 1
                    if self.bank_stall >= 4:
                        self.bank_avoid[self.bank] = now + 128
                        self.bank = None
                choices = [j for j in np.flatnonzero(usable)
                           if self.bank_avoid.get(ids[j], -1) <= now]
                if choices:
                    best = min(choices, key=lambda j: (ids[j] != self.bank,
                               distance[j] + abs(dy[j]) + 3 * max(0, dy[j] - 1.25)))
                    if ids[best] != self.bank:
                        self.bank, self.bank_best, self.bank_stall = ids[best], distance[best], 0
                    self.escape_heading, _, _ = target_angles(dx[best], dy[best], dz[best])
        if self.escape_heading is None:
            if not self.spawn_in_water:
                return self.go_home(state, mem)
            self.escape_heading = state["yaw"]
        return self._turn_towards(state, self.escape_heading) or "forward_jump"

    def wander(self, state, priv=None):
        """没有目标时的探索：沿一个方向走，躲开水和悬崖，偶尔换方向，撞墙就跳或绕开。"""
        if self.in_danger(state):
            return self.go_home(state, self.mem)
        if abs(state["pitch"]) > 20:
            return "look_level"
        self.wander_steps += 1
        if self._hazard_ahead(state, priv):
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        if self.wander_steps % 150 == 0:
            self.turn_dir = 1 if self.rng.random() < 0.5 else -1
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        if self.wander_steps % 30 == 0:
            return "turn_right" if self.rng.random() < 0.5 else "turn_left"
        return self._go(state, priv)

    # ------------------------------------------------------------ 技能
    def _key(self, state, point):
        return (round(state["x"] + point[0]), round(state["y"] + point[1]), round(state["z"] + point[2]))

    def _collect_recent_log(self, state, priv):
        """Briefly follow nearby drops after an executed chop, then resume tree search."""
        if self.mining_camp is not None and self.mining_camp.phase == 'supplies':
            return self.mining_camp.preparation.pickup(self, state, priv or {})
        now = state.get("ticks", 0)
        if getattr(self.mem, "last_macro", None) == "chop":
            self.pickup_until = now + 64
        if now >= self.pickup_until or now < self.pickup_cooldown:
            return None
        drops = [(math.hypot(e["dx"], e["dz"]), e) for e in (priv or {}).get("entities", [])
                 if e["name"] in ("log", "log2") and abs(e["dy"]) <= 1.5]
        if not drops:
            return None
        distance, drop = min(drops, key=lambda pair: pair[0])
        if not .25 < distance <= 4:
            return None
        yaw, _, _ = target_angles(drop["dx"], drop["dy"], drop["dz"])
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if self._hazard_ahead(state, priv) or state["stuck"] >= 5:
            self.pickup_cooldown = now + 96
            return None
        return "forward_jump" if state["stuck"] >= 2 else "forward"

    def chop_toward(self, state, priv, kinds=("log",), points=None):
        """走到最近的可达目标方块前，对准并砍。没有进展的目标拉黑，被挡住就砍掉挡路的方块。"""
        pickup = self._collect_recent_log(state, priv) if kinds == ("log",) else None
        if pickup:
            self.pickup_active = True
            return pickup
        if self.nav.terrain is not None and kinds in (("log",), ("coal_ore",)):
            prep = self.mining_camp.preparation if (self.mining_camp is not None
                   and self.mining_camp.phase == 'supplies' and kinds == ('log',)) else None
            peek = prep.peek(self, state, priv) if prep else None
            if peek:
                self.nav.note['replan'] = 'inspect_next_trunk_block'
                return peek
            action = self._day_block(state, priv, kinds[0], points)
            if prep:prep.record_cut(state, priv, self.nav, action)
            return action
        ray = (priv or {}).get("ray")
        if ray and ray["hit"] == "block" and ray["type"] in kinds and ray["distance"] <= REACH:
            self.chops += 1
            if self.chops > 10 and self.target is not None:
                self.blacklist.add(self.target)
                self.target = None
                self.chops = 0
                return "turn_right_big"
            return "chop"
        gained = state["log"] + state["cobblestone"] + state["coal"]
        if gained > self.last_gain:
            self.attempts.clear()  # 拿到东西了：之前的尝试计数清零
        self.last_gain = gained
        if points is None:
            points = (priv or {}).get("logs") if kinds == ("log",) else self._blocks(priv, kinds)
        reachable = [p for p in (points or []) if -0.5 <= p[1] <= 3.6 and self._key(state, p) not in self.blacklist]
        if not reachable:
            return self.wander(state, priv)
        best = min(reachable, key=lambda p: math.hypot(p[0], p[2]) + 0.6 * abs(p[1] - 1.0))
        key = self._key(state, best)
        # 每个目标累计尝试次数（跨目标切换也不清零），太多次还没拿到就拉黑——防止在两根原木之间来回切换卡死
        self.attempts[key] += 1
        if self.attempts[key] > 30:
            self.blacklist.add(key)
            self.target = None
            return "turn_left_big" if self.rng.random() < 0.5 else "turn_right_big"
        yaw, pitch, horiz = target_angles(*best)
        if key != self.target:
            self.target, self.best_dist, self.no_progress, self.chops = key, horiz, 0, 0
        elif horiz < self.best_dist - 0.25:
            self.best_dist, self.no_progress = horiz, 0
        else:
            self.no_progress += 1
        if self.no_progress > 24:
            self.blacklist.add(key)
            self.target = None
            return "turn_left_big" if self.rng.random() < 0.5 else "turn_right_big"
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if horiz > 2.4:
            if abs(state["pitch"]) > 25:
                return "look_level"
            if state["stuck"] >= 2:
                if ray and ray["hit"] == "block" and ray["type"] not in ("air", "water", "lava") and ray["distance"] <= 2.0:
                    return "chop"  # 树叶、泥土挡路：砍开
                return "forward_jump"
            if self._hazard_ahead(state, priv):
                self.blacklist.add(key)
                self.target = None
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            return "forward"
        look = self._pitch_towards(state, pitch)
        if look:
            return look
        self.chops += 1
        if ray and ray["hit"] == "block" and ray["type"] == "leaves":
            return "chop"
        return "forward" if self.chops % 5 == 4 else "chop"

    def _blocks(self, priv, kinds):
        from mc_rl.privileged import CODE_NAMES, GRID_MIN, GRID_SHAPE

        grid = (priv or {}).get("grid")
        if grid is None:
            return []
        codes = [code for code, name in CODE_NAMES.items() if name in kinds]
        out = []
        for flat in np.nonzero(np.isin(grid, codes))[0]:
            flat = int(flat)
            x = flat % GRID_SHAPE[0]
            z = (flat // GRID_SHAPE[0]) % GRID_SHAPE[2]
            y = flat // (GRID_SHAPE[0] * GRID_SHAPE[2])
            off = (priv or {}).get("grid_offset", (0.0, 0.0, 0.0))
            out.append((x + GRID_MIN[0] + 0.5 + off[0], y + GRID_MIN[1] + 0.5 + off[1], z + GRID_MIN[2] + 0.5 + off[2]))
        return out

    def get_sword(self, state, priv, tracker):
        """打猎前先做木剑：徒手一下只掉 1 点血，被打的动物还会被击退、逃跑；木剑约 4 点，3 下就够。"""
        if state["wooden_sword"] >= 1:
            return None
        if tracker.collected["log"] < 3 and state["planks"] < 6:
            return self.chop_toward(state, priv)
        return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)

    def hunt(self, state, priv):
        entities = (priv or {}).get("entities") or []
        drops = [e for e in entities if e["name"] in MEAT_DROPS]
        animals = [e for e in entities if e["name"] in ANIMALS]
        ray = (priv or {}).get("ray")
        if ray and ray["hit"] == "entity" and ray["type"] in ANIMALS and ray["distance"] <= 3.2:
            self.hunt_detour_steps = 0
            if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
                return "equip_sword"
            return "attack"
        if self.hunt_detour_steps:
            if self._hazard_ahead(state, priv):
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            if abs(state["pitch"]) > 30:
                return "look_level"
            self.hunt_detour_steps -= 1
            return "forward_jump" if state["stuck"] >= 2 else "forward"
        targets = drops or animals
        if not targets:
            # Without an observed target, sweep outward around the last stop.
            # Grow the search area from actual displacement, never entity positions.
            if abs(state["pitch"]) > 20:
                return "look_level"
            here = (state["x"], state["z"])
            if self.survey_yaw is None:
                self.survey_yaw, self.survey_origin, self.survey_leg = state["yaw"], here, 0
            if math.dist(here,self.survey_origin) >= 6*(1+self.survey_leg//2) or state["stuck"]>=2:
                self.survey_leg += 1
                self.survey_yaw += 90
                self.survey_origin = here
            return self._turn_towards(state,self.survey_yaw) or self.wander(state, priv)
        self.survey_yaw = None
        target = min(targets, key=lambda e: math.hypot(e["dx"], e["dz"]))
        yaw, pitch, horiz = target_angles(target["dx"], target["dy"] + 0.6, target["dz"])
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if target in drops or horiz > 2.2:
            if abs(state["pitch"]) > 30:
                return "look_level"
            if (state["stuck"] >= 2 and ray and ray["hit"] == "block"
                    and ray["type"] in ("log", "log2") and ray["distance"] <= 2):
                return "chop"
            if state["stuck"] >= 4 or (horiz > 3 and self._hazard_ahead(state, priv)):
                # Move around obstacles before reacquiring the animal.
                self.hunt_detour_steps = 3
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            return self._go(state, priv)
        look = self._pitch_towards(state, pitch, tolerance=15)
        if look:
            return look
        # A nearby entity may be below a ledge or occluded. Only swing on a
        # confirmed animal ray; relocate when aiming alone is not progressing.
        if state["stuck"] >= 4:
            self.hunt_detour_steps = 2
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        return self._go(state, priv)

    def eat(self, state):
        if state["hand"] not in MEAT_ITEMS or state.get(state["hand"], 0) < 1:
            return "equip_meat"
        return "eat"

    def craft_chain(self, state, want_tools=False, want_table_placed=True, tracker=None, sword_first=False):
        placed = tracker is not None and tracker.events.get("table_placed", 0) > 0
        need_planks = 4 + (5 if want_tools else 0) + (2 if state["stick"] < (3 if want_tools else 1) else 0)
        if state["log"] >= 1 and state["planks"] < need_planks:
            return "craft_planks"
        if state["crafting_table"] < 1 and not placed and state["planks"] >= 4 and \
                (not want_tools or state["planks"] >= 6 or state["log"] < 1):
            if state["stick"] < 1 and state["planks"] >= 6:
                return "craft_stick"
            return "craft_table"
        if state["stick"] < (3 if want_tools else 1) and state["planks"] >= 2:
            return "craft_stick"
        # 历史放置里程碑不会撤销，工具还缺时手里重新出现工作台要先放回。
        can_craft_tool = want_tools and (
            (state["wooden_sword"] < 1 and state["planks"] >= 2 and state["stick"] >= 1)
            or (state["wooden_pickaxe"] < 1 and state["planks"] >= 3 and state["stick"] >= 2)
        )
        if want_table_placed and state["crafting_table"] >= 1 and (not placed or can_craft_tool):
            return self._place_table()
        if want_tools and state["table_near"] > 0.5:
            return self._craft_at_table(state, sword_first)
        return None

    def _place_table(self):
        self.place_tries += 1
        if self.place_tries % 3 == 0:
            return "turn_right_big" if self.place_tries % 6 == 0 else "back"
        return "place_table"

    @staticmethod
    def _craft_at_table(state, sword_first):
        if sword_first:
            if state["wooden_sword"] < 1 and state["planks"] >= 2 and state["stick"] >= 1:
                return "craft_sword"
            if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
                return "equip_sword"
        if state["wooden_pickaxe"] < 1 and state["planks"] >= 3 and state["stick"] >= 2:
            return "craft_pickaxe"
        if state["wooden_sword"] < 1 and state["planks"] >= 2 and state["stick"] >= 1:
            return "craft_sword"
        return None

    def shaft_depth(self, state):
        """当前所在竖井的深度：离自己开挖点水平 1.2 格以内才算在井里。"""
        a = self.shaft_anchor
        if a is None or math.hypot(state["x"] - a[0], state["z"] - a[2]) > 1.2:
            return None
        return a[1] - state["y"]

    def _ground(self, priv):
        """脚下方块的编码（特权网格），没有网格时返回 None。"""
        from mc_rl.privileged import GRID_SHAPE, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]:
            return None
        return int(grid[grid_index(0, -1, 0)])

    @staticmethod
    def _flood_risk(priv):
        # Only the training teacher sees this local grid. Inspect the proposed
        # shaft and its four open faces, including water below the surface.
        from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index
        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return False
        return any(grid[grid_index(x, y, z)] == BLOCK_CODES["water"]
                   for y in range(-3, 1)
                   for x, z in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)))

    def shelter(self, state, tracker, priv=None):
        """原地挖 3 格竖井并封顶。脚下是沙子、石头、水时先走到泥土地上（徒手挖不出能封顶的方块）。"""
        depth = self.shaft_depth(state)
        seal_blocks = state["dirt"] + state["cobblestone"]
        if depth is not None and depth >= 2:
            self.committed = True
            if state["sky"] < 0.5 and state["sealed"] >= 1:
                if state["food"] < self.eat_below and state["meat"] >= 1:
                    return self.eat(state)
                return "sneak"
        if (self.task.name != "survive_day" and state["wooden_pickaxe"] >= 1
                and state["hand"] != "wooden_pickaxe"):
            return "equip_pickaxe"
        if depth is None:
            if (self.nav.terrain and self._ground(priv) in (0,11)
                    and state["pitch"] < 80 and self.ground_search < 60):
                self.ground_search += 1
                return "look_down"
            if self.ground_search < 60 and self._flood_risk(priv):
                self.ground_search += 1
                return self.wander(state, priv)
            ground = self._ground(priv)
            diggable = ground == 4 or (ground == 5 and state["wooden_pickaxe"] >= 1)
            if ground is not None and not diggable and seal_blocks < 2 and self.ground_search < 200:
                self.ground_search += 1
                return self.wander(state, priv)
            self.shaft_anchor = (state["x"], state["y"], state["z"])
            self.seal_tries = 0
            return "dig_down"
        stone_blocked = self._ground(priv) == 5 and state["wooden_pickaxe"] < 1
        if (depth < 3 and not (depth >= 2 and stone_blocked)) or seal_blocks < 1:
            return "dig_down"
        self.seal_tries += 1
        if self.seal_tries > 8:
            self.seal_tries = 0
            return "dig_down"
        return "seal_above"

    # ------------------------------------------------------------ 扩展任务的技能
    def homing(self, state, priv, tracker):
        """先背对出生点走出 24 格，再按“出生点方位”走回去。"""
        home_yaw = state["yaw"] + state.get("home_rel", 0.0)
        if tracker.max_dist < 25:
            if state["dist"] > 3:
                turn = self._turn_towards(state, home_yaw + 180.0)
                if turn:
                    return turn
            return self.wander(state, priv) if state["dist"] <= 3 else self._go(state, priv)
        turn = self._turn_towards(state, home_yaw)
        if turn:
            return turn
        if abs(state["pitch"]) > 20:
            return "look_level"
        return self._go(state, priv)

    def fight(self, state, priv):
        """夜里对付怪物：躲开苦力怕，其余靠近后挥剑。"""
        entities = (priv or {}).get("entities") or []
        creepers = [e for e in entities if e["name"] == "Creeper" and math.hypot(e["dx"], e["dz"]) < 5]
        if creepers:
            c = creepers[0]
            turn = self._turn_towards(state, math.degrees(math.atan2(c["dx"], -c["dz"])))
            return turn or self._go(state, priv)
        ray = (priv or {}).get("ray")
        if ray and ray["hit"] == "entity" and ray["type"] in ("Zombie", "Skeleton", "Spider") and ray["distance"] <= 3.2:
            return "attack"
        targets = [e for e in entities if e["name"] in ("Zombie", "Skeleton", "Spider")]
        if not targets:
            return "sneak"
        target = min(targets, key=lambda e: math.hypot(e["dx"], e["dz"]))
        yaw, pitch, horiz = target_angles(target["dx"], target["dy"] + 1.0, target["dz"])
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if horiz > 2.5:
            return self._go(state, priv)
        return self._pitch_towards(state, pitch, tolerance=15) or "attack"

    def combat(self, state, priv, mem, tracker):
        if state["wooden_sword"] < 1:
            if tracker.collected["log"] < 3:
                return self.chop_toward(state, priv)
            return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)
        if state["hand"] != "wooden_sword":
            return "equip_sword"
        if self.committed or state["life"] < 8:
            return self.shelter(state, tracker, priv)
        if mem.ticks < NIGHT_START - 500:
            if state["dist"] > 12:
                return self.go_home(state, mem)
            return "sneak"
        return self.fight(state, priv)

    def cook(self, state, priv, tracker):
        """木头 -> 木镐 -> 生肉 -> 8 块圆石 -> 工作台旁合成熔炉 -> 放下 -> 烤肉。木板留一块当燃料。"""
        if state["wooden_pickaxe"] < 1:
            if tracker.collected["log"] < 4:
                return self.chop_toward(state, priv)
            return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)
        if state["planks"] + state["log"] < 2 and state["cooked"] < 1:
            return self.chop_toward(state, priv)  # 留燃料
        # 往下挖石头之后人在竖井里出不来，所以先在地面上找肉；但最多找到 4000 刻，动物少的种子不至于整条链卡住
        if state["raw_meat"] < 1 and state["cooked"] < 1 and self.mem is not None and self.mem.ticks < 4000:
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if state["furnace"] < 1 and not tracker.events.get("furnace_placed"):
            if state["cobblestone"] < 8:
                if state["hand"] != "wooden_pickaxe":
                    return "equip_pickaxe"
                reachable = [p for p in self._blocks(priv, ("stone",))
                             if -0.5 <= p[1] <= 3.6 and math.hypot(p[0], p[2]) < 4
                             and self._key(state, p) not in self.blacklist]
                if reachable:
                    return self.chop_toward(state, priv, kinds=("stone",))
                # A longer search can end far from the table. With no spare
                # boards, approach our remembered table before committing to a shaft.
                offset = state.get("table_offset")
                if (offset and state["planks"] + 4*state["log"] < 5
                        and not state["crafting_table"] and self.table_return_steps < 12
                        and abs(offset[1]) < 1.5 and 1.8 < math.hypot(offset[0],offset[2]) < 14):
                    self.table_return_steps += 1
                    yaw, _, _ = target_angles(*offset)
                    return self._turn_towards(state, yaw) or self._go(state, priv)
                return "dig_down"  # 石头都在脚下：带着木镐往下挖，挖到石层后井壁就是可达的石头
            if state["table_near"] < 0.5:
                if state["crafting_table"] >= 1:
                    return "place_table"
                if state["planks"] >= 5:
                    return "craft_table"
                return "craft_planks" if state["log"] >= 1 else self.chop_toward(state, priv)
            return "craft_furnace"
        if state["furnace"] >= 1:
            return "place_furnace"
        if state["raw_meat"] < 1 and state["cooked"] < 1:
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if state["furnace_near"] < 0.5:
            return self.go_to_furnace(state, priv)
        if state["planks"] < 1 and state["log"] >= 1:
            return "craft_planks"
        return "smelt_meat"

    def go_to_furnace(self, state, priv):
        """打猎跑远了：按记下的熔炉位置走回去。"""
        offset = state.get("furnace_offset")
        if not offset:
            return self.wander(state, priv)
        yaw = math.degrees(math.atan2(-offset[0], offset[2]))
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        return self._go(state, priv)

    # ------------------------------------------------------------ 任务入口
    def act(self, state, priv, mem, tracker):
        proposal = self._act_task(state, priv, mem, tracker)
        enabled = (self.task.name == 'survive_day' and state['life'] > 8
                   and not self.water_escape and not self.committed
                   and mem.ticks < self.hunt_until-560
                   and self.day_stage not in ('shelter','lighting','wait','meal','escape','tools','torch'))
        recovery = self.entity_blocker.decide(state, priv, proposal, enabled)
        if self.entity_blocker.note:
            self.nav.note['entity_blocker'] = dict(self.entity_blocker.note)
        return recovery or proposal

    def _act_task(self, state, priv, mem, tracker):
        name = self.task.name
        self.pickup_active = False
        self.mem = mem
        priv = self.sight.observe(state, priv)
        if name == "survive_day":
            self.nav.observe(state, priv, getattr(mem, "last_macro", None))
            if self.nav.note.get("replan") == "yaw_conflict":
                self.prey_step = None
            # Check before eating can consume a newly collected item.
            if self.last_prey and self.encounter_count is not None:
                target = self.last_prey[1]
                item = PREY_LOOT.get(target, target)
                if target in ANIMALS and mem.last_macro == "attack":
                    self.prey_attacked = True
                if state[item] > self.encounter_count and (target in MEAT_DROPS or self.prey_attacked):
                    self.nav.note["hunt_collected"] = item
                    self._end_encounter()
                else:
                    self.encounter_count = state[item]
        was_escaping = self.water_escape
        if self._escaping_water(state, priv):
            if name == "survive_day":
                if not was_escaping and self.day_stage == "coal":
                    self.day_coal_water_entries += 1
                self.day_stage, self.day_reason = "escape", "water"
                self.day_light_tries = 0
                self.day_light_before = None
            # A flooded shaft must not force another dig after resurfacing.
            self.shaft_anchor = None
            self.pit = self.bad_shaft = None
            self.committed = False
            self.hunt_detour_steps = 0
            if name == "survive_day":
                move = self._water_exit(state,priv,mem)
                if move:
                    return move
            # Confirm dry footing before moving again instead of turning back into water.
            if self.dry_steps and (priv or {}).get("grid") is not None:
                return "sneak"
            return self.swim_to_land(state, priv, mem)
        if (name=="survive_day" and self.nav.terrain and self.nav.no_exit>=6
                and not self.committed and state["life"]>8 and mem.ticks<self.hunt_until):
            move = self._shore_move(state)
            if move:
                return self._day_action("daylight","cross_water",move)
        hungry = state["food"] < self.eat_below and state["meat"] >= 1
        if name == "explore":
            return self.wander(state, priv)
        if name == "wood":
            return self.chop_toward(state, priv)
        if name == "craft":
            if tracker.collected["log"] < 3 and state["planks"] < 6 and state["crafting_table"] < 1 \
                    and not tracker.events.get("table_placed"):
                return self.chop_toward(state, priv)
            return self.craft_chain(state, tracker=tracker) or self.chop_toward(state, priv)
        if name == "tools":
            if tracker.collected["log"] < 3 and state["wooden_pickaxe"] < 1:
                return self.chop_toward(state, priv)
            step = self.craft_chain(state, want_tools=True, tracker=tracker, sword_first=True)
            if step:
                return step
            if state["wooden_sword"] >= 1 and state["wooden_pickaxe"] >= 1:
                return "equip_sword" if state["hand"] != "wooden_sword" else "noop"
            return self.chop_toward(state, priv)
        if name == "hunt":
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if name == "eat":
            if state["meat"] >= 1 and state["food"] < 20:
                return self.eat(state)
            if state["meat"] >= 1:
                return self.sprint_jump(state, priv)  # 满饥饿值吃不下：疾跑跳跃消耗饥饿值
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if name == "shelter":
            return self.shelter(state, tracker, priv)
        if name == "homing":
            return self.homing(state, priv, tracker)
        if name == "combat":
            return self.combat(state, priv, mem, tracker)
        if name == "cook":
            return self.cook(state, priv, tracker)
        if name == "torch":
            if tracker.collected["log"] < 3 and state["wooden_pickaxe"] < 1:
                return self.chop_toward(state, priv)
            step = self.craft_chain(state, want_tools=True, tracker=tracker)
            if state["wooden_pickaxe"] < 1:
                return step or self.chop_toward(state, priv)
            if state["coal"] >= 1 and state["stick"] >= 1 and state["torch"] < 1:
                return "craft_torch"
            if state["torch"] >= 1:
                return "place_torch"
            if state["hand"] != "wooden_pickaxe":
                return "equip_pickaxe"
            if self._blocks(priv, ("coal_ore",)):
                return self.chop_toward(state, priv, kinds=("coal_ore",))
            return "dig_down"
        # nightfall / survive_day
        return self.survival_strategy(state, priv, mem, tracker, hungry)

    def _day_action(self, phase, reason, action):
        self.day_stage, self.day_reason = phase, reason
        return action

    def _exposed_coal(self, state, priv):
        """Local coal faces next to air and within the existing mining reach policy."""
        from mc_rl.privileged import BLOCK_CODES, GRID_MAX, GRID_MIN, grid_index

        grid = (priv or {}).get("grid")
        if grid is None:
            return []
        offset = (priv or {}).get("grid_offset", (0., 0., 0.))
        faces = ((1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1))
        points = []
        for point in self._blocks(priv, ("coal_ore",)):
            if not -.5 <= point[1] <= 3.6 or self._key(state, point) in self.blacklist:
                continue
            x, y, z = (math.floor(p - o) for p, o in zip(point, offset))
            for dx, dy, dz in faces:
                adj = (x + dx, y + dy, z + dz)
                if all(lo <= k <= hi for k, lo, hi in zip(adj, GRID_MIN, GRID_MAX)):
                    if grid[grid_index(*adj)] == BLOCK_CODES["air"]:
                        points.append(point)
                        break
        return points

    @staticmethod
    def _water_near_scout(priv):
        # Sprint jumping can carry us farther than a normal movement probe.
        from mc_rl.privileged import BLOCK_CODES, GRID_CELLS, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_CELLS:
            return False
        return any(grid[grid_index(x,y,z)] == BLOCK_CODES["water"]
                   for x in range(-3,4) for z in range(-3,4) if x*x + z*z <= 9
                   for y in (-1,0))

    def _leave_shaft(self, state, priv, cause):
        """Retire the teacher's site only. Never reset course events or its dig anchor."""
        self.nav.note["unsafe_shaft"] = cause
        self.bad_shaft = (state["x"],state["z"])
        self.shaft_anchor = self.pit = None
        self.committed = False
        self.ground_search = self.seal_tries = self.day_light_tries = 0
        self.day_light_before = self.nav.roam = self.nav.goal = None
        return self._relocate_shaft(state,priv)

    def _near_bank(self, s):
        # Prefer a dry buffer during site selection, without delaying urgent shelter.
        t = self.nav.terrain
        return (t is not None and s["life"]>8 and s["ticks"]<self.hunt_until
                and t.bank_cost(t.origin)>0)

    def _relocate_shaft(self, s, priv):
        t = self.nav.terrain
        if t.rim:
            # Look onto the supporting bank before walking, not across the
            # hole. Check the entire forward macro, not just the first cell.
            x,y,z = t.origin
            for cell in sorted(t.rim,key=t.bank_cost):
                a,_,b = cell
                if (t.start,cell) in self.nav.failed:
                    continue
                self.nav.note.update(replan="step_off_rim",support=cell)
                if abs(s["pitch"])>45:
                    return "look_level"
                turn = self._turn_towards(s,target_angles(a-x,0,b-z)[0])
                if turn:
                    return turn
                edge = self.nav._lane(s,0,distance=2.1)
                if edge and edge[1]==cell:
                    self.nav.edge=edge
                    return "forward"
                if s["pitch"]<25:
                    return "look_down"
                self.nav.failed[t.start,cell]=self.nav.now+88
                self.nav.note.pop("replan",None)
        distance = math.dist(self.bad_shaft,(s["x"],s["z"]))
        if distance>=2 and abs(s["y"]-round(s["y"]))<.06:
            ground = self._ground(priv)
            if ground in (0,11) and s["pitch"]<70:
                return "look_down"
            if ((ground==4 or (ground==5 and s["wooden_pickaxe"]))
                    and not self._flood_risk(priv) and not self._near_bank(s)):
                self.bad_shaft = None
                return None
        if abs(s["pitch"])>45:
            return "look_level"
        return self.nav.scout(s,priv)

    def _inspect_shaft(self, s, priv):
        """Full-day teacher only. Use current, sight-filtered faces after landing."""
        note = self.nav.note
        if self.bad_shaft:
            return self._relocate_shaft(s,priv)
        if self.shaft_anchor is None:
            return None
        depth = self.shaft_depth(s)
        if depth is None:
            return self._leave_shaft(s,priv,"displaced")
        # Equipping a tool can precede the first dig_down macro.
        if self.pit is None:
            if depth<.1 and self.mem.last_macro!="dig_down":
                return None
            self.pit = dict(base=s["sealed"],life=s["life"],cell=None,settle=0,
                            probes=0,swings=0,tries=0,roof=False)
        pit = self.pit
        note["shaft_depth"] = depth
        if depth>3.5 or depth<-.1:
            return self._leave_shaft(s,priv,"unexpected_drop")
        if s["life"]<pit["life"] or (pit["roof"] and s.get("damage_recent",0)>.5):
            return self._leave_shaft(s,priv,"damage")
        pit["life"] = s["life"]
        if abs(s["y"]-round(s["y"]))>.05 or self.mem.last_macro=="dig_down":
            # One macro may finish mid-fall. Do not keep breaking the floor.
            pit["settle"] += 1
            if pit["settle"]>8:
                return self._leave_shaft(s,priv,"unstable")
            note["replan"]="settle_shaft"
            return "sneak"
        pit["settle"]=0
        x,y,z = math.floor(s["x"]),round(s["y"]),math.floor(s["z"])
        if pit["cell"]!=(x,y,z):
            if pit["roof"]:
                return self._leave_shaft(s,priv,"left_shelter")
            pit.update(cell=(x,y,z),walls=set(),floor=None,probes=0)
        seen = priv["observed"]
        floor = seen.get((x,y-1,z))
        if floor is not None:
            if floor not in (4,5,6,9):
                return self._leave_shaft(s,priv,"bad_floor")
            pit["floor"]=floor
        if not pit["floor"]:
            if s["pitch"]<75:
                return "look_down"
            return self._leave_shaft(s,priv,"unseen_floor")

        # Eight side faces, at feet and head. Never infer walls from darkness,
        # shaft depth, old sightings from above or an earlier placement event.
        for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)):
            for h in range(y,y+min(2,round(depth))):
                key=(x+dx,h,z+dz)
                if key not in seen:
                    continue
                if seen[key] not in (2,4,5,6,9,10):
                    note["opening"]=key
                    return self._leave_shaft(s,priv,"side_open")
                pit["walls"].add(key)

        # Only the first dig uses the long macro that establishes the course
        # anchor. For further depth break one short interval, then check Y.
        if depth<2.95 and (depth<1.95 or pit["floor"] not in (5,6) or s["wooden_pickaxe"]):
            if s["pitch"]<80:
                return "look_down"
            if (floor not in (4,5,6,9) or (floor in (5,6) and not s["wooden_pickaxe"])
                    or self._flood_risk(priv) or pit["swings"]>=18):
                return self._leave_shaft(s,priv,"unsafe_dig")
            if floor in (5,6) and s["hand"]!="wooden_pickaxe":
                return "equip_pickaxe"
            ray = priv.get("ray") or {}
            from mc_rl.privileged import BLOCK_CODES
            if (ray.get("hit")!="block" or not 1.5<=ray.get("distance",9)<=1.9
                    or BLOCK_CODES.get(ray.get("type"))!=floor):
                return self._leave_shaft(s,priv,"unconfirmed_floor")
            note["replan"]="short_dig"
            pit["swings"] += 1
            return "mine_hold"

        if not pit["roof"]:
            note["shaft_walls"]=sorted(pit["walls"])
        if len(pit["walls"])<8:
            pit["probes"] += 1
            note["replan"]="inspect_walls"
            if pit["probes"]>18:
                return self._leave_shaft(s,priv,"unseen_walls")
            if s["pitch"]>42:
                return "look_up"
            if pit["probes"]==11:
                return "look_level"
            return "turn_right_big"
        roof = seen.get((x,y+2,z))
        if pit["roof"]:
            if s["sky"] or roof in (1,7,8):
                return self._leave_shaft(s,priv,"roof_open")
            return None
        if pit["tries"] and s["sealed"]>pit["base"] and not s["sky"] and roof in (4,5):
            self.committed = pit["roof"] = True
            note["roof_checked"]=True
            return None
        if pit["tries"]>=4 or not (s["dirt"]+s["cobblestone"]):
            return self._leave_shaft(s,priv,"no_roof")
        note["replan"]="seal_checked_shaft"
        pit["tries"] += 1
        return "seal_above"

    def _day_shelter(self, state, priv, tracker, reason):
        from mc_rl.tasks import sealed

        if self.nav.terrain is None and (self.pit or self.bad_shaft):
            return self._day_action("shelter","missing_shaft_view","sneak")
        if self.nav.terrain:
            check = self._inspect_shaft(state,priv)
            if check:
                reason = "relocate_shaft" if self.bad_shaft else self.nav.note.get("replan","inspect_shaft")
                return self._day_action("shelter",reason,check)
        action = self.shelter(state, tracker, priv)
        if action in ("equip_meat", "eat"):
            return self._day_action("meal", "hungry_in_shelter", action)
        if action != "sneak":
            return self._day_action("shelter", reason, action)
        if self.day_light_before is not None and sealed(tracker):
            if getattr(self.mem, "last_macro", None) == "place_torch":
                return self._day_action("lighting", "check_light", "sneak")
            # A fresh placement event plus a settled inventory drop is sufficient.
            # The MineRL light field can remain zero even with a visible torch.
            torch_count, light_level, prior_events = self.day_light_before
            if (tracker.events.get("torch_sealed", 0) > prior_events
                    and state["torch"] < torch_count):
                label = "shelter_lit" if state["light"] > light_level else "torch_placed_stable"
                return self._day_action("wait", label, "sneak")
        if state["torch"] >= 1 and sealed(tracker):
            if self.day_light_tries < 7:
                self.day_light_tries += 1
                if self.day_light_tries % 2:
                    self.day_light_before = (state["torch"], state["light"], tracker.events.get("torch_sealed", 0))
                    action = "place_torch"
                else:
                    action = "turn_right_big"
                return self._day_action("lighting", "sealed_with_torch", action)
            return self._day_action("wait", "torch_placement_exhausted", "sneak")
        return self._day_action("wait", "sealed_without_torch", "sneak")

    def _wood_goal(self, s, priv, logs):
        """Lock a world cell, not an index in the per-frame list. Leaves are only a hint."""
        from mc_rl.privileged import BLOCK_CODES
        n = self.nav
        if self.mining_camp is not None and self.mining_camp.phase == 'supplies':
            logs = self.mining_camp.preparation.select_column(s, priv, logs, n)
        key = n.lock if n.lock and n.lock[0] in ("log","leaves") else None
        old = key
        def distance(k):
            return math.dist((s["x"],s["y"]+EYE,s["z"]),tuple(v+.5 for v in k[1:]))

        def choose(kind, points):
            options = []
            for p in points:
                x,y,z = world(s,p)
                k = (kind,math.floor(x),math.floor(y),math.floor(z))
                if k in n.avoid or not -1.1 <= p[1] <= 4.1:
                    continue
                d = math.hypot(p[0],p[2])
                if kind == "leaves" and (d < .8 or p[1] < .1):
                    continue
                options.append((distance(k) if kind=="log" else d+.8*abs(p[1]-1),k))
            return min(options)[1] if options else None

        if key:
            observed = priv.get("observed",{}).get(key[1:])
            if key in n.avoid or (observed is not None and observed != BLOCK_CODES[key[0]]):
                n.note["release"] = "observed_change" if key not in n.avoid else "unreachable"
                key = None
        nearest = choose("log",logs)
        if nearest:
            if not key or key[0]=="leaves":
                key = nearest
            elif nearest != key and distance(nearest)+.6 < distance(key):
                # Ignore tiny changes as the camera moves between adjacent trunks.
                n.note.update(release="nearer_log", previous_tree=key[1:])
                key = nearest
        if not key:
            key = choose("leaves",priv.get("leaves",()))
        n.lock = key
        if not key:
            self.tree_progress = None
            self.target = None
            return None
        goal = tuple(v+.5 for v in key[1:])
        dx,dy,dz = delta(s,goal)
        dist = math.hypot(dx,dz)
        if old != key or not self.tree_progress:
            self.trunk_views.clear()
            self.tree_progress = (n.now,dist,n.now)
            self.canopy_checks = self.tree_search = 0
            n.roam = n.relocate = None
        start,best,last = self.tree_progress
        if dist < best-.35:
            self.tree_progress = (start,dist,n.now)
        elif n.now-last > (320 if dist > 2 else 480):
            n.note["release"] = "no_approach"
            n.avoid[key] = n.now+160
            n.lock = self.target = None
            return None
        visible = any(tuple(map(math.floor,world(s,p))) == key[1:]
                      for p in (logs if key[0]=="log" else priv.get("leaves",())))
        n.note.update(tree=goal,tree_kind=key[0],tree_age=n.now-start,
                      tree_source="visible" if visible else "memory")
        self.target = key[1:]
        return key,goal

    def _face_visible_log(self, s, priv, tree):
        """Prefer a visible part of the trunk over harvesting unrelated leaves."""
        key,goal = tree
        aim = priv.get("log_aim",{}).get(key[1:])
        if aim is None:
            aim = target_angles(*delta(s,goal))[:2]
        yaw,pitch = aim
        dx,dy = wrap(yaw-s["yaw"]), pitch-s["pitch"]
        self.nav.note["aim_angles"] = (yaw,pitch)
        if max(abs(dx),abs(dy)) < 2.6:
            # No finer camera step. A leaf really is in the selected line.
            return None
        if abs(dx) >= abs(dy):
            move = self._turn_towards(s,yaw) or ("fine_right" if dx>0 else "fine_left")
        else:
            move = self._pitch_towards(s,pitch,9) or ("fine_down" if dy>0 else "fine_up")
        # A visible sliver can fall between two attainable camera angles.
        # Test the macro endpoint against poses that still hit leaves here.
        from mc_rl.macros import expand
        dp,da = expand(move,s,1)[0]["camera"]
        xyz = tuple(s[k] for k in "xyz")
        self.trunk_views.append((xyz,s["yaw"],s["pitch"]))
        self.trunk_views = self.trunk_views[-8:]
        if any(math.dist(xyz,pos)<.15 and abs(wrap(s["yaw"]+da-a))<1
               and abs(s["pitch"]+dp-p)<1 for pos,a,p in self.trunk_views):
            self.nav.note["replan"] = "clear_aim_gap"
            return None
        return move

    def _clear_leaves(self, s, priv, *, gathering=False):
        """Open the view one layer at a time. Never dig out the floor."""
        ray = priv.get("ray") or {}
        n = self.nav
        dist = ray.get("distance", math.inf)
        if ray.get("hit") == "block" and ray.get("type") in ("leaves", "leaves2"):
            if dist > (REACH if gathering else 2.0):
                return None
            yaw, pitch = math.radians(s["yaw"]), math.radians(s["pitch"])
            along = (dist + .02) * math.cos(pitch)
            face = (math.floor(s["x"] - math.sin(yaw)*along),
                    math.floor(s["y"] + EYE - math.sin(pitch)*(dist+.02)),
                    math.floor(s["z"] + math.cos(yaw)*along))
            if face[1] < math.floor(s["y"]) or s["pitch"] > 50:
                return None
            if face != self.leaf_face or self.mem.last_macro != "mine_hold":
                self.leaf_face, self.leaf_tries = face, 0
            self.leaf_aims = 0
            if self.leaf_tries >= 2:
                return None
            self.leaf_tries += 1
            n.note.update(clear_leaf=face, leaf_attempt=self.leaf_tries)
            return "mine_hold"

        # A slit between leaves can give an empty ray even inside a canopy.
        # Aim only at nearby visible foliage at eye level, never scan blindly.
        if (not gathering or self.leaf_aims >= 2 or ray.get("type") in ("log","log2")
                or (n.note.get("tree_kind") == "log" and n.note.get("tree_source") == "visible")):
            return None
        close = []
        for dx,dy,dz in priv.get("leaves", ()):
            yaw,pitch,h = target_angles(dx,dy,dz)
            angle = abs(wrap(yaw-s["yaw"]))
            if .3 < h <= 1.85 and abs(dy-EYE) <= .8 and angle <= 35:
                close.append((angle+abs(pitch-s["pitch"]),yaw,pitch))
        if len(close) >= 2 or (close and s["stuck"]):
            _,yaw,pitch = min(close)
            aim = self._turn_towards(s,yaw) or self._pitch_towards(s,pitch)
            if aim:
                self.leaf_aims += 1
                n.note["replan"] = "aim_leaves"
                return aim
        else:
            self.leaf_aims = 0
        return None

    def _inspect_canopy(self, s, priv, key, goal):
        """At the leaf clue, look for a trunk. Never count leaves as wood."""
        n = self.nav
        n.goal = key
        n.note.update(kind="leaves",goal=goal)
        dx,dy,dz = delta(s,goal)
        if math.hypot(dx,dz) > 1.7:
            action = n.plan(s,"leaves",(goal[0],n.terrain.start[1],goal[2]),1.25,partial=True)
            if action and action!="arrived":
                return action
        self.canopy_checks += 1
        if self.canopy_checks <= 2:
            turn = self._turn_towards(s,target_angles(dx,dy,dz)[0])
            if turn and math.hypot(dx,dz) > .4:
                return turn
            if abs(s["pitch"])>18:
                return "look_level"
        if self.canopy_checks <= 7:
            return "turn_right_big"
        n.note["release"] = "canopy_checked"
        for x in range(key[1]-2,key[1]+3):
            for z in range(key[3]-2,key[3]+3):
                for y in range(key[2]-2,key[2]+3):
                    n.avoid[("leaves",x,y,z)] = n.now+200
        n.lock = self.target = None
        return n.scout(s,priv)

    def _day_block(self, state, priv, kind, points):
        """Keep an exact world block, not the rounded key of the current nearest tree."""
        nav = self.nav
        ray = priv.get("ray") or {}
        if points is None:
            points = priv.get("logs", []) if kind == "log" else self._blocks(priv, (kind,))
        tree = None
        if kind == "log":
            tree = self._wood_goal(state,priv,points)
            visible_log = tree and tree[0][0]=="log" and nav.note["tree_source"]=="visible"
            if ray.get("type") not in ("leaves","leaves2") or self.mem.last_macro=="mine_hold":
                self.trunk_views.clear()
            if visible_log and ray.get("type") in ("leaves","leaves2"):
                aim = self._face_visible_log(state,priv,tree)
                if aim:
                    nav.note.update(kind="log",goal=tree[1],replan="aim_trunk")
                    return aim
            if not visible_log or ray.get("type") in ("leaves","leaves2"):
                clear = self._clear_leaves(state,priv,gathering=True)
                if clear:
                    return clear
            if tree and tree[0][0] == "leaves":
                return self._inspect_canopy(state,priv,*tree)
            points = [delta(state,tree[1])] if tree else []
        candidates = []
        for point in points:
            goal = world(state, point)
            key = (kind, *map(math.floor, goal))
            locked = key == nav.lock
            dx, dy, dz = point
            if not locked and not -1.1 <= dy <= 4.1:
                continue
            if key in nav.avoid:
                continue
            cost = math.hypot(dx, dz) + .8 * abs(dy-1)
            candidates.append((not locked, cost, key, goal))
        hit = ray.get("type") == kind and ray["distance"] <= REACH
        if hit and kind == "log" and tree:
            # Another trunk can pass under the crosshair while walking.
            # Only accept a hit in the locked trunk's horizontal column.
            a = math.radians(state["yaw"])
            r = math.cos(math.radians(state["pitch"])) * (ray["distance"]+.02)
            hx,hz = state["x"]-math.sin(a)*r,state["z"]+math.cos(a)*r
            hit = max(abs(hx-tree[1][0]),abs(hz-tree[1][2])) <= .55
        if hit:
            nav.note.update(kind=kind, direct_hit=True)
            return "chop"
        for _, _, key, goal in sorted(candidates)[:8]:
            dx, dy, dz = delta(state, goal)
            yaw, pitch, distance = target_angles(dx,dy,dz)
            near = math.hypot(distance, dy-EYE) <= 3.55
            if near and kind=="log":
                yaw,pitch = priv.get("log_aim",{}).get(key[1:],(yaw,pitch))
            if near:
                nav.note.update(kind=kind, goal=goal, path=[], length=0)
                nav.goal = key
                action = "arrived"
            else:
                action = nav.plan(state, kind, goal, 2.15, partial=kind=="log")
            if not action:
                # A missing route to a partly hidden tree is not a lost tree.
                # Look at the two flanks before rejecting a blocked approach.
                if tree and self.tree_search < 3:
                    self.tree_search += 1
                    nav.avoid.pop(key,None)
                    nav.note["replan"] = "check_flank"
                    return "turn_right_big" if self.tree_search<3 else "turn_left_big"
                continue
            nav.lock, self.target = key, key[1:]
            if action != "arrived":
                return action
            turn = self._turn_towards(state, yaw) if distance > .18 else None
            look = self._pitch_towards(state, pitch, tolerance=8.)
            if turn or look:
                return turn or look
            if ray.get("type") in ("dirt","sand") and ray["distance"] <= REACH:
                return "chop"
            # Walk closer if the coarse camera missed. Never hit an unseen target.
            action = nav.plan(state, kind, goal, 1.2)
            if action and action != "arrived":
                return action
            if abs(wrap(yaw-state["yaw"])) > 3 and distance > .18:
                return "fine_right" if wrap(yaw-state["yaw"]) > 0 else "fine_left"
            if abs(pitch-state["pitch"]) > 3 and abs(state["pitch"]) < 85:
                return "fine_down" if pitch > state["pitch"] else "fine_up"
            nav.avoid[key] = nav.now+96
            nav.lock = self.target = None
        nav.lock = self.target = None
        return nav.scout(state, priv)

    def _day_food(self, state, priv):
        """A dropped item takes precedence. Track a moving animal by type and last position."""
        nav = self.nav
        ray = priv.get("ray") or {}
        if (ray.get("type") in ANIMALS and ray["distance"] <= 3.2 and
                not any(e["name"] in MEAT_DROPS for e in priv.get("entities", ()))):
            nav.note.update(kind="animal", direct_hit=True)
            return self.hunt(state, priv)
        candidates = []
        for obj in priv.get("entities", []):
            name = obj["name"]
            if name not in ANIMALS + MEAT_DROPS:
                continue
            goal = world(state, (obj["dx"], obj["dy"], obj["dz"]))
            if abs(obj["dy"]) > 5:
                continue
            match = nav.animal and nav.animal[0] == name and math.dist(goal,nav.animal[1]) < 3.5
            candidates.append((name not in MEAT_DROPS, not match, math.hypot(*delta(state,goal)), name, goal))
        for living, _, _, name, goal in sorted(candidates)[:5]:
            dx, dy, dz = delta(state,goal)
            yaw, pitch, dist = target_angles(dx,dy+.6,dz)
            role = "animal" if living else "pickup"
            # A visible animal across a one-block corner can already be in
            # reach. Align before routing around it, but only attack on a hit.
            close = living and abs(dy) <= 1.65 and dist <= 3.05
            close_aim = (close and nav.now>=self.aim_retry_after and
                         (abs(wrap(yaw-state["yaw"])) >= 9 or abs(pitch-state["pitch"]) > 10))
            if close_aim or (abs(dy) <= 1.5 and dist < (2.35 if living else 1.25)):
                if close_aim:
                    nav.note["replan"] = "aim_animal"
                nav.note.update(kind=role, goal=goal, length=0, path=[])
                nav.goal = (role, *map(math.floor, goal))
                if nav.goal in nav.avoid:
                    continue
                action = "arrived"
            else:
                if close:
                    # If aligned but still out of reach, let the detour finish.
                    self.aim_retry_after = nav.now + 32
                action = nav.plan(state, role, goal, 1.75 if living else .85, partial=True)
            if not action:
                continue
            nav.animal = (name,goal)
            nav.note["entity"] = name
            nav.note["source"] = "visible"
            self.last_prey = (nav.now, name, goal)
            self.prey_step = None
            if living and action.startswith("turn_") and nav.edge:
                # Turning to negotiate an obstacle can put the animal off
                # screen. Finish that visible terrain step before looking back.
                a,h,b = nav.edge[1]
                self.prey_step = (a+.5,h,b+.5)
            if action != "arrived":
                return action
            turn = self._turn_towards(state, yaw) if dist > .35 else None
            if turn:
                return turn
            if not living:
                return "forward"
            look = self._pitch_towards(state, pitch, tolerance=10.)
            if look:
                return look
            if ray.get("type") in ("log","dirt") and ray["distance"] < dist:
                return "chop"
            if state["stuck"] >= 2:
                nav.avoid[nav.goal] = nav.now+80
                continue
            return "forward"
        nav.animal = None
        return None

    def _daylight_supplies(self, state, priv, reason):
        """Use the remaining safe daylight after the lighting objective ends."""
        # Gather a small repair reserve only from local trees. No long scouting
        # loop once supplied. Never start a shaft simply to pass time.
        local_logs = [p for p in (priv or {}).get("logs", []) if math.hypot(*p) <= 6]
        if (local_logs and state["log"] < 2 and self.reserve_moves < 48
                and self.mem.ticks < self.hunt_until - 600):
            self.reserve_moves += 1
            return self._day_action("wood", "nearby_reserve",
                                    self.chop_toward(state, priv, points=local_logs))
        ground = self._ground(priv)
        if (self._flood_risk(priv) or ground not in (None, 4, 5)) and self.site_search < 48:
            self.site_search += 1
            return self._day_action("daylight", "find_dry_site", self.wander(state, priv))
        if abs(state["pitch"]) > 20:
            return self._day_action("daylight", "survey_level", "look_level")
        if self.day_site_checks < 4:
            self.day_site_checks += 1
            return self._day_action("daylight", "survey_site", "turn_right_big")
        if reason != "supplies_ready":
            action = self.nav.scout(state, priv) if self.nav.terrain else self.wander(state, priv)
            return self._day_action("daylight", "resume_exploration", action)
        return self._day_action("daylight", reason, "sneak")

    def _reset_workbench(self, placements):
        self.table_placements = placements
        self.table_return_steps = 0
        self.table_craft_failures = 0
        self.pack_chops = 0
        self.pack_moves = 0

    def _day_tools(self, state, priv, tracker, *, initial_reserve=True):
        # A placement milestone persists even when the table is gone. Count only
        # executed, unsuccessful recipes against this particular location.
        if self.mem.last_macro in ("craft_sword", "craft_pickaxe"):
            item = "wooden_sword" if self.mem.last_macro == "craft_sword" else "wooden_pickaxe"
            if state[item] <= tracker.prev[item]:
                self.table_craft_failures += 1
            else:
                self.table_craft_failures = 0
        carrying = state["crafting_table"] >= 1
        offset = state.get("table_offset")
        usable = not carrying and self.table_craft_failures < 2
        nearby = usable and state["table_near"] > 0.5
        # Bound both distance and time, even if an obstacle keeps reversing the turn.
        can_return = (usable and not nearby and offset is not None
                      and math.hypot(*offset) <= 8 and self.table_return_steps < 8)
        build = not (carrying or nearby or can_return)

        # Reserve only the ingredients for the missing tools and, if needed, a table.
        sword = state["wooden_sword"] < 1
        pick = state["wooden_pickaxe"] < 1
        sticks = state["stick"] < sword + 2 * pick
        planks = 2 * sword + 3 * pick + 2 * sticks + 4 * build
        if state["planks"] + 4 * state["log"] < planks:
            return self._day_action("wood", "tool_materials", self.chop_toward(state, priv))
        # Count real inventory before crafting. Do not chase the quota again
        # after spending wood on the first set of tools.
        if (initial_reserve and self.nav.terrain and not carrying and not self.table_placements
                and sword and pick and state["planks"] == 0 and state["log"] < MORNING_LOG_TARGET):
            return self._day_action("wood", "morning_reserve", self.chop_toward(state, priv))
        if state["planks"] < planks:
            return self._day_action("tools", "materials_ready", "craft_planks")
        if sticks:
            return self._day_action("tools", "materials_ready", "craft_stick")
        if carrying:
            # A failed downward placement on a canopy can be blocked by leaves
            # in our own cell. Clear the confirmed obstruction before retrying.
            ray = (priv or {}).get("ray") or {}
            if (self.nav.terrain and self.mem.last_macro == "place_table"
                    and ray.get("type") == "leaves" and ray.get("distance", 9) < 1.8):
                return self._day_action("tools", "clear_table_site", "chop")
            return self._day_action("tools", "place_carried_table", self._place_table())
        if nearby:
            return self._day_action("tools", "use_local_table", self._craft_at_table(state, sword))
        if can_return:
            self.table_return_steps += 1
            yaw, _, _ = target_angles(*offset)
            return self._day_action("tools", "return_to_table",
                                    self._turn_towards(state, yaw) or self._go(state, priv))
        reason = "rebuild_table" if self.table_placements else "first_table"
        return self._day_action("tools", reason, "craft_table")

    def _pack_table(self, state, priv):
        """Only break a confirmed table. Picking it up requires an inventory gain."""
        if not self.table_placements or state["crafting_table"] or not state["table_near"]:
            return None
        ray = priv.get("ray") or {}
        if (ray.get("hit") == "block" and ray.get("type") == "crafting_table"
                and ray["distance"] <= REACH and self.pack_chops < 2):
            if state["hand"] != "air" and self.mem.last_macro != "equip_air":
                return self._day_action("tools", "pack_prepare", "equip_air")
            self.pack_chops += 1
            return self._day_action("tools", "pack_table", "chop")
        if self.pack_moves >= 5:
            return None
        for drop in priv.get("entities", []):
            if drop["name"] != "crafting_table" or abs(drop["dy"]) > 1.5:
                continue
            yaw, _, distance = target_angles(drop["dx"], drop["dy"], drop["dz"])
            if distance > REACH or self._hazard_ahead(state, priv):
                continue
            self.pack_moves += 1
            turn = self._turn_towards(state, yaw) if distance > .5 else None
            return self._day_action("tools", "pickup_table", turn or "forward")
        return None

    def _full_day(self, state, priv, mem, tracker, hungry):
        if self.mining_camp is not None:
            return self.mining_camp.act(self,state,priv,mem,tracker)
        ticks = mem.ticks
        if self.shaft_anchor is not None or self.committed or self.bad_shaft:
            return self._day_shelter(state, priv, tracker, "continue_shaft")
        # A dry valley below a treetop spawn is not a water emergency.
        if self.in_danger(state) and (not self.nav.terrain or state["air"] < 290):
            return self._day_action("escape", "unsafe_position", self.go_home(state, mem))
        if state["life"] <= 8 or ticks >= self.shelter_tick:
            return self._day_shelter(state, priv, tracker, "urgent_shelter")
        can_meal = (state["food"] < 20 and state["meat"] >= 1 and
                    (state["meat"] >= 2 or state["food"] <= 18) and not tracker.events.get("ate"))
        if hungry or can_meal:
            return self._day_action("meal", "hungry" if hungry else "first_meal_with_reserve", self.eat(state))
        if ticks >= min(self.hunt_until, self.shelter_tick):
            return self._day_shelter(state, priv, tracker, "daylight_budget")
        placements = tracker.events.get("table_placed", 0)
        if placements != self.table_placements:
            self._reset_workbench(placements)
            self.place_tries = 0
        if state["wooden_sword"] < 1 or state["wooden_pickaxe"] < 1:
            return self._day_tools(state, priv, tracker)
        pack = self._pack_table(state, priv or {})
        if pack:
            return pack

        return self._day_resources(state, priv or {}, tracker)

    def _probe_stone(self, s, priv):
        """Test a few distinct exposed stone faces, never infer the ore behind them."""
        from mc_rl.privileged import BLOCK_CODES
        now = self.mem.ticks
        if (not s["wooden_pickaxe"] or now >= min(self.hunt_until,self.shelter_tick)-560
                or self._flood_risk(priv) or s["air"]<299):
            self.stone_target = None
            return None
        exposed = priv.get("observed",{})
        stone = {k for k,c in exposed.items() if c==BLOCK_CODES["stone"]}
        feet = math.floor(s["y"])
        eye = (s["x"],s["y"]+EYE,s["z"])
        def centre(k):
            return tuple(v+.5 for v in k)
        def safe(k,limit=REACH):
            x,y,z = k
            return (feet<=y<=feet+2 and (x,z)!=(math.floor(s["x"]),math.floor(s["z"]))
                    and math.dist(eye,centre(k))<=limit
                    and all(exposed.get((x+dx,y+dy,z+dz)) not in (7,8)
                            for dx,dy,dz in faces))
        faces = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
        if self.stone_target is not None and (now>=self.stone_until or self.stone_swings>=5
                or self.stone_target not in stone or not safe(self.stone_target)):
            self.stone_target = None
        if self.stone_target is None:
            if len(stone)<6 or len(self.stone_trials)>=12:
                return None
            # Only a contiguous patch in the current view counts as a rock face.
            choices,approaches = [],[]
            while stone:
                stack = [stone.pop()]
                patch = set(stack)
                while stack:
                    x,y,z = stack.pop()
                    for dx,dy,dz in faces:
                        k = (x+dx,y+dy,z+dz)
                        if k in stone:
                            stack.append(k)
                            patch.add(k)
                            stone.remove(k)
                if len(patch)<6:
                    continue
                for k in patch:
                    if (not safe(k,7.) or k in self.stone_trials
                            or sum(math.dist(k,q)<=4 for q in self.stone_trials)>=3):
                        continue
                    yaw,pitch,_ = target_angles(*delta(s,centre(k)))
                    cost = abs(wrap(yaw-s["yaw"])) + abs(pitch-s["pitch"])
                    d = math.dist(eye,centre(k))
                    if d<=REACH:
                        choices.append((cost+4*d,k))
                    elif self.wall_avoid.get(k,0)<=now:
                        approaches.append((k!=self.wall_approach,cost+4*d,k))
            if not choices:
                # A visible stone face can be outside mining reach. Only
                # approach across known terrain, without spending a probe.
                if not approaches:
                    return None
                _,_,key = min(approaches)
                if self.wall_approach is None:
                    self.wall_deadline = now+112
                self.wall_approach = key
                if now<self.wall_deadline:
                    action = self.nav.plan(s,"stone",centre(key),3.0,partial=True)
                    if action and action!="arrived":
                        self.nav.note["replan"] = "approach_stone"
                        return action
                # Skip the patch, not just this one face of the wall.
                for _,_,other in approaches:
                    if math.dist(key,other)<=4:
                        self.wall_avoid[other] = now+320
                self.wall_approach = None
                return None
            self.wall_approach = None
            _, self.stone_target = min(choices)
            self.stone_trials.add(self.stone_target)
            self.stone_until,self.stone_swings = now+112,0
        goal = centre(self.stone_target)
        yaw,pitch,_ = target_angles(*delta(s,goal))
        self.nav.note.update(kind="stone",goal=goal,probe=len(self.stone_trials))
        ray = priv.get("ray") or {}
        if (ray.get("hit")=="block" and ray.get("type")=="stone" and ray["distance"]<=REACH):
            a,b = map(math.radians,(s["yaw"],s["pitch"]))
            depth = ray["distance"]+.02
            point = (eye[0]-math.sin(a)*math.cos(b)*depth,eye[1]-math.sin(b)*depth,
                     eye[2]+math.cos(a)*math.cos(b)*depth)
            if tuple(map(math.floor,point))==self.stone_target:
                if s["hand"]!="wooden_pickaxe":
                    return "equip_pickaxe"
                self.stone_swings += 1
                return "mine_hold"
        adjust = self._turn_towards(s,yaw) or self._pitch_towards(s,pitch,8.)
        if adjust:
            return adjust
        if abs(wrap(yaw-s["yaw"]))>3:
            return "fine_right" if wrap(yaw-s["yaw"])>0 else "fine_left"
        if abs(pitch-s["pitch"])>3:
            return "fine_down" if pitch>s["pitch"] else "fine_up"
        self.stone_target = None
        return None

    def _end_encounter(self):
        self.last_prey = self.prey_step = self.nav.animal = None
        self.prey_sweep = self.prey_idle = 0
        self.prey_view = None
        self.prey_shifted = False
        self.prey_best = math.inf
        self.encounter_count = None
        self.prey_attacked = False
        self.hunt_detour_steps = 0
        self.aim_retry_after = 0

    def _visible_prey(self, s, priv):
        """Associate visible observations only. Entity observations have no persistent ID."""
        def delta3(obj):
            return obj["dx"], obj["dy"], obj["dz"]

        ray = priv.get("ray") or {}
        hit = (ray.get("hit") == "entity" and ray.get("type") in ANIMALS
               and ray.get("distance", math.inf) <= 3.2)
        objects = [o for o in priv.get("entities", ()) if o["name"] in ANIMALS + MEAT_DROPS
                   and abs(o["dy"]) <= 5]
        # A ray can touch the edge of an animal even if its centre was occluded.
        struck = None
        if hit:
            yaw, pitch = map(math.radians, (s["yaw"], s["pitch"]))
            flat = ray["distance"] * math.cos(pitch)
            contact = dict(name=ray["type"], dx=-math.sin(yaw)*flat, dz=math.cos(yaw)*flat,
                           dy=EYE-ray["distance"]*math.sin(pitch)-.78)
            struck = min((o for o in objects if o["name"] == ray["type"]),
                         key=lambda o: math.dist(delta3(o), delta3(contact)), default=None)
            if (struck is None or abs(struck["dy"] - contact["dy"]) > 2.0
                    or math.hypot(struck["dx"]-contact["dx"], struck["dz"]-contact["dz"]) > 1.4):
                struck = contact
                objects.append(contact)
        candidates = []
        for i, obj in enumerate(objects):
            name = obj["name"]
            goal = world(s, delta3(obj))
            if not self.last_prey and self.prey_retry and obj is not struck:
                old, pos, until = self.prey_retry
                if name==old and self.mem.ticks<until and math.dist(goal,pos)<2.5:
                    continue
            if self.last_prey:
                seen, target, point = self.last_prey
                if name != target and not (self.prey_attacked and name == PREY_LOOT.get(target)):
                    continue
                # Allow a knockback or short sprint, not a switch to a distant herd.
                distance = math.dist(point, goal)
                if distance > min(5.5, 3.5 + max(0, self.mem.ticks-seen)/32):
                    continue
                rank = (name not in MEAT_DROPS, distance)
            else:
                rank = (name not in ANIMALS, obj is not struck, math.hypot(*delta3(obj)))
            candidates.append((rank, i, goal))
        if not candidates:
            return None
        _, i, goal = min(candidates)
        obj = objects[i]
        local = dict(priv, entities=[obj])
        if hit and obj is not struck:
            local["ray"] = None
        return obj["name"], goal, local

    def _leave_hunt(self, cause):
        # An unconfirmed loss is never recorded as a successful pickup.
        seen, name, point = self.last_prey
        self.nav.note["hunt_lost"] = dict(reason=cause, target=name, goal=point,
                                          age=self.mem.ticks-seen)
        if cause=="no_progress":
            self.prey_retry = (name, point, self.mem.ticks+160)
        self._end_encounter()
        self.nav.goal = self.nav.roam = self.nav.detour = None
        self.focus = None

    def _recover_prey(self, s):
        """One approach, one sweep and at most one change of viewpoint."""
        nav, now = self.nav, self.mem.ticks
        seen, name, point = self.last_prey
        age = now - seen
        if age >= 160:
            return self._leave_hunt("lost_sight")
        if self.prey_step and nav.terrain and age <= 32 and not s["stuck"]:
            action = nav.plan(s, "detour", self.prey_step, .2)
            if action and action != "arrived":
                if not action.startswith("turn_"):
                    self.prey_step = None
                nav.note["source"] = "seen_path"
                return self._day_action("food", "finish_detour", action)
        self.prey_step = None
        dx, dy, dz = delta(s, point)
        yaw, pitch, dist = target_angles(dx, dy + (.2 if name in MEAT_DROPS else .78), dz)
        nav.note.update(kind="last_seen", goal=point, source="memory", entity=name, age=age)
        if age <= 64 and not self.prey_sweep:
            turn = self._turn_towards(s, yaw) if dist > .45 else None
            look = self._pitch_towards(s, pitch, 10)
            if turn or look:
                return self._day_action("food", "check_last_sighting", turn or look)
        if not self.prey_sweep and dist>1.0 and nav.terrain and age<=96:
            action = nav.plan(s, "last_seen", point, .85, partial=True)
            if action and action!="arrived":
                return self._day_action("food", "reach_last_sighting", action)
        # Never route back to the stale coordinate after walking to a viewpoint.
        if self.prey_sweep>=5:
            return self._leave_hunt("scanned")
        if self.prey_sweep==2 and nav.terrain and not self.prey_shifted:
            self.prey_shifted = True
            t = nav.terrain
            spots = sorted((v for v,_ in t.neighbors(t.start)),
                           key=lambda v: nav.visited[v[0],v[2]])
            for x,y,z in spots:
                if math.hypot(x+.5-point[0],z+.5-point[2]) > 4:
                    continue
                action = nav.plan(s,"hunt_scan",(x+.5,y,z+.5),.2)
                if action and action != "arrived":
                    if action.startswith("turn_"):
                        self.prey_view = (x+.5,y,z+.5)
                    return self._day_action("food","check_nearby",action)
        if self.prey_view and nav.terrain and not s["stuck"]:
            action=nav.plan(s,"hunt_scan",self.prey_view,.2)
            if not action or not action.startswith("turn_"):
                self.prey_view=None
            if action and action!="arrived":
                return self._day_action("food","check_nearby",action)
        # Sweep around the horizon, not the ground directly under our feet.
        look = self._pitch_towards(s, max(-15, min(25, pitch)), 12)
        if not look:
            self.prey_sweep += 1
        return self._day_action("food", "scan_last_sighting", look or "turn_right_big")

    def _route_encounter(self, s, priv):
        """Pause travel while tracking, then distinguish a pickup from a lost track."""
        nav = self.nav
        if nav.note.get("hunt_collected"):
            return None
        found = self._visible_prey(s, priv)
        if not self.last_prey and not found:
            return None
        if self.encounter_count is None:
            target = found[0] if found else self.last_prey[1]
            item = PREY_LOOT.get(target, target)
            self.encounter_count = s[item]
            if self.focus == "coal" and nav.terrain:
                nav.coal.pause(s["yaw"])
            nav.roam = None
        self.focus = "food"
        self.prey_idle += 1
        if found:
            name, point, local = found
            self.prey_sweep = 0
            self.prey_view = None
            self.prey_shifted = False
            distance = math.dist(point,(s["x"],s["y"],s["z"]))
            if (distance < self.prey_best-.35 or self.mem.last_macro=="attack"
                    or (self.last_prey and name != self.last_prey[1])):
                self.prey_idle, self.prey_best = 0, distance
            elif self.prey_idle>=24 and (local.get("ray") or {}).get("hit")!="entity":
                return self._leave_hunt("no_progress")
            self.last_prey = (self.mem.ticks, name, point)
            self.prey_step = None
            action = self._day_food(s, local) if nav.terrain else self.hunt(s, local)
            if action:
                nav.note.update(entity=name, goal=point, source="visible")
                reason = "collect_meat" if name in MEAT_DROPS else "pursue_prey"
                return self._day_action("food", reason, action)
        return self._recover_prey(s)

    def _day_resources(self, s, priv, tracker):
        """Find coal until a local encounter, then resume after confirmed pickup."""
        nav, now = self.nav, self.mem.ticks
        need_coal = s["torch"] < 1
        self.focus = "coal" if need_coal else None
        if now >= min(self.hunt_until, self.shelter_tick) - 560:
            self._end_encounter()
        elif self.last_prey or not (need_coal and s["coal"]):
            encounter = self._route_encounter(s, priv)
            if encounter:
                return encounter
            self.focus = "coal" if need_coal else None
        if need_coal and s["coal"]:
            if s["stick"]:
                return self._day_action("torch", "coal_and_stick", "craft_torch")
            if s["planks"] >= 2:
                return self._day_action("torch", "replace_sticks", "craft_stick")
            if s["log"]:
                return self._day_action("torch", "replace_planks", "craft_planks")
            return self._day_action("torch", "replace_wood", self.chop_toward(s,priv))

        if nav.terrain and now >= self.hunt_until - 560:
            ground = self._ground(priv)
            if ground in (0, 11) and s["pitch"] < 80:
                return self._day_action("daylight", "inspect_ground", "look_down")
            if ground in (4, 5) and not self._flood_risk(priv) and not self._near_bank(s):
                return self._day_shelter(s, priv, tracker, "dry_site_before_dusk")
            return self._day_action("daylight", "find_dry_site", nav.scout(s, priv))

        entities = priv.get("entities", ())
        ray = priv.get("ray") or {}
        if need_coal and nav.terrain:
            for obj in entities:
                if obj["name"] == "coal" and abs(obj["dy"]) <= 2:
                    target = world(s, (obj["dx"],obj["dy"],obj["dz"]))
                    action = nav.plan(s, "coal_drop", target, .8)
                    if action == "arrived":
                        yaw = target_angles(obj["dx"],obj["dy"],obj["dz"])[0]
                        action = self._turn_towards(s,yaw) or "forward"
                    if action:
                        return self._day_action("coal", "collect_coal", action)
        if need_coal and ray.get("type") == "coal_ore":
            points = self._exposed_coal(s, priv)
            return self._day_action("coal", "exposed_ore", self.chop_toward(s, priv, ("coal_ore",), points))

        if not need_coal:
            if not nav.terrain:
                return self._daylight_supplies(s, priv, "supplies_ready")
            clear = self._clear_leaves(s, priv)
            if clear:
                return self._day_action("daylight", "clear_view", clear)
            if self.reserve_until <= now:
                self.reserve_moves = 0
                self.reserve_until = now + 800
            if s["log"] < 4 and (priv.get("logs") or self.pickup_until > now
                                 or (nav.lock and nav.lock[0] in ("leaves", "log"))):
                if self.reserve_moves < 48:
                    self.reserve_moves += 1
                    return self._day_action("wood", "nearby_reserve", self.chop_toward(s, priv))
            return self._day_action("daylight", "survey_terrain", nav.scout(s, priv))

        if self.day_coal_since is None:
            self.day_coal_since = now
        points = self._exposed_coal(s, priv)
        if points:
            return self._day_action("coal", "exposed_ore", self.chop_toward(s, priv, ("coal_ore",), points))
        if not nav.terrain:
            if self.day_coal_water_entries >= 3:
                return self._daylight_supplies(s, priv, "coal_water_limit")
            if now - self.day_coal_since >= 4000:
                return self._daylight_supplies(s, priv, "coal_search_exhausted")
            action = self.wander(s, priv)
            if action == "forward" and s["food"] >= 8 and not self._water_near_scout(priv):
                action = "sprint_jump"
            return self._day_action("coal", "scout_surface", action)
        if now - self.day_coal_since >= 200:
            action = self._probe_stone(s, priv)
            if action:
                reason = "approach_stone" if nav.note.get("replan") == "approach_stone" else "probe_stone"
                return self._day_action("coal", reason, action)
        # Open the view when setting off. Once under way, only trim leaves
        # touching the player or blocking forward progress.
        if (nav.coal.heading is None or s["stuck"] or ray.get("distance", 9) < 1.15) and now >= nav.coal.turn_until:
            clear = self._clear_leaves(s, priv)
            if clear:
                return self._day_action("daylight", "clear_view", clear)
        return self._day_action("coal", "scout_surface", nav.scout(s, priv, coal=True))

    def _day_tool(self, action, state, priv):
        """Switch on the actual block, not on the objective of the current phase."""
        if action == "dig_down":
            from mc_rl.privileged import CODE_NAMES
            block = CODE_NAMES.get(self._ground(priv))
        elif action in ("chop", "mine_hold"):
            ray = (priv or {}).get("ray") or {}
            block = ray.get("type") if ray.get("hit") == "block" else None
        else:
            return action
        if block in ("stone", "coal_ore", "cobblestone") and state["wooden_pickaxe"]:
            if state["hand"] != "wooden_pickaxe" and self.mem.last_macro != "equip_pickaxe":
                return "equip_pickaxe"
        elif block in ("dirt", "grass", "log", "log2", "leaves", "leaves2",
                       "crafting_table", "gravel", "sand"):
            if state["hand"] != "air" and self.mem.last_macro != "equip_air":
                return "equip_air"
        return action

    def survival_strategy(self, state, priv, mem, tracker, hungry):
        """nightfall / survive_day 两个任务里老师怎么安排这一天，返回宏动作名。

        可用的技能：chop_toward / craft_chain / hunt / eat / shelter / wander / go_home。
        有用的量：mem.ticks（当前刻）、state["dist"]（离出生点）、priv["nearest_log"/"nearest_animal"]、
        tracker.collected / tracker.events、self.committed（已经挖下去了）。
        """
        # TODO(学生)：调度已有的采集、工具、狩猎和庇护技能。
        if self.task.name == "survive_day":
            action = self._full_day(state, priv, mem, tracker, hungry)
            return self._day_tool(action, state, priv)
        if self.shaft_anchor is not None or self.committed:
            return self.shelter(state, tracker, priv)
        if self.in_danger(state):
            return self.go_home(state, mem)
        if hungry:
            return self.eat(state)

        ready_for_night = (
            self.task.name == "nightfall"
            and tracker.collected["log"] >= 3
            and (state["crafting_table"] >= 1 or tracker.events.get("table_placed"))
        )
        if (mem.ticks >= self.shelter_tick or state["life"] <= 8
                or (mem.ticks >= self.safe_shelter_tick and ready_for_night)):
            return self.shelter(state, tracker, priv)

        if state["wooden_sword"] < 1 or state["wooden_pickaxe"] < 1:
            if tracker.collected["log"] >= 3 or state["planks"] >= 6:
                step = self.craft_chain(state, want_tools=True, tracker=tracker, sword_first=True)
                if step:
                    return step
                offset = state.get("table_offset")
                if offset and state["table_near"] < 0.5 and state["planks"] >= 3:
                    yaw, _, _ = target_angles(*offset)
                    return self._turn_towards(state, yaw) or self._go(state, priv)
            return self.chop_toward(state, priv)

        if mem.ticks < self.hunt_until and state["meat"] < 2:
            return self.hunt(state, priv)
        if mem.ticks >= self.safe_shelter_tick:
            return self.shelter(state, tracker, priv)
        return self.wander(state, priv)
