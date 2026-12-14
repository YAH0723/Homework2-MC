import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mc_rl.expert import Expert
from mc_rl.macros import ACTION_SCHEMA, MACRO_INDEX, MACROS
from mc_rl.imitation import load_demos
from mc_rl.mock_env import MockSurviveEnv
from mc_rl.privileged import GRID_CELLS, grid_index
from mc_rl.tasks import get_task
from scripts.collect_route3 import NAMES, NativeEnv, archive, register, save, validate
from scripts.export_route3 import downsample, export


class Synthetic128(MockSurviveEnv):
    def _pov(self):
        # Synthetic, step-dependent frame strictly for serialization tests.
        return np.full((128,128,3), int(self.x * 3) % 255, np.uint8)


class TestRoute3Capture(unittest.TestCase):
    job = dict(task='craft', seed=8002, steps=8, split='train')

    def test_splits(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'worlds'
            register(path, [self.job])
            register(path, [self.job])
            self.assertEqual(len(path.read_text().splitlines()), 1)
            with self.assertRaises(ValueError):
                register(path, [dict(self.job, split='dev')])
            for seed in (11, 607, -1, True):
                with self.assertRaises(ValueError):
                    validate([dict(self.job, seed=seed)])

    def test_reject_resized_source(self):
        env = NativeEnv(lambda seed: MockSurviveEnv(seed=seed), pov_size=128)
        try:
            with self.assertRaisesRegex(ValueError, 'native'):
                env.reset('wood', 8003)
        finally:
            env.close()

    def test_area(self):
        image = np.zeros((128,128,3), np.uint8)
        image[::2, ::2] = 255
        np.testing.assert_array_equal(downsample(image), np.full((64,64,3),64))

    def test_archive_and_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save(root/'manifest.json', dict(jobs=[self.job], macros=NAMES, native=128, repeat=8, action_schema=ACTION_SCHEMA, vector_size=71))
            env = NativeEnv(lambda seed: Synthetic128(seed=seed), record=True, pov_size=128)
            try:
                archive(self.job, env, root/'ep')
            finally:
                env.close()
            report = export(root/'ep', root/'pair')
            self.assertGreater(report['rows'], 0)
            a, b = [load_demos([root/'pair'/f'demo-{n}.npz'], action_count=33) for n in (64,128)]
            self.assertEqual(a['mask'].shape[1],33)
            for key in ('labels','groups','mask','vec'):
                np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(a['pov'], np.stack([downsample(p) for p in b['pov']]))
            self.assertEqual(export(root/'ep', root/'review', [report['row_ids'][0]])['rows'], 1)
            with self.assertRaises(FileExistsError):
                export(root/'ep', root/'pair')
            p = root/'ep/raw/000000.npz'
            with np.load(p) as f:
                damaged = dict(f)
            damaged['pov'] = 255 - damaged['pov']
            np.savez(p, **damaged)
            with self.assertRaisesRegex(ValueError, 'Alignment'):
                export(root/'ep', root/'bad')

    def test_no_silent_action_remap(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'wide.npz'
            np.savez(p, labels=[34], groups=[8002], mask=np.ones((1,45),bool),
                     vec=np.zeros((1,67)), pov=np.zeros((1,128,128,3),np.uint8))
            with self.assertRaisesRegex(ValueError, 'exceed'):
                load_demos([p], action_count=33)
            self.assertEqual(load_demos([p], action_count=45)['mask'].shape[1], 45)
            self.assertFalse(load_demos([p])['mask'][0, 45])

    def test_near_bank_lock_stall_and_reset(self):
        e = Expert()
        e.reset(get_task('wood'))
        grid = np.ones(GRID_CELLS, dtype=int)
        grid[grid_index(1,0,0)] = grid[grid_index(0,0,2)] = 4
        priv = dict(grid=grid, grid_offset=(-.8,0,-.5))
        s = dict(x=.8,y=62,z=.5,yaw=-90,ticks=0)
        mem = SimpleNamespace(last_macro='noop')
        self.assertEqual(e.swim_to_land(s,priv,mem),'forward_jump')
        self.assertEqual(e.bank,(1.5,63,.5))
        mem.last_macro='forward_jump'
        for _ in range(4):
            s['ticks'] += 8
            e.swim_to_land(s,priv,mem)
        self.assertEqual(e.bank,(.5,63,2.5))
        e.reset(get_task('wood'))
        self.assertIsNone(e.bank)
        self.assertFalse(e.bank_avoid)


    def test_flooded_site_and_emergency_exit(self):
        teacher = Expert()
        teacher.reset(get_task('shelter'))
        grid = np.ones(GRID_CELLS, dtype=int)
        grid[grid_index(0,-1,0)] = 4
        grid[grid_index(1,-2,0)] = 7
        priv = dict(grid=grid)
        self.assertTrue(teacher._flood_risk(priv))
        s = dict(x=0., y=65., z=0., pitch=0., yaw=0., air=300, dy=0, stuck=0,
                 wood=0, wooden_pickaxe=0, hand='air', dirt=0, cobblestone=0)
        self.assertNotEqual(teacher.shelter(s,None,priv),'dig_down')
        self.assertIsNone(teacher.shaft_anchor)
        grid[grid_index(1,-2,0)] = 4
        self.assertFalse(teacher._flood_risk(priv))
        self.assertEqual(teacher.shelter(s,None,priv),'dig_down')
        teacher.committed = True
        grid[grid_index(0,0,0)] = 7
        s['air'] = 280
        self.assertNotEqual(teacher.act(s,priv,SimpleNamespace(spawn=None),None),'dig_down')
        self.assertTrue(teacher.water_escape)
        self.assertFalse(teacher.committed)
        self.assertIsNone(teacher.shaft_anchor)

    def test_search_budget_only_for_wood_starts(self):
        validate([dict(self.job, search_limit=3)])
        with self.assertRaises(ValueError):
            validate([dict(self.job, task='shelter', search_limit=3)])


    def test_log_pickup_requires_recent_executed_chop_and_expires(self):
        from mc_rl.privileged import ENTITY_CODES, _build_handlers
        _, handler, _ = _build_handlers()
        table = handler().from_hero(dict(XPos=0,YPos=0,ZPos=0,priv_entities=[
            dict(name='item',type='log',quantity=1,x=0,y=0,z=2)]))
        self.assertEqual(int(table[0,0]), ENTITY_CODES['log'])
        teacher = Expert()
        teacher.reset(get_task('wood'))
        teacher.mem = SimpleNamespace(last_macro='forward')
        s = dict(ticks=48,yaw=0,stuck=0)
        priv = dict(entities=[dict(name='log',dx=0,dy=0,dz=2)])
        self.assertIsNone(teacher._collect_recent_log(s,priv))
        teacher.mem.last_macro='chop'
        self.assertEqual(teacher._collect_recent_log(s,priv),'forward')
        teacher.mem.last_macro='forward'
        s['ticks'] += 64
        self.assertIsNone(teacher._collect_recent_log(s,priv))
        teacher.reset(get_task('wood'))
        self.assertIsNone(teacher._collect_recent_log(dict(s,ticks=0),priv))


    def test_stuck_only_counts_failed_horizontal_movement(self):
        from mc_rl.features import EpisodeMemory, snapshot
        from mc_rl.macros import MACROS, expand

        memory = EpisodeMemory()
        start = snapshot({})
        start.update(x=.5, z=.5)
        memory.observe(start)
        # Include the extended human controls. Centered digging is not a walk.
        for name in MACROS:
            with self.subTest(macro=name):
                steps = expand(name, start, 8)
                walking = any(step.get(k) for step in steps for k in ("forward", "back", "left", "right"))
                memory.observe(start, previous=start, macro="forward")
                memory.observe(start, previous=start, macro=name)
                self.assertEqual(memory.stuck, 2 if walking else 0)
                moved = dict(start, x=start["x"]+.25)
                memory.observe(moved, previous=start, macro="strafe_right")
                self.assertEqual(memory.stuck, 0)
                memory.observe(start, previous=moved, macro="strafe_left")
        memory.observe(dict(start, x=.51), previous=start, macro="forward_jump")
        self.assertEqual(memory.stuck, 1)
        memory.reset()
        self.assertEqual(memory.stuck, 0)

    def test_blocked_movement_reaches_turn_and_resumes_walking(self):
        from mc_rl.features import EpisodeMemory, snapshot

        teacher = Expert()
        teacher.reset(get_task("survive_day"))
        memory = EpisodeMemory()
        state = snapshot({})
        memory.observe(state)
        for expected in ("forward", "forward", "forward_jump", "forward_jump", "turn_right_big"):
            action = teacher._go(state)
            self.assertEqual(action, expected)
            memory.observe(state, previous=state, macro=action)
            state = snapshot({}, memory)
        self.assertEqual(teacher._go(state), "forward")
        wall = {"ray": {"hit": "block", "type": "leaves", "distance": 1.}}
        for action in ("craft_table", "equip_sword", "turn_left", "look_level", "sneak"):
            memory.observe(state, previous=state, macro=action)
        self.assertEqual(teacher._go(snapshot({}, memory), wall), "forward")

    def test_stuck_training_and_agent_count_once_per_macro(self):
        from mc_rl.agents import MacroAgent
        from mc_rl.macros import MACRO_INDEX
        from mc_rl.task_env import TaskEnv

        class Stationary(MockSurviveEnv):
            def _tick(self, action, first):
                super()._tick(dict(action, forward=0), first)

        actions = ["forward", "forward_jump", "look_up", "sprint_jump", "sneak"]
        env = TaskEnv(lambda seed: Stationary(seed=seed))
        self.addCleanup(env.close)
        env.reset("survive_day", 8002)
        counts = []
        for action in actions:
            env.step(MACRO_INDEX[action])
            counts.append(env.state["stuck"])
        self.assertEqual(counts, [1, 2, 0, 1, 0])

        class Scripted(MacroAgent):
            def choose(self, observation, state):
                return actions[len(self.macros)] if len(self.macros) < len(actions) else "noop"

        for repeat in (1, 8):
            base = Stationary(seed=8002, action_repeat=repeat, privileged=False)
            self.addCleanup(base.close)
            obs = base.reset()
            agent = Scripted()
            for i, expected in enumerate(counts):
                obs, _, _, _ = base.step(agent(obs, base))
                self.assertEqual(agent.pending, actions[i])
                while agent.queue:
                    obs, _, _, _ = base.step(agent(obs, base))
                self.assertEqual(agent.mem.stuck, counts[i-1] if i else 0)
            agent(obs, base)
            self.assertEqual(agent.mem.stuck, counts[-1])

    def _workbench_scene(self):
        from mc_rl.task_env import TaskEnv
        env = TaskEnv(lambda seed: MockSurviveEnv(seed=seed), expert=Expert())
        self.addCleanup(env.close)
        env.reset("survive_day", 8002)
        env.tracker.events["table_placed"] = 1
        env.tracker.collected["log"] = 3
        env.state.update(wooden_pickaxe=1, wooden_sword=0, stick=5, planks=11,
                         table_near=0, table_offset=(0, 0, 52), yaw=0)
        return env

    def test_table_pickup_updates_collection_and_inference_memory(self):
        from mc_rl.agents import MacroAgent
        from mc_rl.macros import MACRO_INDEX
        from mc_rl.task_env import TaskEnv

        env = TaskEnv(lambda seed: MockSurviveEnv(seed=seed))
        self.addCleanup(env.close)
        env.reset("survive_day", 8002)
        env.mem.place_table(env.state)
        env.base.items.append([env.base.x, env.base.z, "crafting_table"])
        env.step(MACRO_INDEX["chop"])
        self.assertEqual(env.state["crafting_table"], 1)
        self.assertEqual(env.state["table_near"], 0)
        self.assertIsNone(env.state["table_offset"])

        class PickupAgent(MacroAgent):
            def choose(self, observation, state):
                return "chop"

        for repeat in (1, 8):
            with self.subTest(repeat=repeat):
                base = MockSurviveEnv(seed=8002, action_repeat=repeat, privileged=False)
                self.addCleanup(base.close)
                obs = base.reset()
                agent = PickupAgent()
                agent.mem.place_table(env.state)
                base.items.append([base.x, base.z, "crafting_table"])
                for _ in range(48 // repeat):
                    obs, _, _, _ = base.step(agent(obs, base))
                agent(obs, base)
                self.assertEqual(agent.prev_state["crafting_table"], 1)
                self.assertEqual(agent.prev_state["table_near"], 0)
                self.assertIsNone(agent.prev_state["table_offset"])

    def test_crafting_spare_does_not_forget_nearby_table(self):
        env = self._workbench_scene()
        env.mem.place_table(env.state)
        after = dict(env.state, crafting_table=1, planks=env.state["planks"] - 4)
        env.mem.observe(after, previous=env.state, macro="craft_table")
        self.assertTrue(env.mem.table_near(after))

    def test_day_rebuild_and_reuse_carried_table(self):
        env = self._workbench_scene()
        teacher, state = env.expert, env.state
        def act():
            return teacher.act(state, {}, env.mem, env.tracker)

        self.assertEqual(act(), "craft_table")
        self.assertEqual(teacher.day_reason, "rebuild_table")
        state.update(planks=3)
        act()
        self.assertEqual(teacher.day_stage, "wood")
        state.update(log=1)
        self.assertEqual(act(), "craft_planks")
        state.update(log=0, crafting_table=1, stick=1)
        self.assertEqual(act(), "place_table")
        state.update(crafting_table=0, table_near=1, table_offset=(0, 0, 1))
        env.tracker.events["table_placed"] += 1
        self.assertEqual(act(), "craft_sword")
        self.assertEqual(env.tracker.events["table_placed"], 2)

    def test_day_return_timeout_and_unusable_location(self):
        env = self._workbench_scene()
        teacher, state = env.expert, env.state
        state.update(table_offset=(0, 0, 6))
        def act():
            return teacher.act(state, {}, env.mem, env.tracker)

        for _ in range(8):
            self.assertEqual(act(), "forward")
        self.assertEqual(act(), "craft_table")
        state.update(table_near=1, table_offset=(0, 0, 2))
        self.assertEqual(act(), "craft_sword")
        env.mem.last_macro = "craft_sword"
        self.assertEqual(act(), "craft_sword")
        self.assertEqual(act(), "craft_table")
        teacher.reset(get_task("survive_day"))
        env.mem.last_macro = "noop"
        self.assertEqual(act(), "craft_sword")
        env.mem.ticks = 10500
        self.assertEqual(act(), "dig_down")
        self.assertEqual(teacher.day_stage, "shelter")

    def test_day_pack_requires_real_table_and_bounded_pickup(self):
        from mc_rl.privileged import ENTITY_CODES, encode_block, extract
        env = self._workbench_scene()
        teacher, state = env.expert, env.state
        state.update(wooden_sword=1, hand="wooden_sword", table_near=1, table_offset=(0, 0, 1))
        # An item one block ahead and below eye level needs a downward view
        # and an unobstructed line of sight (0 is unknown, 1 is air).
        state["pitch"] = 40
        raw = dict(priv_grid=np.ones(GRID_CELLS, dtype=np.int8),
                   priv_ray=[1, encode_block("crafting_table"), 1.2])
        def act():
            return teacher.act(state, extract(raw), env.mem, env.tracker)

        self.assertEqual(act(), "equip_air")
        state["hand"] = "air"
        self.assertEqual([act(), act()], ["chop", "chop"])
        self.assertNotEqual(act(), "chop")
        raw["priv_grid"][grid_index(0,-1,1)] = encode_block("dirt")
        raw.update(priv_ray=[1, encode_block("dirt"), 1.2],
                   priv_entities=[[ENTITY_CODES["crafting_table"], 0, 0, 1, 1]])
        for _ in range(5):
            self.assertEqual(act(), "forward")
        act()
        self.assertNotEqual(teacher.day_reason, "pickup_table")
        teacher.reset(get_task("survive_day"))
        self.assertEqual(act(), "forward")
        state["crafting_table"] = 1
        act()
        self.assertNotEqual(teacher.day_reason, "pickup_table")

    def test_day_uses_resource_feedback_and_deadlines(self):
        from mc_rl.task_env import TaskEnv
        env = TaskEnv(lambda seed: MockSurviveEnv(seed=seed), expert=Expert())
        try:
            env.reset('survive_day', 8002)
            e, tracker, mem = env.expert, env.tracker, env.mem
            s = dict(env.state, food=20, meat=2, wooden_sword=1, wooden_pickaxe=1,
                     stick=1, coal=1, torch=0)
            self.assertEqual(e.act(s, {}, mem, tracker), 'craft_torch')
            self.assertEqual(e.day_stage, 'torch')
            self.assertEqual(e.act(dict(s, food=19), {}, mem, tracker), 'equip_meat')
            self.assertEqual(e.day_reason, 'first_meal_with_reserve')
            mem.ticks = 2784
            e.act(dict(s, coal=0, torch=4), {}, mem, tracker)
            self.assertEqual((e.day_stage, e.day_reason), ('daylight', 'survey_site'))
            for _ in range(3):
                self.assertEqual(e.act(dict(s, coal=0, torch=4), {}, mem, tracker), "turn_right_big")
            self.assertEqual(e.act(dict(s, coal=0, torch=4), {}, mem, tracker), "sneak")
            self.assertEqual(e.day_reason, "supplies_ready")
            self.assertIsNone(e.shaft_anchor)
            e.day_coal_since = 3000
            mem.ticks = 7704
            e.act(dict(s, coal=0), {}, mem, tracker)
            self.assertEqual((e.day_stage, e.day_reason), ('daylight', 'resume_exploration'))
            self.assertIsNone(e.shaft_anchor)
            mem.ticks = 9000
            self.assertEqual(e.act(dict(s, coal=0, torch=4), {}, mem, tracker), 'sneak')
            self.assertIsNone(e.shaft_anchor)
            self.assertEqual(e.act(dict(s, life=8, coal=0), {}, mem, tracker), 'dig_down')
            self.assertEqual(e.day_reason, 'urgent_shelter')
            e.reset(get_task("survive_day"))
            mem.ticks = 10500
            self.assertEqual(e.act(dict(s, coal=0), {}, mem, tracker), 'dig_down')
            self.assertEqual(e.day_reason, 'daylight_budget')
        finally:
            env.close()

    def test_day_coal_requires_air_face_and_shelter_light_requires_seal(self):
        from mc_rl.task_env import TaskEnv
        env = TaskEnv(lambda seed: MockSurviveEnv(seed=seed), expert=Expert())
        try:
            env.reset('survive_day', 8002)
            e, tracker, mem = env.expert, env.tracker, env.mem
            s = dict(env.state, meat=2, wooden_sword=1, wooden_pickaxe=1, stick=1, torch=0)
            grid = np.full(GRID_CELLS, 5, dtype=int)
            grid[grid_index(2,0,0)] = 6
            priv = {"grid": grid}
            self.assertFalse(e._exposed_coal(s, priv))
            grid[grid_index(1,0,0)] = 1
            priv["ray"] = dict(hit="block", type="coal_ore", distance=2.)
            self.assertEqual(e.act(s, priv, mem, tracker), 'equip_pickaxe')
            self.assertEqual(e.day_reason, 'exposed_ore')
            anchor = (s['x'], s['y'], s['z'])
            e.shaft_anchor = tracker.dig_anchor = anchor
            tracker.shaft_depth = 3
            s = dict(s, y=s['y']-3, torch=4, sky=0, hand='wooden_pickaxe', dirt=1)
            tracker.state = s
            self.assertEqual(e.act(s, {}, mem, tracker), 'seal_above')
            s['sealed'] = mem.sealed = 1
            self.assertEqual(e.act(s, {}, mem, tracker), 'place_torch')
            self.assertEqual(e.day_stage, 'lighting')
            tracker.events['torch_sealed'] = 1
            mem.last_macro = 'place_torch'
            self.assertEqual(e.act(dict(s, torch=3), {}, mem, tracker), 'sneak')
            self.assertEqual(e.day_reason, 'check_light')
            mem.last_macro = 'sneak'
            self.assertEqual(e.act(dict(s, torch=3), {}, mem, tracker), 'sneak')
            self.assertEqual(e.day_reason, 'torch_placed_stable')
            self.assertEqual(e.act(dict(s, torch=3, light=s['light'] + 1), {}, mem, tracker), 'sneak')
            self.assertEqual(e.day_reason, 'shelter_lit')
            self.assertEqual(e.act(s, {}, mem, tracker), 'turn_right_big')
            e.reset(get_task('survive_day'))
            self.assertIsNone(e.day_stage)
            self.assertEqual(e.day_light_tries, 0)
        finally:
            env.close()

    def test_day_uses_observed_block_and_does_not_equip_between_recipes(self):
        env = self._workbench_scene()
        e, s = env.expert, env.state
        s.update(table_near=1, table_offset=(0,0,1), wooden_sword=1, wooden_pickaxe=0, hand="air")
        self.assertEqual(e.act(s, {}, env.mem, env.tracker), "craft_pickaxe")
        s.update(wooden_pickaxe=1, hand="wooden_pickaxe")
        for block in ("log", "leaves", "crafting_table", "dirt"):
            self.assertEqual(e._day_tool("chop", s, {"ray": dict(hit="block", type=block)}), "equip_air")
        env.mem.last_macro = "equip_air"
        self.assertEqual(e._day_tool("chop", s, {"ray": dict(hit="block", type="log")}), "chop")
        s.update(hand="air")
        grid = np.ones(GRID_CELLS, dtype=int)
        grid[grid_index(0,-1,0)] = 5
        self.assertEqual(e._day_tool("dig_down", s, dict(grid=grid)), "equip_pickaxe")
        grid[grid_index(0,-1,0)] = 4
        self.assertEqual(e._day_tool("dig_down", s, dict(grid=grid)), "dig_down")
        self.assertEqual(e.hunt(s, dict(ray=dict(hit="entity", type="Pig", distance=1))), "equip_sword")

    def test_hunt_blocked_by_trunk_then_solid_wall(self):
        env = self._workbench_scene()
        e, s = env.expert, env.state
        s.update(wooden_sword=1, hand="air", yaw=90, pitch=0, stuck=2)
        priv = dict(entities=[dict(name="Pig", dx=-6, dy=0, dz=0)],
                    ray=dict(hit="block", type="log", distance=.3))
        self.assertEqual(e.hunt(s, priv), "chop")
        priv["ray"]["type"] = "stone"
        s.update(stuck=4)
        self.assertEqual(e.hunt(s, priv), "turn_right_big")
        s.update(stuck=0, yaw=150)
        self.assertEqual(e.hunt(s, priv), "forward")

    def test_table_features_come_only_from_standard_memory(self):
        from mc_rl.features import EpisodeMemory, snapshot, vectorize
        m = EpisodeMemory()
        raw = {"location_stats": dict(xpos=10, zpos=12, yaw=0)}
        s = snapshot(raw)
        m.observe(s)
        private = dict(raw, priv_grid=np.full(GRID_CELLS, 10), priv_ray=[1,10,1],
                       priv_entities=[[19,1,2,3,1]], table_offset=[2,3,4])
        vec = lambda obs: vectorize(snapshot(obs, m), 0)
        self.assertEqual(len(vec(raw)), 71)
        np.testing.assert_array_equal(vec(private), vec(raw))
        np.testing.assert_array_equal(vec(private)[-4:], 0)
        m.place_table(s)
        np.testing.assert_allclose(vec(private)[-4:], [1,1.4/32,0,1], atol=1e-6)
        raw["location_stats"]["yaw"] = 90
        np.testing.assert_allclose(vec(raw)[-4:], [1,1.4/32,-1,0], atol=1e-6)
        m.reset()
        np.testing.assert_array_equal(vec(private)[-4:], 0)

    def test_table_estimate_matches_training_and_inference_without_privilege(self):
        from mc_rl.agents import MacroAgent
        from mc_rl.features import vectorize
        from mc_rl.task_env import TaskEnv
        class Scripted(MacroAgent):
            def choose(self, observation, state):
                self.vec = vectorize(state, self.task_index)
                return "place_table" if not self.macros else "noop"
        env = TaskEnv(lambda seed: MockSurviveEnv(seed=seed, privileged=False))
        self.addCleanup(env.close)
        env.reset("survive_day", 8002)
        env.base.inv["crafting_table"] = env.state["crafting_table"] = 1
        obs, _, _, _ = env.step(MACRO_INDEX["place_table"])
        self.assertEqual(obs["vec"][-4], 1)
        for repeat in (1, 8):
            base = MockSurviveEnv(seed=8002, action_repeat=repeat, privileged=False)
            self.addCleanup(base.close)
            agent = Scripted("survive_day")
            raw = base.reset()
            base.inv["crafting_table"] = raw["inventory"]["crafting_table"] = 1
            for _ in range(16 // repeat):
                raw, *_ = base.step(agent(raw, base))
            agent(raw, base)
            np.testing.assert_allclose(agent.vec[-4:], obs["vec"][-4:], atol=1e-6)
            other = MockSurviveEnv(seed=8003, action_repeat=repeat, privileged=False)
            self.addCleanup(other.close)
            agent(other.reset(), other)
            np.testing.assert_array_equal(agent.vec[-4:], 0)

    def test_wait_compaction_preserves_events_and_rejects_other_protocols(self):
        from scripts.export_route3 import compact_wait_rows
        from mc_rl.features import snapshot
        s = snapshot({})
        rows = [dict(before=s, after=s, executed="sneak", legal=True, milestones=[],
                     audit=dict(day_stage="wait", day_reason="torch_placed_stable")) for _ in range(200)]
        rows[47]["after"] = dict(s, food=17)
        rows[93]["milestones"] = ["night"]
        rows[122]["executed"] = "eat"
        rows[153]["audit"] = dict(day_stage="escape")
        keep = compact_wait_rows(rows, set(range(len(rows))))
        self.assertTrue({0,47,93,122,153,199} <= keep)
        self.assertLess(len(keep), 70)
        with tempfile.TemporaryDirectory() as d:
            for w, schema in ((47, ""), (46, "visual47-scan3-v2"), (46, "")):
                p = Path(d)/"other.npz"
                np.savez(p, mask=np.ones((1,w), bool), labels=[45], action_schema=schema)
                with self.assertRaisesRegex(ValueError, "protocol"):
                    load_demos([p], action_count=33)

    def test_placement_audit_distinguishes_returned_torch_and_light(self):
        from scripts.export_route3 import annotate
        from mc_rl.features import snapshot
        a = dict(snapshot({}), torch=4, light=0, sky=0, sealed=1)
        b = dict(a, torch=3)
        place = dict(executed="place_torch", legal=True, before=a, after=b, milestones=["★lit"])
        wait = dict(executed="sneak", legal=True, before=b, after=b, milestones=[])
        evidence = lambda end: list(annotate([place, dict(wait, after=end)]))[0]["evidence"]
        self.assertIn("torch_placed_stable", evidence(b))
        self.assertNotIn("shelter_lit", evidence(b))
        self.assertNotIn("torch_placed_stable", evidence(a))
        place.update(milestones=[])
        self.assertNotIn("torch_placed_stable", evidence(b))
        place.update(audit={"torch_sealed_total":1}, after=dict(b, light=12))
        self.assertIn("shelter_lit", evidence(dict(b, light=12)))

    def test_legacy_policy_and_new_policy_protocol(self):
        import torch
        from mc_rl.models import ActorCritic, save_checkpoint, load_checkpoint
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "model.pt"
            for width in (33,45,46,47):
                model = ActorCritic(67 if width < 46 else 71, width, arch="mlp")
                save_checkpoint(p, model)
                if width == 47:
                    with self.assertRaisesRegex(ValueError, "protocol"):
                        load_checkpoint(p, upgrade=True)
                    continue
                obs = dict(vec=torch.randn(2,71), mask=torch.ones(2,46,dtype=torch.bool))
                smaller = dict(obs, vec=obs["vec"][:, :model.vec_dim], mask=obs["mask"][:, :width])
                with torch.no_grad():
                    old_logits, old_value = model(smaller)
                    original, _ = load_checkpoint(p)
                    upgraded, _ = load_checkpoint(p, upgrade=True)
                    for m in (original, upgraded):
                        logits, value = m(obs)
                        torch.testing.assert_close(old_logits, logits[:, :width])
                        torch.testing.assert_close(old_value, value)

    def test_hunt_recovers_from_stationary_attack_without_animal_ray(self):
        from mc_rl.privileged import ANIMALS
        e = Expert()
        e.reset(get_task('survive_day'))
        s = dict(wooden_sword=1, hand='wooden_sword', yaw=0, pitch=45, stuck=20)
        animal = dict(name=ANIMALS[0], dx=0, dz=1, dy=0)
        self.assertEqual(e.hunt(s, {'entities':[animal]}), 'turn_right_big')
        self.assertEqual(e.hunt(s, {'entities':[animal]}), 'look_level')
        ray = dict(hit='entity', type=animal['name'], distance=1.)
        self.assertEqual(e.hunt(s, {'entities':[animal], 'ray':ray}), 'attack')

    def test_scout_sprint_disabled_near_water(self):
        grid = np.ones(GRID_CELLS, dtype=int)
        grid[grid_index(3,-1,0)] = 7
        self.assertTrue(Expert._water_near_scout({'grid':grid}))
        grid[grid_index(3,-1,0)] = 4
        self.assertFalse(Expert._water_near_scout({'grid':grid}))

    def test_torch_macro_can_reach_floor_pitch_after_sealing(self):
        from mc_rl.macros import expand
        for repeat in (1, 8):
            use = expand('place_torch', {'pitch':-70.}, repeat)
            self.assertAlmostEqual(-70 + use[0]['camera'][0] * repeat, 85.)
            self.assertEqual(use[-1], {'place':'torch'})
