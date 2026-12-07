from pathlib import Path
import re

root = Path(__file__).resolve().parent
expert = Path("mc_rl/expert.py")
original = (root / "p2-baseline/expert.py").read_text()
current = expert.read_text()
start, stop = "    def get_sword(", "    def shaft_depth("
restore = original[original.index(start):original.index(stop)]
before = '        if want_table_placed and state["crafting_table"] >= 1 and not placed:'
after = '''        # 历史放置里程碑不会撤销，工具还缺时手里重新出现工作台要先放回。
        can_craft_tool = want_tools and state["planks"] >= 2 and state["stick"] >= 1 and (
            state["wooden_sword"] < 1 or state["wooden_pickaxe"] < 1
        )
        if want_table_placed and state["crafting_table"] >= 1 and (not placed or can_craft_tool):'''
assert restore.count(before) == 1
restore = restore.replace(before, after)
current = current[:current.index(start)] + restore + current[current.index(stop):]
current = current.replace("        self.last_tool_attempt = None\n        self.tool_attempts = 0\n", "")
current = re.sub(r'(self\.craft_chain\([^()\n]*), priv=priv\)', r'\1)', current)
expert.write_text(current)

regression = root / "regression.py"
current = regression.read_text()
start, stop = "e.reset(get_task(\"tools\"))", "e.reset(get_task(\"eat\"))"
before_test = '''e.reset(get_task("tools"))
tracker = SimpleNamespace(events={"table_placed":1})
state = {"stick":6,"planks":5,"crafting_table":1,"wooden_sword":0,"wooden_pickaxe":1,"table_near":1,
         "log":0,"hand":"air"}
actions = [e.craft_chain(state,want_tools=True,tracker=tracker,sword_first=True)]
assert actions == ["place_table"]
assert e.craft_chain(dict(state, planks=1),want_tools=True,tracker=tracker,sword_first=True) is None
state["crafting_table"] = 0
actions.append(e.craft_chain(state,want_tools=True,tracker=tracker,sword_first=True))
state["wooden_sword"] = 1
actions.append(e.craft_chain(state,want_tools=True,tracker=tracker,sword_first=True))
assert actions == ["place_table","craft_sword","equip_sword"], actions

'''
regression.write_text(current[:current.index(start)] + before_test + current[current.index(stop):])

real = root / "real_checks.py"
current = real.read_text()
current = current.replace("save_data=False, prefix=()):", "save_data=False, prefix=(), table_drill=False):", 1)
current = current.replace("    tail = []\n","    tail = []\n    intentional_table_chops = 0\n    repicked_table = False\n",1)
old = '''                elif policy is None:
                    selected = env.expert.act'''
new = '''                elif (table_drill and env.tracker.events.get("table_placed") and prior["crafting_table"] == 0
                      and not repicked_table and intentional_table_chops < 4):
                    selected, events, internal = "chop", [["intentional_table_removal"]], {}
                    intentional_table_chops += 1
                elif policy is None:
                    selected = env.expert.act'''
assert old in current
current = current.replace(old, new, 1)
current = current.replace('                executed = info["macro"]\n','''                if (intentional_table_chops and not repicked_table and prior["crafting_table"] == 0
                        and env.state["crafting_table"] > 0):
                    repicked_table = True
                executed = info["macro"]
''',1)
current = current.replace("ended=done, scripted_prefix_steps=len(prefix), invalid=invalid", 
                          "ended=done, scripted_prefix_steps=len(prefix), intentional_table_chops=intentional_table_chops,\n                  repicked_table=repicked_table, invalid=invalid")
current = current.replace("def execute_round(mode, jobs, prefix=()):","def execute_round(mode, jobs, prefix=(), table_drill_seed=None):")
current = current.replace("save_data=save_data, prefix=prefix))","save_data=save_data, prefix=prefix,\n                                         table_drill=seed == table_drill_seed))")
current = current.replace('execute_round(mode,[("eat",1241,115,False),("tools",1411,110,False)])',
                          'execute_round(mode,[("tools",1202,110,False),("eat",1241,115,False),("tools",1411,110,False)],\n                      table_drill_seed=1202)')
real.write_text(current)

