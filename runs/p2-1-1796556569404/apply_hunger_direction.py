from pathlib import Path

root = Path(__file__).resolve().parent
expert = Path("mc_rl/expert.py")
source = expert.read_text()
before = '''        if self.in_danger(state) or self._hazard_ahead(state, priv):
            return self.go_home(state, self.mem) if self.in_danger(state) else "turn_right_big"
'''
after = '''        if self.in_danger(state):
            return self.go_home(state, self.mem)
        if self._hazard_ahead(state, priv):
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
'''
assert source.count(before) == 1
source = source.replace(before, after)
before = '''        can_craft_tool = want_tools and state["planks"] >= 2 and state["stick"] >= 1 and (
            state["wooden_sword"] < 1 or state["wooden_pickaxe"] < 1
        )
'''
after = '''        can_craft_tool = want_tools and (
            (state["wooden_sword"] < 1 and state["planks"] >= 2 and state["stick"] >= 1)
            or (state["wooden_pickaxe"] < 1 and state["planks"] >= 3 and state["stick"] >= 2)
        )
'''
assert source.count(before) == 1
expert.write_text(source.replace(before, after))

p = root / "regression.py"
content = p.read_text()
needle = 'assert e.act(dict(state, food=19., hand="beef", beef=1.), priv, mem, None) == "eat"'
assert content.count(needle) == 1
content = content.replace(needle, needle + '''
e.turn_dir = -1
e._hazard_ahead = lambda *_: True
assert e.sprint_jump(state, priv) == "turn_left_big"
''')
p.write_text(content)

p = root / "real_checks.py"
content = p.read_text().replace('"bc-paired","tools-live"))','"bc-paired","tools-live","eat-followup"))')
content += '''
    if mode == "eat-followup":
        execute_round(mode, [("eat",1203,480,False)])
'''
p.write_text(content)

