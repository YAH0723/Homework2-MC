from pathlib import Path

root = Path(__file__).resolve().parent
p = root / "real_checks.py"
s = p.read_text()
s = s.replace("    native_stats = {}\n","    native_stats = {}\n    table_drops = []\n",1)
s = s.replace("                      \"native_food_fields\": dict(native_stats)})",'''                      "native_food_fields": dict(native_stats), "table_drops": list(table_drops)})''',1)
s = s.replace("        native_stats.clear()\n        if isinstance(fields, dict):","""        native_stats.clear()
        table_drops.clear()
        if isinstance(fields, dict):
            table_drops.extend([e.get(key) for key in ("x","y","z")]
                               for e in fields.get("priv_entities", [])
                               if str(e.get("type", "")).split(":")[-1] == "crafting_table")""",1)
s = s.replace("    intentional_table_chops = 0\n","    intentional_table_chops = 0\n    intentional_table_moves = 0\n",1)
old='''                elif (table_drill and env.tracker.events.get("table_placed") and prior["crafting_table"] == 0
                      and not repicked_table and intentional_table_chops < 4):
                    selected, events, internal = "chop", [["intentional_table_removal"]], {}
                    intentional_table_chops += 1
'''
new='''                elif (table_drill and env.tracker.events.get("table_placed") and prior["crafting_table"] == 0
                      and not repicked_table and
                      (intentional_table_chops < 2 or intentional_table_moves < 5)):
                    if table_drops and intentional_table_moves < 5:
                        dx, dz = table_drops[0][0] - prior["x"], table_drops[0][2] - prior["z"]
                        yaw = math.degrees(math.atan2(-dx, dz))
                        selected = env.expert._turn_towards(prior, yaw) or "forward"
                        events, internal = [["intentional_table_pickup", table_drops[0]]], {}
                        intentional_table_moves += 1
                    elif intentional_table_chops < 2:
                        selected, events, internal = "chop", [["intentional_table_removal"]], {}
                        intentional_table_chops += 1
                    else:
                        selected, events, internal = "forward", [["intentional_table_pickup_without_entity"]], {}
                        intentional_table_moves += 1
'''
assert s.count(old) == 1
s=s.replace(old,new)
s=s.replace("repicked_table=repicked_table, invalid=invalid", "intentional_table_moves=intentional_table_moves, repicked_table=repicked_table, invalid=invalid")
s=s.replace('"tools-live","eat-followup"))','"tools-live","eat-followup","table-live-retest"))')
s+='''\n    if mode == "table-live-retest":
        execute_round(mode, [("tools",1202,95,False)], table_drill_seed=1202)
'''
p.write_text(s)

