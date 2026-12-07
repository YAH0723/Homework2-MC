from pathlib import Path
root=Path(__file__).resolve().parent
p=root/"analysis-template.md"
s=p.read_text()
needle="\n## BC 对照"
assert s.count(needle)==1
p.write_text(s.replace(needle,"\n@FOOD_FOLLOWUP@\n"+needle))

p=root/"format_delivery.py"
s=p.read_text()
s=s.replace('    "门槛要求同一技能在至少两个独立地图上重复出现里程碑，并在进展之前有不同动作及真实位移或朝向调整。")',
'''    "1824 的候选第 32 步砍伐获得第一根原木，随后在采木任务中开始合成木板和木棍。"
    "1823 的庇护有 68/70 步视角回正、总位移为 0。1826 的狩猎有 66 次潜行，最终空气与生命降到 0。"
    "这些轨迹分别反映了无效动作重选、任务链偏离和入水后脱困不足。"
    "门槛要求同一技能在至少两个独立地图上重复出现里程碑，并在进展之前有不同动作及真实位移或朝向调整。")''')
needle='report=(ROOT/"analysis-template.md").read_text()'
insert='''food_note="进食标签缺口仍待补充。"
food_path=ROOT/"food-final-labels.json"
if food_path.exists():
    food_metrics=json.loads(food_path.read_text())
    food_run=json.loads((ROOT/"food-final/eat-1203/result.json").read_text())
    actions=food_metrics["actions"]
    found=actions.get("eat",0)
    equip=actions.get("equip_meat",0)
    if found:
        rows=[json.loads(line) for line in (ROOT/"food-final/eat-1203/trace.jsonl").read_text().splitlines()]
        meal=next(r for r in rows if "ate" in r["newly"])
        food_note=(f"锁定短测完成后，最后一次进食补采改用保持短时航向的状态准备。"
                   f"第 {meal['decision']} 步记录实际进食，饥饿 {meal['before']['food']:g}→{meal['after']['food']:g}，"
                   f"肉 {meal['before']['meat']:g}→{meal['after']['meat']:g}。保存了 "
                   f"{equip} 条装备和 {found} 条进食标签，与已锁定的 BC 训练集分开。")
    else:
        food_note=(f"锁定短测后，一次保持航向的进食补采进行了 {food_run['decisions']} 步。"
                   f"记录里程碑 {', '.join(food_run['milestones']) or '无'}，仍未获得真正进食样本。"
                   "该短测保留为定向诊断，BC 比较保持原有数据划分。")
'''
assert s.count(needle)==1
s=s.replace(needle,insert+needle)
s=s.replace('"@LOCKED_TABLE@":"\\n".join(locked_rows),','"@LOCKED_TABLE@":"\\n".join(locked_rows),"@FOOD_FOLLOWUP@":food_note,')
s=s.replace("仍缺真实装备肉和进食的可训练样本。人工采集说明已提供", "锁定的 BC 训练集仍缺真实装备肉和进食样本。{food_note} 人工采集说明已提供")
p.write_text(s)

