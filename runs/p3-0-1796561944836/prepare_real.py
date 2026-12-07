from pathlib import Path
root=Path(__file__).resolve().parent
source=(root.parent/"p2-1-1796556569404"/"real_checks.py").read_text()
source=source[:source.index("def real_paired():")]
source=source.replace('    repicked_table = False\n','    repicked_table = False\n    label_ids = []\n',1)
before='''                if save_data and observation["mask"][index]:
                    for key in ("vec", "pov", "mask"):
                        dataset[key].append(observation[key].copy())
                    dataset["labels"].append(index)
                    dataset["groups"].append(seed)
'''
after='''                source = ("student" if policy is not None else "rule_teacher")
                if events and events[0][0] in ("recorded_route", "intentional_table_removal",
                                               "intentional_table_pickup", "intentional_table_pickup_without_entity"):
                    source = "scripted_state_setup"
                saved = bool(save_data and source == "rule_teacher" and observation["mask"][index])
                if saved:
                    for key in ("vec", "pov", "mask"):
                        dataset[key].append(observation[key].copy())
                    dataset["labels"].append(index)
                    dataset["groups"].append(seed)
                    label_ids.append(decision)
'''
assert source.count(before)==1
source=source.replace(before,after)
source=source.replace('"emitted": calls, "after":', '"source": source, "label_row": len(label_ids)-1 if saved else None, "emitted": calls, "after":')
source=source.replace('                  event_steps=tail)', '                  event_steps=tail, saved_teacher_labels=len(label_ids))')
source=source.replace('limit, policy=None, save_data=False, prefix=(), table_drill=False):',
                      'limit, policy=None, save_data=False, prefix=(), table_drill=False, deadline=None):')
source=source.replace('                if done or (goal_met and task not in ("survive_day", "nightfall")):',
                      '''                if (deadline is not None and monotonic() >= deadline) or done or (
                        goal_met and task not in ("survive_day", "nightfall")):''')
source=source.replace('table_drill=seed == table_drill_seed))','table_drill=seed == table_drill_seed, deadline=started+950))')
source=source.replace('monotonic() - started > 880','monotonic() - started > 910')
(root/"p30_real.py").write_text(source+Path(root/"real_stages.py.txt").read_text())

