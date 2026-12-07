from pathlib import Path
root = Path(__file__).resolve().parent
f = root/"finalize_p21.py"
s = f.read_text()
s = s.replace('f"第 {ate_row[\'decision\']} 步达到 ate。该步食物 {ate_row[\'before\'][\'food\']:g}→{ate_row[\'after\'][\'food\']:g}，"',
              'f"第 {ate_row[\'decision\']-1} 步装备 {ate_row[\'before\'][\'hand\']}，第 {ate_row[\'decision\']} 步（{ate_row[\'tick\']:,} 刻）达到 ate。该步食物 {ate_row[\'before\'][\'food\']:g}→{ate_row[\'after\'][\'food\']:g}，"')
s = s.replace('"这是一个诊断种子的完整实机进食结果。")',
              '"这是一个诊断种子的完整实机进食结果。原始动作日志与回放保留，未当作新训练数据。")')
f.write_text(s)

