from pathlib import Path
r=Path(__file__).resolve().parent
f=r/"analysis-template.md"
s=f.read_text()
s=s.replace("所有训练、开发和留出评估均排除正式评测种子。","所有训练、开发和留出评估均排除正式评测种子。人工示范尚未获得正式使用口径，本轮所有教师标签来自规则教师。")
f.write_text(s)
f=r/"format_report.py"
s=f.read_text()
matcher='          f"[PPO 逐更新记录](runs/{ROOT.name}/ppo/metrics.jsonl)")'
updated='''          "已结束回合只覆盖庇护和合成，短预算下没有可报告的采木训练回合。"
          f"[PPO 逐更新记录](runs/{ROOT.name}/ppo/metrics.jsonl)")'''
assert s.count(matcher)==1
s=s.replace(matcher,updated)
s=s.replace('resource=", ".join(f"{k} {v/60:.2f} 分钟" for k,v in d["phase_wall_seconds"].items())',
'''resource="、".join(f"{k} {v/60:.2f} 分钟" for k,v in d["phase_wall_seconds"].items())
offline=a["runtime_s"]+d["dagger"]["offline_recovery_fit_s"]''')
s=s.replace('        f"分段为 {resource}。训练本轮计入','        f"分段为 {resource}，另有约 {offline:.1f} 秒离线拟合。训练本轮计入')
f.write_text(s)

