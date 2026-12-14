"""Generate a compact evidence table from the verified four traces."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
results = json.loads((root/"comparison.json").read_text())
def table(label, read):
    return "|" + label + "|" + "|".join(str(read(v)) for v in results) + "|"

lines = [
"|观测|改前|导航初版|调度修订版|最终修订版|",
"|---|---:|---:|---:|---:|",
table("出生坐标", lambda s:", ".join(f"{k:g}" for k in s["spawn"])),
table("实际存活刻",lambda s:s["ticks"]),
table("结束生命 / 饥饿",lambda s:f"{s['health']:g} / {s['food']:g}"),
table("教师宏决策", lambda s:s["steps"]),
table("采集秒数（含重置）",lambda s:round(s["elapsed_s"],1)),
table("首批木板入包刻",lambda s:s["first_planks"] or "无"),
table("开局最长连续水平转向",lambda s:s["opening_streak"]["n"]),
table("开局累计水平转角",lambda s:f"{s['opening_yaw']:g}°"),
table("白天移动受阻 / 移动",lambda s:f"{s['blocked']} / {s['moves']}"),
table("白天对着树干跳进且位移不足",lambda s:s["failed_log_jump"]),
table("标记路段受阻后 8 步内移出 1 格 / 标记数",lambda s:str(sum(a["resumed"] for a in s["recovery"] if a["reason"]=="blocked_edge"))+" / "+str(s["replans"].get("blocked_edge",0)) if s["replans"].get("blocked_edge") else "未记录"),
table("白天经过的水平格数（去重）",lambda s:s["day_cells"]),
table("长时间小范围受阻窗口（步）",lambda s:s["obstacle_window"]["n"]),
table("最长精确移动循环（步）",lambda s:s["cycle"]["n"]),
table("白天封顶前最长连蹲（步）",lambda s:s["day_wait_open"]["n"]),
table("物资齐备或搜煤结束造成的等待（步）",lambda s:s["supply_wait"]),
table("累计原木 / 肉 / 煤 / 火把",lambda s:" / ".join(str(int(s["collected"].get(k,0))) for k in ("log","meat","coal","torch"))),
table("放置工作台成功 / 尝试",lambda s:f"{len(s['placed_table'])} / {s['actions'].get('place_table',0)}"),
table("木剑 / 木镐",lambda s:" / ".join(str(int(s["collected"].get(k,0))) for k in ("wooden_sword","wooden_pickaxe"))),
table("肉减少且饥饿恢复的进食次数",lambda s:len(s["eating"])),
table("确认封顶刻",lambda s:s["events"].get("shelter", [None,"无"])[1]),
table("放火把次数 / 最终光照",lambda s:f"{len(s['light'])} / {s['final_light']:g}"),
table("无效提案",lambda s:s["invalid"])
]
(root/"metrics.md").write_text("\n".join(lines)+"\n")
print("new only",sum(r['ticks'] for r in results[1:]),sum(r["steps"] for r in results[1:]),sum(r["elapsed_s"] for r in results[1:]))
print("last", {k:v for k,v in results[-1].items() if k in ("plans","replans","corners","eating","light","cycle","obstacle_window","stages")})
