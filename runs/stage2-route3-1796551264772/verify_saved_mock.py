import importlib.util
import json
from pathlib import Path

root = Path("runs/stage2-route3-1796551264772").resolve()
folder = root / "mock"
spec = importlib.util.spec_from_file_location("completed_mock", root / "run_route3.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
report_path = folder / "result.json"
report = json.loads(report_path.read_text())
assert report["ppo"]["updates_with_policy_and_bc"] == 3
module.render_dashboard([str(folder / "ppo")], str(folder / "ppo" / "dashboard.html"))
from mc_rl.render import render_replay
from mc_rl.tasks import get_task
import numpy as np
for path in folder.glob("demo_*/replays/teacher_sample_prefix.npz"):
    with np.load(path, allow_pickle=False) as data:
        frames = data["frames"]
        metadata = json.loads(str(data["meta"]))
    points = {m.key: m.points for m in get_task("survive_day").milestones}
    earned = set()
    for step in metadata["trace"]:
        earned.update(step["newly"])
        step["score"] = sum(points[key] for key in earned)
        if step["done"]:
            earned.clear()
    metadata["episode"]["score"] = max(step["score"] for step in metadata["trace"])
    np.savez_compressed(path, frames=frames, meta=json.dumps(metadata))
    render_replay(str(path))
checkpoint = folder / "ppo" / "last.pt"
module.torch.set_num_threads(1)
module.verify_submission(folder, checkpoint, 1001)
report["submission"] = {"checkpoint": "mock/ppo/last.pt", "valid_actions": 32, "repeat": [1, 8],
                        "world_kind_for_action_test": "mock"}
report["state"] = "passed"
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("MOCK_ACCEPTANCE_PASSED", report["ppo"], report["submission"])

