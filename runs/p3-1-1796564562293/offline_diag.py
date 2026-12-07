import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
p3=root.parent/"p3-0-1796561944836"
case=p3/"student-locked/selected-wood-1821"
trace=[json.loads(line) for line in (case/"trace.jsonl").read_text().splitlines()]
loop=[row for row in trace if 26<=row["decision"]<=75]
assert len(loop)==50 and all(r["selected"]==r["executed"]=="look_level" for r in loop)
network=[[r["decision"],*r["events"][0][1][0],r["events"][0][2]] for r in loop]
fields={key:len({json.dumps(r["before"][key],sort_keys=True) for r in loop}) for key in loop[0]["before"]}
with np.load(case/"replays/trajectory.npz") as z:
    meta=json.loads(str(z["meta"].item()))
    frames=z["frames"]
    chosen=np.array([trace[24]["tick"]<=m["ticks"]<=trace[74]["tick"] for m in meta["trace"]])
    sample=frames[chosen]
    hashes=[hashlib.sha256(frame.tobytes()).hexdigest() for frame in sample]
    diffs=np.abs(sample[1:].astype(np.int16)-sample[:-1]).mean((1,2,3)).tolist()
result=dict(seed=1821,steps=[26,75],pitch_range=[min(r["before"]["pitch"] for r in loop),max(r["before"]["pitch"] for r in loop)],
            historical_standard_fields_distinct=fields, saved_frames=len(hashes), unique_frame_hashes=len(set(hashes)),
            mean_pixel_delta_range=[min(diffs),max(diffs)], legal_count_hist=dict(Counter(x[-1] for x in network)),
            top1_prob_range=[min(x[2] for x in network),max(x[2] for x in network)],
            top1_logit_range=[min(x[3] for x in network),max(x[3] for x in network)],
            sum_no_effect=sum(all(c["camera"]==[0,0] and not c["keys"] for c in a["emitted"]) for a in loop),
            alignment="Archived replay is downsampled; only top-3 logits, legal mask count and selected state fields were saved. Exact historical vector, mask bits and teacher labels were not recorded.",
            known_vector_changes={"ticks":loop[-1]["tick"]-trace[24]["tick"],"stuck":[loop[0]["before"]["stuck"],loop[-1]["before"]["stuck"]]},
            source=str(case.relative_to(root.parent.parent)))
(root/"archived-look-level.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result),flush=True)

