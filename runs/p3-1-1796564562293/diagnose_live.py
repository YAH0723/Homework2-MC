import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from mc_rl.features import VECTOR_NAMES
from mc_rl.macros import MACRO_INDEX

root=Path(__file__).resolve().parent
p3=root.parent/"p3-0-1796561944836"
archives=json.loads((root/"archived-look-level.json").read_text())
case=p3/"student-locked/selected-wood-1821/trace.jsonl"
trace=[json.loads(line) for line in case.read_text().splitlines()]
old=trace[25:75]
# Tick and stuck dimensions have known transforms; do not reconstruct unlogged full inputs.
archives["known_vector_stuck_clip"]=[min(4,r["before"]["stuck"]/8) for r in old]
archives["number_changes_clipped_stuck"]=sum(a!=b for a,b in zip(
    archives["known_vector_stuck_clip"],archives["known_vector_stuck_clip"][1:]))
report={}
for file in sorted((root/"dagger").glob("*-[0-9]*.npz")):
    rows=[json.loads(x) for x in file.with_suffix(".jsonl").read_text().splitlines()]
    best=[]
    current=[]
    for i,row in enumerate(rows):
        is_loop=row["zero_level_state"] and row["who"]=="student" and row["executed"]=="look_level"
        if is_loop and (not current or (i==current[-1]+1 and row["episode"]==rows[current[-1]]["episode"])):
            current.append(i)
        else:
            if len(current)>len(best):
                best=current
            current=[i] if is_loop else []
    if len(current)>len(best):
        best=current
    if not best:
        continue
    with np.load(file) as data:
        vec,mask,pov,logits=(data[k][best] for k in ("vec","mask","pov","logits"))
        vec_changes=np.count_nonzero(np.any(np.diff(vec,axis=0)!=0,axis=0))
        col_changes=[dict(column=i, feature=VECTOR_NAMES[i][0] if i<len(VECTOR_NAMES) else None)
                     for i in np.flatnonzero(np.any(np.diff(vec,axis=0)!=0,axis=0)).tolist()]
        top_probs=[]
        for logit in logits:
            scores=np.exp(logit-logit.max())
            top_probs.append(float(scores[MACRO_INDEX["look_level"]]/scores.sum()))
        legal_logits=logits[:,mask[0]] if np.all(mask==mask[0]) else logits
        change_legal_logits=np.max(np.abs(np.diff(legal_logits.astype(np.float64),axis=0))) if len(best)>1 else 0.
        report[file.stem]=dict(rows=[best[0],best[-1]],length=len(best),
             changed_vec_columns=int(vec_changes),vec_details=col_changes,
             distinct_masks=len({x.tobytes() for x in mask}),
             legal_counts=Counter(int(x.sum()) for x in mask),
             distinct_pov=len({hashlib.sha256(x.tobytes()).hexdigest() for x in pov}),
             mean_pov_change=float(np.abs(np.diff(pov.astype(np.int16),axis=0)).mean()) if len(best)>1 else 0.,
             top_prob_range=[min(top_probs),max(top_probs)],max_step_logit_change=float(change_legal_logits),
             zero_effect_executed=sum(not rows[i]["effect"]["meaningful"] for i in best),
             teacher_counts=Counter(rows[i]["teacher"] for i in best if rows[i]["teacher_legal"]))
details=[]
for file in sorted((root/"dagger").glob("*.jsonl")):
    rows=[json.loads(line) for line in file.read_text().splitlines()]
    for row in rows:
        if row["zero_level_state"] and row["who"]=="teacher" and row["teacher"]!=row["student"]:
            details.append(dict(segment=file.stem,row=row["row"],teacher=row["teacher"],
                                pitch_before=row["before"]["pitch"], effect=row["effect"],
                                milestones=row["milestones"],after_y=row["after"]["y"]))
all_result=dict(historical=archives,exact_live=report,executed_corrections=details)
(root/"look-level-diagnosis.json").write_text(json.dumps(all_result,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({"exact_live":report,"executed_corrections":details},ensure_ascii=False))

