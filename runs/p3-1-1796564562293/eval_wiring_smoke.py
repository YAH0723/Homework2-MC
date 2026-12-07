import json
from pathlib import Path
from eval import analyze
root=Path(__file__).resolve().parent
case=root.parent/"p3-0-1796561944836/student-locked/selected-wood-1821"
row=json.loads((case/"result.json").read_text())
audit=analyze(row,case/"trace.jsonl")
assert audit["zero_level"]==50 and audit["repeated_no_effect"]>=49
assert not audit["progress"] and audit["input_substitutions"]==0
print("archived evaluation metrics verified:",audit["zero_level"],audit["repeated_no_effect"],audit["cap"])

