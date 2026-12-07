from mc_rl.models import load_checkpoint
from offline_bc import ROOT, audit_data, score, save

model, _ = load_checkpoint(ROOT / "bc_balanced_candidate.pt")
subsets = audit_data()
results = {name: score(model, data, "candidate-"+name) for name,data in subsets.items()}
save("candidate-confusion-summary.json", results)
for name, values in results.items():
    print(name, values["n"], values["correct"], values["acc"],
          values["class_mean_recall"], len(values["predicted"]))

