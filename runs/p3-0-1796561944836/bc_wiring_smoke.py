from pathlib import Path
import numpy as np
import torch

import compare_bc as bc

torch.set_num_threads(1)
data,entries,old,frag,new,dev,_=bc.load_corpus()
assert len(set(data["groups"][dev]))>=3
fixed=min(len(old),len(frag))
rng=np.random.default_rng(23)
target=bc.balanced_target(new,min(len(new),round(.55*fixed)),entries,rng)
chosen=bc.coverage_subset(frag,fixed-len(target),entries,rng)+target
assert len(chosen)==fixed and len(set(chosen))==fixed
assert not set(data["groups"][chosen]).intersection(data["groups"][dev])
bc.STAGES=(1,)
bc.ROOT=Path(__file__).resolve().parent/"wiring-smoke"
bc.ROOT.mkdir()
summary=bc.train_variant("one-update",data,entries,chosen,np.array(dev,dtype=int))
assert summary["best"]["validation"]["n"] == len(dev)
assert (bc.ROOT/"bc-one-update.pt").is_file()
print("P3 BC one-update wiring smoke passed; no model used for evaluation.")

