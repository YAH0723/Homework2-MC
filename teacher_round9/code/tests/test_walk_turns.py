"""Verify the opt-in walking protocol in a separate process."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class WalkTurnsTest(unittest.TestCase):
    def test_walk_protocol(self):
        env = dict(os.environ, MC_RL_WALK_TURNS="1", OMP_NUM_THREADS="2", PYTHONPATH=".")
        subprocess.run([sys.executable, str(Path(__file__).resolve())], check=True, env=env,
                       cwd=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    import tempfile
    import numpy as np
    import torch
    from mc_rl.macros import MACROS, expand, DAY46, DAY48, ACTION_SCHEMA, compatible
    from mc_rl.agents import MacroAgent
    from mc_rl.features import vector_size
    from mc_rl.imitation import load_demos
    from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint

    assert len(MACROS) == 48 and MACROS[45] == "equip_air" and ACTION_SCHEMA == DAY48
    assert not compatible(47,None) and not compatible(48,DAY46)
    agent = MacroAgent()
    for i,yaw in ((46,-30.),(47,30.)):
        step = expand(MACROS[i],dict(pitch=17),8)
        for repeat in (1,8):
            actions = agent._emit(step,repeat)
            assert len(actions)*repeat == 8 and all(a["forward"] for a in actions)
            np.testing.assert_allclose(np.sum([a["camera"] for a in actions],axis=0)*repeat,[0,yaw])

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        vec = vector_size()
        files = []
        for w,schema in ((46,DAY46),(48,DAY48)):
            p = path/f"{w}.pt"
            model = ActorCritic(vec,w,arch="mlp")
            save_checkpoint(p,model)
            upgraded,_ = load_checkpoint(p,upgrade=True)
            torch.testing.assert_close(upgraded.pi.weight[:w],model.pi.weight)
            assert upgraded.num_actions == 48
            files.append(p.with_suffix(".npz"))
            np.savez(files[-1],labels=[w-1],vec=np.zeros((1,vec)),pov=np.zeros((1,64,64,3),np.uint8),
                     mask=np.ones((1,w),bool),groups=[w],action_schema=schema)
        m = upgraded.policy_mask({"mask":torch.ones((1,46),dtype=torch.bool)})
        assert m.shape == (1,48) and not m[:,46:].any()
        for label in (44,45,46,47):
            legacy = path/"padded.npz"
            np.savez(legacy,labels=[label],vec=np.zeros((1,vec)),pov=np.zeros((1,64,64,3),np.uint8),
                     mask=np.ones((1,48),bool))
            try:
                values = load_demos([legacy])
            except ValueError:
                assert label >= 45
            else:
                assert label == 44 and not values["mask"][:,45:].any()
        data = load_demos(files)
        assert data["labels"].tolist() == [45,47] and not data["mask"][0,46:].any()
        try:
            load_demos(files,action_count=46)
        except ValueError:
            pass
        else:
            raise AssertionError("Walk controls must not be treated as old actions")
