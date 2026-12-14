import runpy, numpy as np
from pathlib import Path
from mc_rl.macros import MACROS, expand, action_mask
from mc_rl.features import snapshot
from mc_rl.agents import MacroAgent
base = runpy.run_path(str(Path(__file__).parent/'before/mc_rl/macros.py'))
assert base['MACROS'] == MACROS[:45]
for pitch in [-90., -25.,0.,45.,90.]:
    state = dict(snapshot({}), pitch=pitch, table_offset=(.9,0,-2.), table_near=1., meat=1, hand='wooden_sword')
    np.testing.assert_equal(action_mask(state)[:45], base['action_mask'](state))
    for name in MACROS[:45]:
        for repeat in (1,8):
            old, new = base["expand"](name,state,repeat),expand(name,state,repeat)
            np.testing.assert_equal(new,old)
for repeat in (1,8):
    actions=MacroAgent('survive_day')._emit(expand('equip_air',state,8),repeat)
    assert len(actions) == 8//repeat and actions[0]['equip']=='air' and sum('equip' in a for a in actions)==1
print('45 unchanged names, 450 matching expansions, 5 matching mask prefixes, equip_air once per 8 ticks at both repeats')
