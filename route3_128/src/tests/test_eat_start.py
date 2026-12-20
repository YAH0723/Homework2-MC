"""Check the reset itself, including reuse of one base across task switches."""
import numpy as np
import pytest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.tasks import TASKS


def test_only_eat_reset_has_low_food():
    env=TaskEnv(make_base_factory('mock'),record=True,pov_size=128)
    for task in list(TASKS) + ['eat','hunt','eat','survive_day']:
        obs=env.reset(task, 460001)
        expected=(18,0) if env.task.name=='eat' else (20,5)
        assert (env.base.food,env.base.saturation)==expected
        assert (env.trace[0]['food'],env.trace[0]['saturation'])==expected
        np.testing.assert_allclose(obs['vec'][1:3]*20, expected)
    env.close()


@pytest.mark.parametrize("privileged",[True,False])
def test_only_eat_renders_starting_food_and_it_is_cleared(privileged):
    pytest.importorskip("minerl")
    import gym
    from survive_day.survive_specs import SurviveDayEnvSpec
    class Dummy(gym.Env):
        def __init__(self,spec):
            self.task=spec
    with patch.object(SurviveDayEnvSpec,"make",lambda spec: Dummy(spec)),patch('survive_day.survive_specs.require_java8'):
        base=make_base_factory("minerl",privileged=privileged,resolution=(128,128))(460001)
        spec=base.env.task
        ref=SurviveDayEnvSpec(460001,resolution=(128,128))
        assert not ref.create_agent_start()
        for start in (None,(18,0),None,(18,0),None):
            base.set_starting_food(start)
            spec.reset()
            root=ET.fromstring(spec.to_xml())
            node=root.find('.//{*}AgentStart')
            assert node is not None
            if start:
                assert len(node)==1 and node[0].tag.endswith('StartingFood')
                assert node[0].attrib==dict(food='18',foodSaturation='0')
            else:
                assert len(node)==0
            assert len(spec.create_observables())==len(ref.create_observables())+(3 if privileged else 0)
