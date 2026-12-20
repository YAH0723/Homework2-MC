"""Exercise the real day scheduler with controlled observations."""
import pytest
from tests.test_field import flat, choose, animal, k


def show(env,tick,kind='Cow',uid=11,z=2,aim=False,extra=()):
    env.mem.ticks=tick
    env.priv.update(entities=([animal(uid,kind,z)] if kind else [])+list(extra),
                    ray=dict(type=kind,hit='entity',id=uid,distance=z) if aim else None)
    return choose(env)


@pytest.mark.parametrize('start',[8992,10496])
def test_deadline_does_not_take_away_target_or_pickup(start):
    env,g=flat()
    e=env.expert
    show(env,start,z=5)
    assert e.prey_id==11
    e.field.outcrops.sites[(.5,64,6.5)]=(start,8)
    assert show(env,start+8,aim=True,extra=[animal(12,'Cow',1)])=='attack'
    assert e.prey_id==11
    assert show(env,start+24,aim=True)=='attack'
    # At one block the drop is below a level camera. Check the real
    # down-look and feed back its angle before presenting the drop again.
    assert show(env,start+40,'beef',44,1)=='look_down'
    env.state['pitch']=15.
    show(env,start+48,'beef',44,1)
    assert e.prey_id==44 and e._source_animal[2]==11
    env.state.update(meat=1,beef=1)
    show(env,start+56,uid=12)
    assert ('Cow',11) in e.step_note['meat_credit']
    assert e.prey is None


def test_no_new_animal_at_cutoff():
    env,g=flat()
    assert show(env,10500,aim=True)!='attack'
    assert env.expert.prey is None


def test_twenty_missing_decisions_and_reacquire_then_shelter():
    env,g=flat()
    assert show(env,10496,aim=True)=='attack'
    ops=[]
    for i in range(1,21):
        ops.append(show(env,10504+8*i,uid=99,aim=True))
        assert env.expert.prey_id==11 and ops[-1]!='attack'
    assert any(m in ('forward','forward_jump','back') for m in ops[9:])
    assert show(env,10672,aim=True)=='attack'
    show(env,12000,aim=True)
    assert env.expert.field.committed and env.expert.prey is None
    assert env.expert.step_note['hunt_shelter_stop']==('Cow',11)


def test_late_drop_after_twelve_steps_and_unrelated_meat():
    env,g=flat()
    assert show(env,10496,aim=True)=='attack'
    for i in range(12):show(env,10512+8*i,None)
    show(env,10608,'beef',22,z=2)
    env.state.update(meat=1,chicken=1)
    show(env,10616,'beef',22,z=2)
    assert env.expert.prey_id==22
    env.state.update(meat=2,beef=1)
    show(env,10624,None)
    assert env.expert.prey is None and ('Cow',11) in env.expert.step_note['meat_credit']


def test_no_eighty_step_cap_if_visible():
    env,g=flat()
    show(env,9500,z=4)
    e=env.expert
    e.hunt_steps+=81
    assert show(env,10200,aim=True)=='attack' and e.prey_id==11


def test_hostile_takes_priority_with_lock():
    env,g=flat()
    show(env,10496,z=4)
    assert show(env,10504,aim=True,extra=[animal(20,'Creeper',2)])!='attack'
    assert env.expert.prey_id==11 and env.expert.guard.note['mode']=='evade'
