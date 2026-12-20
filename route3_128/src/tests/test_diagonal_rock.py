"""Stepped river bank vs. a gap, a corner, or an unsupported entrance."""
from mc_rl.outcrop import patches
from mc_rl.mining import face
from tests.test_field import flat

def test_connected_bank_with_staggered_surface():
    # Translation of the two pairs of 2x2 stone surfaces seen from the water.
    wall={(x,y,z):5 for x,z in ((0,3),(0,4),(1,5),(1,6))for y in (64,65)}
    found=list(patches(wall))
    assert len(found)==1 and len(found[0][0])==8 and len(found[0][1])==4
    env,_=flat()
    assert face(env.state,wall,[],accessible=lambda *xyz: True)
    assert not face(env.state,wall,[],accessible=lambda *xyz: False)

def test_corner_only_and_gap_do_not_merge():
    a={(0,y,z):5 for y in (64,65) for z in (3,4)}
    for x,y,z in [(1,66,5),(0,64,6)]:
        b={(x,h,j):5 for h in (y,y+1)for j in (z,z+1)}
        assert not list(patches({**a,**b}))
    assert not list(patches({(x,64+x,0):5 for x in range(8)}))
