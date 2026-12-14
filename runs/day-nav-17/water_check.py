"""Dry-bank choices in a known synthetic grid. No access to real maps."""
from mc_rl.teacher_navigation import Navigator
from mc_rl.features import snapshot
from mc_rl.privileged import BLOCK_CODES as B, GRID_CELLS, grid_index
import numpy as np
for shore in (1,2,3,4,6):
 for glance in (False,True):
    gr=np.ones(GRID_CELLS,dtype=np.int8)
    for dx in range(-10,11):
        for dz in range(-10,11):
            gr[grid_index(dx,-1,dz)]= B['water' if dx<=-shore else 'dirt']
    s=dict(snapshot({}),x=.5,y=64.,z=.5,pitch=25.,yaw=0.,ticks=900,sky=1)
    n=Navigator()
    n.observe(s,dict(grid=gr),None)
    if glance:n.next_glance=0
    a=n.scout(s,dict(grid=gr),coal=True)
    print('shore',shore,'glance',glance,a,n.note.get('goal'),n.note.get('replan'),n.note.get('water_distance'))
