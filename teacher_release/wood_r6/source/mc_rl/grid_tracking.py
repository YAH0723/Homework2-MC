"""Teacher-only grid anchor tracking for independently sampled Malmo statistics.

At a block boundary the location stats can update one observation before the
voxel producer. Match overlapping static voxels instead of moving the tree.
"""
import itertools
import math
import numpy as np

from mc_rl.privileged import GRID_SHAPE, summarize_privileged


class GridTracker:
    def __init__(self):
        self.previous=None;self.origin=None

    def update(self,state,priv):
        if not priv or np.asarray(priv.get('grid',[])).size!=int(np.prod(GRID_SHAPE)):return priv
        grid=np.asarray(priv['grid']).reshape(GRID_SHAPE[1],GRID_SHAPE[2],GRID_SHAPE[0])
        actual=np.asarray([state[k] for k in ('x','y','z')],float)
        current=np.floor(actual).astype(int);origin=current.copy();confidence=1.
        if self.previous is not None:
            candidates=[]
            for correction in itertools.product((-1,0,1),repeat=3):
                proposed=current+correction
                shift=(proposed-self.origin)[[1,2,0]]  # array axes y,z,x
                if any(abs(int(d))>=grid.shape[i] for i,d in enumerate(shift)):continue
                new_slices=[];old_slices=[]
                for size,delta in zip(grid.shape,shift):
                    delta=int(delta)
                    new_slices.append(slice(0,size-delta) if delta>=0 else slice(-delta,size))
                    old_slices.append(slice(delta,size) if delta>=0 else slice(0,size+delta))
                new=grid[tuple(new_slices)];old=self.previous[tuple(old_slices)]
                # Landmarks distinguish horizontal shifts on otherwise flat terrain.
                weights=np.ones(old.shape,np.float32)
                weights[(old==2)|(new==2)]=40.
                weights[(old==3)|(new==3)]=5.
                score=float(np.sum(weights*(old==new))/weights.sum())
                candidates.append((score,-sum(abs(n) for n in correction),proposed))
            if candidates:
                best=max(candidates,key=lambda item:(item[0],item[1]))
                confidence=best[0]
                # Do not carry an old world's anchor into a reset or unrelated map.
                if confidence>=.93:origin=best[2]
        corrected=dict(priv)
        old_offset=np.asarray(priv.get('grid_offset',current-actual),float)
        offset=origin-actual;correction=offset-old_offset
        corrected['logs']=[tuple(np.asarray(point,float)+correction) for point in priv.get('logs',[])]
        corrected['grid_offset']=tuple(offset)
        corrected['grid_anchor']=dict(origin=origin.tolist(),reported_floor=current.tolist(),
                                      correction=(origin-current).tolist(),confidence=confidence)
        self.previous=grid.copy();self.origin=origin.copy()
        return summarize_privileged(corrected)
