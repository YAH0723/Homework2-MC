"""Detect a lower stone shelf against turf, using only the student's RGB."""
import numpy as np

def walkable_center(img,pitch):
    if not -8<=pitch<=38:return False
    p=img[77:120,49:79].astype(np.int16)
    r,g,b=p.transpose(2,0,1)
    turf=(g>b+17)&(g>r*.82)&(g>40)
    shadow=(np.ptp(p,axis=2)<12)&(g<70)
    return bool(turf.mean()>.56 and shadow.mean()<.06 and
                (turf.sum(1)>=9).sum()>=30 and turf[22:,9:21].mean()>.64)

def rim(img,pitch):
    if not -8<=pitch<=42:return 0
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    gray=(abs(r-g)<10)&(abs(g-b)<10)&(b<160)&(r<155)
    turf=(g>b+17)&(g>r*.82)&(g>40)
    if turf[45:105].mean()<.12:return 0
    # A side opening can cross the route before reaching the crosshair.
    band=gray[73:121,20:108]
    near=gray[80:120,34:94]
    if near.sum()<150 and (band.sum()<350 or near.sum()<60):return 0
    if band.sum(1).max()<12:return 0
    return 1 if band[:,:44].sum()>band[:,44:].sum() else -1
