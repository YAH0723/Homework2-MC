"""Small fallback gates for the student. Use only observable inputs."""
import numpy as np
from student import I

def late_tools(b,s,r):
    k=r['skill'];t=s['ticks']
    r['raw_skill']=k
    if (k not in ('wood','explore','tools') or s['wooden_pickaxe'] and s['wooden_sword']
        or b.camp.started or b.ever_held):
        b.kit_until=0
        return
    if t<7200 or not b.safe10(s):return
    if s['log']>=5:
        b.kit_until=t+400
    if t<getattr(b,'kit_until',0):
        r['skill']='tools'

def coat(img,hit):
    # Supported only by a close model detection. Use the pattern of neutral
    # wool/patches and brown hide, not general grey brightness alone.
    score,c,row,d=hit
    if score<.86 or not .7<=d<=3.1:return False
    u,v=int(4*c+2),int(4*row+2)
    p=img[max(0,v-12):v+13,max(0,u-12):u+13].astype(np.int16)
    r,g,b=p.transpose(2,0,1)
    grey=(np.ptp(p,axis=2)<=1)&(g>=88)
    if (grey.sum(0)>=4).sum()<6 or (grey.sum(1)>=4).sum()<6:return False
    dark=(r>g+7)&(g>b+4)&(r<90)&(b>13)&(r<1.46*g)&(g<1.56*b)
    cow=dark.sum()>=92 and grey.sum()>=40
    fleece=grey.sum()>=60 and ((grey&(g>=132)).sum()>=30 or grey.sum()>=108)
    return bool(cow or fleece)

def unstick(b,s,obs,base):
    if b.reason or b.override or b.camp.cmd is not None or not b.safe10(s) or b.pickup:return base
    h=b.history[-6:]
    if h not in (['look_down','look_up']*3,['look_up','look_down']*3):return base
    # Do not force a blind swing or forward motion. Change the angle for another observation.
    op='look_level' if abs(s['pitch'])>20 else 'turn_right'
    mask=base[0]['mask']
    if not (mask[I[op]] and obs['mask'][I[op]]):return base
    mask[:]=False
    mask[I[op]]=True
    b.reason='hunt_reframe'
    return base
