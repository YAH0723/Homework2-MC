"""Plain RGB screen-space check, shared by the controller and replay audit."""
import numpy as np

def sky_gap(rgb,pitch):
    # With the seal macro looking 70 degrees up include peripheral openings as well.
    if abs(pitch+70)>5:return False
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    return bool((((b>r+14)&(b>g+5)&(b>100))|((r>213)&(g>213)&(b>213))).sum()>=10)

def audit(rows,trace,frames,events):
    # Frame i is the result of action i. Require two upward views after placement.
    last=first=longest=streak=attempts=gaps=0
    for i,row in enumerate(rows,1):
        t=trace[i]
        up=abs(t['pitch']+70)<=5
        gap=up and sky_gap(frames[i],t['pitch'])
        if row['macro']=='seal_above':
            attempts+=1
            events.setdefault('尝试放顶',i)
            if gap:
                gaps+=1
                events.setdefault('疑似缺口',i)
            if row.get('placed',0)>(rows[i-2].get('placed',0) if i>=2 else 0):
                last=i
        if gap or not row['sealed'] or not up:last=0
        if last and i>last:
            if not first:
                first=row['ticks']
                events.setdefault('画面复核',i)
            streak+=row['ticks']-rows[i-2]['ticks']
            longest=max(longest,streak)
        else:
            streak=0
    return dict(roof_check=first,checked_ticks=longest,attempts=attempts,gaps=gaps)
