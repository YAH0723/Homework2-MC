"""Find broad gray surfaces off-axis, then confirm with the learned rock detector."""
from landmarks import wrap
from tracking import turn15
import math
import numpy as np

def birch_face(img):
    # A close trunk can fill even the wide grey wall detector. Check the
    # surrounding leaves and broad dark bands on a pale, neutral surface.
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    if ((g>r+6)&(g>b+8)).mean()<.065:return False
    p=img[32:96,32:96].astype(np.int16)
    neutral=np.ptp(p,axis=2)<23
    if neutral.mean()<.65:return False
    gray=p.mean(2)
    pale=np.percentile(gray,80)
    ink=(gray<pale*.35)&neutral
    return bool(pale>=85 and ink.mean()>.10 and (ink.mean(1)>.4).sum()>=3)

def isolated_gray(img):
    """Guard a first pick swing against a gray object surrounded by vegetation."""
    p=img.astype(np.int16)
    r,g,b=p.transpose(2,0,1)
    neutral=(np.ptp(p,axis=2)<17)&(g>22)&(g<174)
    grass=(g>r+6)&(g>b+10)
    sides=[mask.mean() for mask in (neutral[30:48,48:80],neutral[80:98,48:80],
                                    neutral[48:80,32:48],neutral[48:80,80:96])]
    return bool(max(sides)<.40 and grass[30:48,48:80].mean()>.20 and
                grass[80:98,48:80].mean()>.25)

def candidate(img):
    if birch_face(img):return
    band=img[47:77,8:120].astype(np.int16)
    nu=(np.ptp(band,axis=2)<18)&(band[:,:,1]>38)&(band[:,:,1]<171)
    # Broad uniform patches have support in adjacent strips. Isolated birch
    # trunks and the sky fail the width or brightness checks.
    hits=nu.reshape(3,10,14,8).mean((1,3))
    support=np.minimum(hits[1]+hits[2],hits[1]+hits[0])
    scores=(support[1:]+support[:-1])/4
    i=int(scores.argmax())
    if scores[i]<.49:return
    return 16+i*8

class Walls:
    def __init__(self):
        self.next_scan=0;self.left=0;self.cool=0;self.turns=0
        self.hits=[];self.dest=None;self.until=0;self.scanned=False
    def seek(self,b,s,img):
        t=s['ticks'];yaw=s['yaw']
        if not s['sky'] or b.wet or b.drop or b.deep or b.cactus or b.falling:return
        if t<self.cool or b.sweep or b.resume or t>=b.deadline-540:return
        if abs(s['pitch'])>8:return 'look_level'
        u=candidate(img)
        if u is not None and self.turns<5:
            if abs(u-64)>9:
                self.turns+=1
                return turn15(u-64)+('_big' if abs(u-64)>36 else '')
            if b.day.scan_note[0]>.31 and b.blocked<2:
                self.turns+=1;return 'forward'
        if self.turns>=5:
            self.turns=0;self.cool=t+150;return
        if t>=self.next_scan and not self.left:
            self.left=6;self.hits=[];self.dest=None
        if self.left:
            self.left-=1
            ground=img[70:96,40:88].astype(np.int16)
            r,g,bl=ground.transpose(2,0,1)
            openness=((g>bl+14)&(g>=r*.89)&(g>53)).mean()
            self.hits.append((openness,yaw))
            if self.left:return 'turn_right_big'
            self.next_scan=t+370;self.scanned=True
            self.dest=max(self.hits,key=lambda v:v[0])[1];self.until=t+128
        if self.dest is not None and self.until>t and b.blocked<3:
            delta=wrap(self.dest-yaw)
            if abs(delta)>24:return turn15(delta)+('_big' if abs(delta)>43 else '')
            return 'forward_jump' if b.blocked else 'forward'
        self.dest=None
