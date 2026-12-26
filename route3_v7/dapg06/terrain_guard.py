"""Local checks from the student's RGB frame. No map, teacher ray or entities."""
import numpy as np
def surfaces(img,pitch):
    r,g,b=img.astype(np.int16).transpose(2,0,1)
    sand=(r>145)&(g>134)&(r-b>20)&(g-b>15)&(abs(r-g)<36)
    green=(g>32)&(r*100<g*43)&(b*100<g*52)&(g-r>27)
    sand_n=int(sand[50:].sum())
    # Cactus has saturated green sides, including when the top is below the crosshair.
    cactus=bool((sand_n>360 and green[38:,25:103].sum()>100 and green[45:,40:88].sum()>52)
                or (green[45:112,28:100].sum()>1200 and green[52:100,45:83].mean()>.34))
    water=(b>80)&(b>r+40)&(b>g+35)&(g<163)
    shore=water[66:122,34:94]
    near=bool(shore.sum()>=105 and shore.sum(1).max()>9 and pitch>=-12)
    deep=bool(water[78:122,39:89].mean()>.30 and pitch>=-10)
    floor=img[78:119,44:85].astype(np.int16)
    lum=floor.mean(2)
    gray=(np.ptp(floor,axis=2)<14)&(lum<140)
    dark=lum<40
    # A dark opening below a stone lip is hazardous. A well lit stone wall remains mineable.
    drop=bool((-16<=pitch<=35 and gray.mean()>.16 and dark.mean()>.15 and lum.std()>19)
              or (-45<=pitch<=35 and dark.mean()>.73 and gray.mean()>.32))
    fr,fg,fb=floor.transpose(2,0,1)
    if ((fg>fr+9)&(fg>fb+10)).mean()>.49:drop=False
    return cactus,near,deep,drop,sand_n

def shore_score(img):
    r,g,b=img[52:83,40:88].astype(np.int16).transpose(2,0,1)
    blue=(b>r+34)&(b>g+19)
    land=(g>r+7)&(g>b+8)|(r>b+13)&(g>b+4)
    return float(land.mean()-.65*blue.mean())
