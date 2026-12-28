"""Student side only. All inputs come from RGB, inventory and previous motion."""
import math
import numpy as np
from camp import aim,turn,SIDES
from landmarks import project
from student import I

def uncertain_coat(img,hit):
    """Require evidence of wool or dark hide for a close, grey target."""
    _,x,y,d=hit
    u,v=int(4*x+2),int(4*y+2)
    p=img[max(0,v-12):v+13,max(0,u-12):u+13].astype(np.int16)
    r,g,b=p.transpose(2,0,1)
    neutral=np.ptp(p,axis=2)<20
    bright=(neutral&(g>=226)).sum()
    dark=(neutral&(g<55)).sum()
    brown=((r>g+8)&(g>b+3)&(r<155)&(b>=18)).sum()
    # Do not authorize an attack solely on the detector's 'coat' score.
    wool=bright>=8 and (neutral&(g>=135)).sum()>=35
    hide=dark>=75 and brown>=42 and dark>=.44*neutral.sum()
    return not (wool or hide)

def reject_target(brain,s,img):
    sight=getattr(brain,'sighting',None)
    if not sight:return True
    cue=brain.cue
    if cue in ('pink','bird'):return False
    if cue!='coat':return True
    from adjust import coat
    from canopy import birch_shape
    if coat(img,sight) and not birch_shape(img,sight):return False
    return uncertain_coat(img,sight)

def avoid(brain,s,obs,base):
    mask=base[0]['mask']
    if not mask[I['attack']] or brain.override or brain.camp.cmd is not None:return base
    # Final veto also covers the learned strike and the DAPG sampling path.
    if not reject_target(brain,s,obs['pov']):return base
    hit=getattr(brain,'sighting',None)
    if hit:
        _,x,y,d=hit
        pt=project(s,4*x+2,4*y+2,d)
        brain.rim_blocks=brain.rim_blocks[-8:]+[(pt,s['ticks']+320)]
        brain.prey.caution=brain.prey.caution[-7:]+[(pt,s['ticks']+320)]
    brain.finish(s['ticks'],'ambiguous_prey',64)
    brain.mem.forget('animal');brain.resume=0;brain.collect9=None
    brain.note11={};brain.low_status={};brain.reason='prey_uncertain_turn'
    op='turn_left_big' if hit and hit[1]>=15.5 else 'turn_right_big'
    if not obs['mask'][I[op]]:op='sneak'
    mask[:]=False;mask[I[op]]=True
    return base

FLOOR=SIDES+((-1,1),(-1,-1),(1,-1),(1,1))
def supply(c,b,s,obs):
    # Finish the room before furniture. No digging under a placed block or a broken lid.
    if not c.closed or c.stage!='furnish' or c.placed or s['furnace'] or s['cobblestone']>=8:return
    if not s['wooden_pickaxe'] or not (s['crafting_table'] or s['log']*4+s['planks']>=4):return
    if c.spare is None:
        c.spare=dict(y=s['y'],start=s['ticks'],base=s['y'],x=s['x'],z=s['z'],index=8,tries=0,stopped=False)
    a=c.spare
    if a['stopped']:return
    if (s['sky'] or b.swimming or b.wet or b.danger or b.took_hit or s['air']<296 or s['life']<12
        or s['ticks']-a['start']>2600 or a['base']-s['y']>5.1 or a['y']-s['y']>1.1
        or math.hypot(s['x']-a['x'],s['z']-a['z'])>.38):
        a['stopped']=True
        return c.wait('supply_abort')
    if not b.stable or abs(s['y']-round(s['y']))>.05:return c.wait('supply_land')
    if s['hand']!='wooden_pickaxe':return c.act('equip_pickaxe','supply_pick')
    if s['y']<a['y']-.7:
        a.update(y=s['y'],index=0,tries=0)
    if a['index']<len(FLOOR):
        x,z=FLOOR[a['index']];a['index']+=1
        yaw,pitch=aim(s,x,.48,z)
        return c.act('chop','supply_side',[turn(s,yaw,pitch),{}]+[{'attack':1}]*4+[{}])
    if a['base']-s['y']>=5 or a['tries']>=2:
        a['stopped']=True
        return
    if max(abs(s[k]%1-.5) for k in ('x','z'))>.205:
        a['stopped']=True
        return
    a['tries']+=1
    return c.act('chop','supply_lower',[turn(s,s['yaw'],89),{}]+[{'attack':1}]*3+[{},{}])

def flood_active(r):
    return bool((r.pit and r.pit.get('flood')) or r.relocate or getattr(r,'recovering',False))

def water_recovery(r,b,s,p,dry,dist):
    t=s['ticks']; pos=(s['x'],s['z'])
    if 'mark' not in p:
        p.update(mark=pos,since=t,phase=0,rounds=0,bank=None,swim_dir=s['yaw'],dry_count=0)
    r.recovering=True
    # Observe a landing without another jump. While jump is held the player
    # can run across a whole bank without a single stable observation.
    if (not dry and not b.wet and not b.swimming and s['air']>=298 and
            (s['y']>=p['y']+.7 or dist>=3) and not b.danger):
        if 'brake' not in p or t-p['brake']>=150:p['brake']=t
        if t-p['brake']<40:return b.camp.act('sneak','water_brake',[{},{}])
    # Distinguish horizontal escape from bobbing. Do not require one magic Y value.
    if math.dist(pos,p['mark'])>=.85:
        p.update(mark=pos,since=t)
        if p.get('direct'):p['phase']=0
    if dry and not b.drop and s['air']>=298:
        p['dry_count']+=1
        if p['dry_count']>=2:
            r.pit=None;r.relocate=(*pos,t);r.steered=0;r.buoy=None;r.shore_dir=None
            r.bank_exit=True
            r.outcome='bank_reached';b.dug=False;b.camp.reset();b.entry=dict(s);b.depth=0.
            b.failed_caps=b.inspect=0;b.deadline=t+800
            return 'sneak','dry_check'
        return 'sneak','water_dry_test'
    p['dry_count']=0
    if t-p['since']<170 and t-p['start']<460 and not p['phase'] and not p.get('direct'):return
    # A failed overhead cut cannot immediately restart. Swim laterally, then
    # attempt a different bank. Use the highest recent ground as a bearing.
    p['direct']=True
    phase=p['phase'];p['phase']=(phase+1)%5
    if phase==0:
        if p['bank'] is None:
            # Preserve an outward stroke. Never use the flooded shaft itself as the destination.
            p['bank']=round((math.degrees(math.atan2(p['x']-s['x'],s['z']-p['z'])) if dist>1 else s['yaw'])/90)*90
        if not p['rounds'] or t-p['since']>260:
            p['swim_dir']=p['bank']+(0,90,-90,180,45,-45,135,-135)[p['rounds']%8]
            p['rounds']+=1
    d=p['swim_dir'];jump={'jump':1,'forward':1}
    if phase==1 and s['air']>210 and not b.took_hit:
        return b.camp.act('forward_jump','water_bank_cut',[dict(turn(s,d,-12),jump=1)]+[{'jump':1,'attack':1}]*6+[jump]*4)
    if phase==2 and s['air']>215:
        return b.camp.act('forward_jump','water_step_cut',[dict(turn(s,d,36),jump=1)]+[{'jump':1,'attack':1}]*6+[jump]*5)
    if phase==3 and s['air']>155 and s['dirt']+s['cobblestone']>1 and t-p['since']>=200:
        mat='dirt' if s['dirt'] else 'cobblestone'
        return b.camp.act('forward_jump','water_footing',[dict(turn(s,d,87),jump=1),{'jump':1,'place':mat},
            {'jump':1,'place':mat},dict(turn(dict(s,pitch=87,yaw=d),d,0),jump=1)]+[jump]*3)
    if phase==4 and t-p['since']>330 and s['air']>165:
        return b.camp.act('forward_jump','water_clear',[dict(turn(s,d,-65),jump=1)]+[{'jump':1,'attack':1}]*5+[jump]*3)
    return b.camp.act('forward_jump','water_swim',[dict(turn(s,d,0),jump=1)]+[jump]*5+[{'jump':1}])
