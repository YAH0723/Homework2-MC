"""H9b shaft positioning. Only own pose, motion history and public observations."""
import math
from camp import Camp,center_heading,turn

class ShaftCamp(Camp):
    def reset(self):
        super().reset()
        self.committed=False
        self.adjustments=0
        self.fail_y=None

    def observe(self,s,r,m,reason):
        super().observe(s,r,m,reason)
        if reason=='camp_dig':
            self.committed=True
            self.fail_y=s['y']
            if r['y']<s['y']-.2:self.adjustments=0

    def next(self,b,s,obs):
        if self.stage!='shaft':
            return super().next(b,s,obs)
        # Do not measure depth from a jump apex or from a position before braking.
        self.started=True
        y=s['y']
        if abs(y-round(y))>.05 or not b.stable:
            return self.wait('camp_settle')
        if not self.committed or self.origin is None:
            self.origin=y
        self.depth=round(self.origin-y,2)
        if self.fail_y is not None and y<self.fail_y-.2:
            self.fails=0;self.adjustments=0;self.fail_y=None
        if self.depth<self.needed-.05 and self.depth<12:
            yaw=center_heading(s,self.adjustments)
            if yaw is not None:
                # A new hole under a straddling player is not progress. Align
                # with the excavated cell instead of crossing into another column.
                if self.committed:
                    dx,dz=.5-s['x']%1,.5-s['z']%1
                    yaw=math.degrees(math.atan2(-dx,dz))
                if self.adjustments>=6:
                    # Do not excavate while straddling blocks. Release the site
                    # on the surface. In a shaft brake briefly before retrying.
                    self.adjustments=0
                    if self.depth<.5 and not (b.wet or b.drop or b.deep or b.danger):
                        self.reset()
                        return self.act('forward_jump','camp_relocate')
                    return self.wait('camp_brake')
                self.adjustments+=1
                return self.act('sneak','camp_recenter' if self.committed else 'camp_center',
                    [turn(s,yaw,0),{'sneak':1,'forward':1},{}])
            if self.adjustments:
                self.fails=0;self.adjustments=0
        return super().next(b,s,obs)
