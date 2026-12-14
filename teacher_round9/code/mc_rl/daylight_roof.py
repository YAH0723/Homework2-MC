"""Open deep trench columns from a verified surface rim, then return to the stairs."""
from collections import deque
import math


class DaylightRoof:
    def __init__(self):
        self.opened=set()
        self.target=None
        self.stage='entry'
        self.stand=None
        self.scans=0
        self.removed_support=set()

    @staticmethod
    def observed_nodes(c):
        from mc_rl.mining_camp import add
        nodes=set(c.open)
        nodes.update(k for k,code in c.known.items() if code==1
                     and c.known.get(add(k,dy=1))==1 and c.known.get(add(k,dy=-1)) in (4,5,6))
        return {k for k in nodes if add(k,dy=-1) not in c.roof.removed_support}

    @staticmethod
    def parents(c,s,nodes):
        from mc_rl.mining_camp import add,cell
        start=cell(s);todo=deque([start]);parents={start:None}
        while todo:
            a=todo.popleft()
            for dx,dz in ((1,0),(-1,0),(0,1),(0,-1)):
                for dy in (-1,0,1):
                    b=(a[0]+dx,a[1]+dy,a[2]+dz)
                    if b not in nodes or b in parents:continue
                    if dy>0 and c.known.get(add(a,dy=2))!=1:continue
                    parents[b]=a;todo.append(b)
        return parents

    @classmethod
    def route_known(cls,c,s,goal):
        from mc_rl.mining_camp import cell
        parents=cls.parents(c,s,cls.observed_nodes(c))
        if goal not in parents:return False,None
        k=goal
        while k!=cell(s):c.open.add(k);k=parents[k]
        return True,c.route(s,goal)

    @staticmethod
    def rim_path(c,s,target):
        from mc_rl.mining_camp import add,cell,centre
        nodes=DaylightRoof.observed_nodes(c)
        low=max(target[1],c.entry[1]-2);high=c.entry[1]+3
        candidates={k for k in nodes if (k[0],k[2])!=(target[0],target[2])
                    and k[1]==c.entry[1] and c.known.get(k)==1
                    and c.known.get(add(k,dy=1))==1 and c.known.get(add(k,dy=-1)) in (4,5,6)
                    and all(math.dist((k[0]+.5,k[1]+1.62,k[2]+.5),centre((target[0],h,target[2])))<3.95
                            for h in (low,high))}
        start=cell(s);parents=DaylightRoof.parents(c,s,nodes)
        candidates &= parents.keys()
        if not candidates:return None
        goal=min(candidates,key=lambda k:math.hypot(k[0]-target[0],k[2]-target[2]))
        path=[];k=goal
        while k!=start:path.append(k);k=parents[k]
        return goal,path[::-1]

    def action(self,c,s,p,target):
        from mc_rl.mining_camp import add
        if self.target is None and (target in self.opened or c.entry[1]-round(s['y'])<2):return None
        heights=range(c.entry[1]+3,max(target[1],c.entry[1]-2)-1,-1)
        if self.target is None and all(c.known.get((target[0],h,target[2]))==1 for h in heights):
            self.opened.add(target);return None
        if self.target!=target:
            self.target=target;self.stage='entry';self.stand=None;self.scans=0
        c.note['roof_access']=dict(stage=self.stage,target=target,stand=self.stand)
        if self.stage=='entry':
            a=c.route(s,c.entry)
            if a:return a
            self.stage='rim'
        if self.stage=='rim':
            if self.stand is None:
                found=self.rim_path(c,s,target)
                if found is None:
                    self.scans+=1
                    if self.scans>=12:
                        c.retreat_reason='no_verified_surface_rim'
                        c.transition('surface_return',s)
                        return 'sneak'
                    return 'look_level' if abs(s['pitch'])>10 else 'turn_right'
                self.stand,path=found;c.open.update(path)
            a=c.route(s,self.stand)
            if a:return a
            self.stage='clear'
        if self.stage=='clear':
            for h in heights:
                cleared=(target[0],h,target[2])
                a=c.clear(s,p,cleared)
                if a:return a
                self.removed_support.add(cleared)
                c.open={k for k in c.open if add(k,dy=-1)!=cleared}
            self.opened.add(target);self.stage='return'
        if self.stage=='return':
            found,a=self.route_known(c,s,c.path[-1])
            if not found:return 'look_level' if abs(s['pitch'])>10 else 'turn_right'
            if a:return a
            self.target=None;self.stand=None
        return None
