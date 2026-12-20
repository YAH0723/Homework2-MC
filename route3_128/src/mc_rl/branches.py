"""Per-episode memory of actually visited junctions and retreat paths."""
import math
from collections import deque
from mc_rl.dry_travel import xy
from mc_rl.woodcraft import wrap


def point(cell):
    return cell[0]+.5,cell[2]+.5


def yaw(a,b):
    return math.degrees(math.atan2(a[0]-b[0],b[1]-a[1]))


def clear_paths(t,s):
    # One ray per 30 degrees. Reject narrow corners, water, cliffs and low ceilings.
    out=[]
    for angle in range(-180,180,30):
        cells,issue=t.straight(s,angle,3.6,{})
        if issue or not cells:continue
        if all(t.stand(*b) and abs(a[1]-b[1])<=1 for a,b in zip([t.start]+cells,cells)):
            out.append((angle,cells[-1]))
    return out


class Branches:
    def __init__(self):
        self.trail=deque(maxlen=420)
        self.nodes={}
        self.route=[]
        self.until=0
        self.fork=None
        self.retry=0
        self.last_probe=None
        self.last_tick=-1
        self.outbound=False

    def stop(self):
        self.route=[]
        self.fork=None
        self.outbound=False

    def observe(self,e,s):
        t=e.terrain
        now=e.mem.ticks
        if not t or e.swimming or e.shaft_anchor:
            self.trail.clear()
            self.stop()
            self.last_probe=None
            return
        if now>=self.until or e.exit_origin is None:self.stop()
        k=t.start
        if k!=t.origin or not t.stand(*k):return
        if self.trail:
            last=self.trail[-1][0]
            if last==k:return
            if math.dist(point(last),point(k))>6 or abs(k[1]-last[1])>1:
                self.trail.clear()
                self.last_probe=None
                self.stop()
        self.trail.append((k,now))
        if self.last_probe:
            loc=point(self.last_probe)
            if math.dist(loc,point(k))>=2.8:
                n=self.nodes[self.last_probe]
                n['tried'].add(round(yaw(loc,point(k))/30)%12)
                self.last_probe=None
            else:return
        if self.route:return
        # Merge nearby observations, but never merge vertically separate cave floors.
        close=next((q for q,n in self.nodes.items() if now-n['seen']<4800 and
                    q[1]==k[1] and math.dist(point(q),point(k))<1.65),None)
        if close is None and now-self.last_tick<12 and self.last_tick>=0:return
        self.last_tick=now
        rays=clear_paths(t,s)
        dirs={round(a/30)%12 for a,_ in rays}
        arms=sum((a-1)%12 not in dirs for a in dirs)
        open_sky=bool(s['sky'] and len(dirs)>=7)
        # Distinct exits, or a safe place outside where a retreat could end.
        if arms<3 and not open_sky and close is None:return
        if open_sky and close is None and any(n['sky'] and math.dist(q,k)<6 for q,n in self.nodes.items()):return
        if close is None:
            close=k
            self.nodes[k]=dict(tried=set(),sky=open_sky,seen=now,arms=arms,used=-10000)
        node=self.nodes[close]
        node['seen']=now
        for old,_ in reversed(self.trail):
            if math.dist(point(old),point(k))>=2.8:
                node['tried'].add(round(yaw(point(k),point(old))/30)%12)
                break
        self.last_probe=close
        # Retain actual footing, including the return through a known fork.
        if close!=k:
            self.nodes[k]=node
            self.last_probe=k
        e.step_note.update(junction=close,arms=arms,open_sky=open_sky)
        while len(self.nodes)>96:
            del self.nodes[min((q for q in self.nodes if q!=self.last_probe and q!=self.fork),key=lambda q:self.nodes[q]['seen'])]

    def begin(self,e,s):
        now=e.mem.ticks
        if self.route or now<self.retry or len(self.trail)<4:return
        self.retry=now+88
        back=[]
        candidates=[]
        # Erase closed subloops; never reverse over a missing segment.
        for k,stamp in reversed(self.trail):
            if now-stamp>2800:break
            if k in back:
                back=back[:back.index(k)+1]
                continue
            back.append(k)
            n=self.nodes.get(k)
            if not n or len(back)<4 or math.dist(xy(s),point(k))<4:continue
            if now-n['used']<880 or e.guard.risk(point(k),now)>0:continue
            if e.lava.recent(point(k),now):continue
            if len(back)>64:break
            rank=(18 if n['arms']>=3 else 0)+(24 if n['sky'] and not s['sky'] else 0)
            rank-=len(back)+2*len(n['tried'])
            candidates.append((rank,k,list(back)))
        if not candidates:return
        _,k,rev=max(candidates)
        n=self.nodes[k]
        # Mark the branch we are returning from, even when it curved out of sight.
        for old in reversed(rev):
            if math.dist(point(old),point(k))>=2.8:
                n['tried'].add(round(yaw(point(k),point(old))/30)%12)
                break
        n['used']=now
        self.route=rev
        self.fork=k
        self.until=now+min(480,112+len(rev)*18)
        e.step_note.update(backtrack_from=rev[0],return_to=k,trail_length=len(rev))

    def next_goal(self,e,s):
        now=e.mem.ticks
        if not self.route or now>=self.until:return
        here=xy(s)
        near=[i for i,k in enumerate(self.route[:6]) if math.dist(here,point(k))<1.65 and abs(s['y']-k[1])<1.2]
        if near:self.route=self.route[max(near)+1:]
        if not self.route:
            if self.outbound:
                e.step_note.update(branch_done=self.fork)
                e.lane=s['yaw']
                e.exit_origin=e.exit_heading=e.exit_goal=e.escape_yaw=None
                self.stop()
                return
            tried=self.nodes[self.fork]['tried']
            options=[]
            for a,end in clear_paths(e.terrain,s):
                if any(abs(wrap(a-30*i))<50 for i in tried):continue
                if e.guard.risk(point(end),now)>0 or e.lava.recent(point(end),now):continue
                count,expires=e.guard.exits.visits.get(end,(0,0))
                cost=abs(wrap(a-s['yaw']))/150+e.terrain.bank_cost(end)+(count if expires>now else 0)
                options.append((cost,a,end))
            if not options:
                e.step_note.update(no_new_branch=self.fork)
                self.stop()
                self.retry=now
                return
            _,a,end=min(options)
            tried.add(round(a/30)%12)
            self.route=[end]
            self.outbound=True
            self.until=now+120
            e.step_note.update(new_branch=end)
        if math.dist(here,point(self.route[0]))>6.5:
            self.stop()
            return
        goal=self.route[0]
        for k in self.route[1:4]:
            if math.dist(here,point(k))>5.5 or abs(s['y']-k[1])>1:break
            goal=k
        e.step_note.update(fork=self.fork,return_goal=goal,route_left=len(self.route))
        return goal
