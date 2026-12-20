"""Short escape paths and targeted rock approaches for a teacher. No targets from unseen terrain."""
from heapq import heappop, heappush
import math
from mc_rl.branches import Branches
from mc_rl.dry_travel import project, xy
from mc_rl.woodcraft import wrap


def horizontal(cell):
    return cell[0]+.5,cell[2]+.5


def bearing(a,b):
    return math.degrees(math.atan2(a[0]-b[0],b[1]-a[1]))


class ExitPlanner:
    """Plan to a local exit, validate the actual camera and footing at every step."""
    def __init__(self):
        self.path=[]
        self.mode=None
        self.until=0
        self.fail={}
        self.start=None
        self.last=None
        self.pending=None
        self.visits={}
        self.replans=0
        self.branches=Branches()
        self.way_goal=None
        self.rock_start=None
        self.return_key=None
        self.return_best=math.inf
        self.return_edges=[]
        self.recover_until=0

    def clear(self):
        self.path=[]
        self.pending=None
        self.mode=None

    def _track_return(self,e,s,edge):
        # A successful stride can still close a loop. Measure progress against
        # a fixed fork (or the departure point), never a sliding waypoint.
        if e.exit_origin is None:return
        fork=None if self.mode=='site' else self.branches.fork
        key=(self.mode,e.exit_origin,fork,self.branches.outbound)
        distance=math.dist(xy(s),horizontal(fork) if fork else e.exit_origin)
        metric=distance if fork and not self.branches.outbound else -distance
        if self.return_key!=key or metric<self.return_best-.6:
            self.return_key=key
            self.return_best=metric
            self.return_edges=[]
        now=e.mem.ticks
        self.return_edges=[(a,t) for a,t in self.return_edges if now-t<=200]
        if any(a==edge for a,_ in self.return_edges):
            self.fail[edge]=now+128
            self.recover_until=now+128
            self.path=[]
            self.return_edges=[]
            e.exit_heading=None
            e.step_note['return_cycle']=edge
        else:
            self.return_edges.append((edge,now))

    def feedback(self,e,s):
        now=e.mem.ticks
        self.fail={edge:t for edge,t in self.fail.items() if t>now}
        if self.pending:
            point,edge,op=self.pending
            if e.mem.last_macro==op and math.dist(point,xy(s))<.15:
                self.fail[edge]=now+160
                self.path=[]
                e.step_note['blocked_edge']=edge
            elif (self.mode in ('loop','site') and e.mem.last_macro==op and not e.swimming
                  and e.terrain and e.exit_origin is not None):
                self._track_return(e,s,edge)
            self.pending=None
        if e.exit_origin is None or e.swimming:
            self.return_key=None
            self.return_edges=[]
            self.recover_until=0
        self.branches.observe(e,s)
        if e.swimming or not e.terrain:
            self.clear()
            return
        k=e.terrain.start
        if k!=self.last:
            count,expiry=self.visits.get(k,(0,0))
            self.visits[k]=(min(4,count+1) if expiry>now else 1,now+1600)
            self.last=k
            if len(self.visits)>512:
                self.visits=dict(sorted(self.visits.items(),key=lambda pair:pair[1][1])[-384:])

    def plan(self,e,s,mode,threat,goal_hint=None):
        t=e.terrain
        start=t.start
        now=e.mem.ticks
        costs={start:0.}
        prev={start:None}
        heap=[(0.,start)]
        candidates=[]
        rock=mode=='rock'
        escape_cut=mode=='loop' and now<self.recover_until and goal_hint is not None
        if rock or escape_cut:
            from mc_rl.rock_path import opening
        if rock:work={start:0}
        armed=mode=='defense'
        anchor=e.exit_origin if not armed and e.exit_origin else xy(s)
        while heap:
            g,q=heappop(heap)
            if g!=costs[q]:continue
            a,y,b=q
            loc=horizontal(q)
            radius=math.dist(loc,horizontal(start))
            if radius>=2 or (goal_hint is not None and q==goal_hint):
                height=max(-2,min(3,y-start[1]))
                score=1.3*radius+math.dist(loc,anchor)+.85*height-g-1.2*t.bank_cost(q)
                if threat:
                    score+=2.2*(math.dist(loc,threat)-math.dist(xy(s),threat))
                if goal_hint is not None:
                    score=-4.5*math.dist(q,goal_hint)-.6*g-t.bank_cost(q)
                score-=e.guard.risk(loc,now)
                if rock:
                    # Same destination for detours and excavation. Penalise
                    # stopping short; do not prefer a random far-away exit.
                    score=-math.dist(q,goal_hint)*4.5-g-t.bank_cost(q)
                if mode=='hunt':
                    # A short climb can move away in X/Z while closing the real gap.
                    score-=3.5*abs(q[1]-goal_hint[1])
                    score-=e.guard.risk(loc,now)
                if mode=='site':
                    from mc_rl.fieldwork import shaft_site,roof_stock
                    ready=not shaft_site(t,q,bool(s['wooden_pickaxe']),roof_stock(s))
                    # Choose reachable shafts before transit. If none are
                    # visible, cross the edge of the repeatedly rejected zone.
                    score+=sum(-3*max(0,5-math.dist(loc,p)) for p,end in e.field.failed_zones if end>now)
                    if ready:score+=100-2*g
                # A safe route all the way to the requested waypoint beats
                # pacing along a low-cost stretch on the wrong side of a ledge.
                if mode=='loop' and goal_hint and q==goal_hint and not e.guard.risk(loc,now):
                    score+=100
                candidates.append((score,q))
            if radius>=7.5:continue
            for dx,dz in ((0,1),(1,0),(-1,0),(0,-1)):
                nxt,problem=t._step(q,a+dx,b+dz)
                dig=0
                if (rock or (escape_cut and q==start)) and problem=='wall':
                    edge=opening(e,s,q,a+dx,b+dz)
                    if not edge:continue
                    nxt,_,dig=edge
                elif problem or not t.stand(*nxt):continue
                if (q,nxt) in self.fail:continue
                if rock and e.guard.risk(horizontal(nxt),now):continue
                if mode in ('loop','site') and e.lava.recent(horizontal(nxt),now):continue
                if abs(nxt[1]-y)>1 or max(abs(nxt[0]-start[0]),abs(nxt[2]-start[2]))>8:continue
                if ((a,b),(nxt[0],nxt[2])) in e.failed_edges:continue
                count,expiry=self.visits.get(nxt,(0,0))
                penalty=(.35 if armed else .75)*count if expiry>now else 0.
                step=1.+penalty+.28*abs(nxt[1]-y)+.25*t.bank_cost(nxt)
                if q==start:
                    step+=abs(wrap(bearing(xy(s),horizontal(nxt))-s['yaw']))/130
                if threat and math.dist(horizontal(nxt),threat)<math.dist(loc,threat):
                    step+=1.4
                ng=g+step+dig
                if ng>=costs.get(nxt,math.inf):continue
                prev[nxt],costs[nxt]=q,ng
                if rock:work[nxt]=work[q]+dig
                heappush(heap,(ng,nxt))
        self.clear()
        if not candidates:return
        goal=max(candidates)[1]
        if rock:
            self.rock_cost=dict(total=round(costs[goal],2),dig=work[goal],
                                distance_left=round(math.dist(goal,goal_hint),2))
        self.mode=mode
        self.start=xy(s)
        self.until=now+152
        self.replans+=1
        e.step_note.update(exit_plan=mode,exit_to=goal)
        while goal!=start:
            self.path.append(goal)
            goal=prev[goal]
        self.path.reverse()

    def step(self,e,s,mode,threat=None):
        if not e.terrain or e.swimming or e.landing:return
        if mode!=self.mode or e.mem.ticks>=self.until:
            self.clear()
        here=xy(s)
        goal=self.way_goal if mode in ('rock','hunt') else None
        if mode=='loop':
            if not self.path and not self.branches.route:self.branches.begin(e,s)
            goal=self.branches.next_goal(e,s)
            if e.exit_origin is None:
                self.clear()
                return
            if self.way_goal!=goal:self.clear()
        self.way_goal=goal
        if self.path and mode!="rock":
            # A macro can pass more than one waypoint.
            nearby=[i for i,c in enumerate(self.path[:4])
                    if math.dist(horizontal(c),here)<.91 and abs(c[1]-s['y'])<1.35]
            if nearby:
                self.path=self.path[max(nearby)+1:]
                if not self.path and mode=='loop' and not goal and math.dist(self.start,here)>4:
                    e.exit_goal=e.exit_heading=e.exit_origin=None
                    e.lane=s['yaw']
                    self.clear()
                    return
            if self.path and math.dist(here,horizontal(self.path[0]))>3.1:
                self.clear()
        if not self.path and mode=='rock':return
        if not self.path:self.plan(e,s,mode,threat,goal)
        if not self.path:return
        t=e.terrain
        nxt=self.path[0]
        target=horizontal(nxt)
        if mode=='loop' and e.mem.ticks<self.recover_until and goal:
            # Re-validate actual support and ray on each turn or swing.
            from mc_rl.rock_path import opening, clear_path
            _,issue=t._step(t.start,nxt[0],nxt[2])
            if issue=='wall':
                edge=opening(e,s,t.start,nxt[0],nxt[2])
                if edge and edge[0]==nxt and (t.start,nxt) not in self.fail:
                    move=clear_path(e,s,edge[1][0])
                    if move:
                        if move=='chop':self.clear()
                        return move
                self.clear()
                return
        if not t.stand(*nxt) or (t.start,nxt) in self.fail:
            self.clear()
            return
        phase='紧急撤离' if mode=='defense' else '沿出口撤离'
        if mode=='site':phase='选址脱困'
        if mode=='hunt':phase='追猎换层'
        elif mode=='rock':phase='石壁绕障'
        elif goal:phase='尝试新岔路' if self.branches.outbound else '原路回退'
        e.step_note.update(waypoint=nxt,exit_to=self.path[-1],plan_mode=mode)
        # Aim at a further waypoint only if the complete stride is traversable.
        options=[]
        for d in range(-165,181,15):
            if e.hazard(s,d) or e._wet_ahead(s,d):continue
            cells,bad=t.straight(s,s['yaw']+d,1.85,{})
            if not cells or bad or any(not t.stand(*c) for c in cells):continue
            end=project(s,d,1.5)
            if math.dist(end,target)>1.65:continue
            # A previous walk into a stair is a reason to jump, not to
            # alternate headings when the first uphill edge is clear.
            climb=(mode=='hunt' and e.blocked==1 and e.mem.last_macro=='forward'
                   and nxt[1]>t.start[1] and cells[0]==nxt)
            if e.blocked and abs(d)<15 and not climb:continue
            if any((a,b) in self.fail for a,b in zip([t.start]+cells,cells)):continue
            cost=math.dist(end,target)+.75*math.dist(end,horizontal(self.path[min(1,len(self.path)-1)]))
            if mode=='hunt':
                height=cells[-1][1]
                cost+=1.5*abs(height-nxt[1])
                if goal[1]>t.start[1] and height<t.start[1]:continue
            if mode=='rock' and goal:
                cost+=1.55*math.dist(end,horizontal(goal))
            if mode=='loop' and goal and nxt[1]>t.start[1] and cells[0]==nxt:
                cost-=1.5
            cost+=abs(d)/160
            if threat:cost-=.55*(math.dist(end,threat)-math.dist(here,threat))
            options.append((cost,d,cells))
        if not options:
            self.fail[t.start,nxt]=e.mem.ticks+96
            self.clear()
            return
        _,d,cells=min(options)
        if mode=='loop':
            e.exit_heading=s['yaw']+d
        turn=e._turn_towards(s,s['yaw']+d)
        if turn:
            if mode=='hunt':return e.note(phase,'记住猎物最后高度，转向可达的坡道',turn)
            if mode=='rock':return e.note(phase,'保持石壁目标，转向安全落脚点',turn)
            return e.note(phase,'朝可通行的出口转向，重新检查落脚点',turn)
        op='forward_jump' if any(c[1]>t.start[1] for c in cells) else 'forward'
        if mode=='rock':
            self.pending=here,(t.start,cells[0]),op
            return e.note(phase,'沿通往原石壁的通道移动，下一步复查',op)
        self.pending=here,(t.start,cells[0]),op
        e.lane=s['yaw']
        if mode=='hunt':
            return e.note(phase,'沿可达台阶靠近最后目击位置，逐步复查同一目标',op)
        return e.note(phase,'沿已检查的通道离开，复核实际位移',op)

