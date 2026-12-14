"""Excavate a ten-cell row at one height before beginning the next lower row."""


class LayeredTrench:
    LENGTH=10

    def __init__(self):
        self.depth=1;self.index=1;self.stage='row';self.current=None
        self.completed_rows=0;self.rock_rows=0;self.rock_start=0
        self.confirmed=set();self.row_stands=[]

    def point(self,c,index,depth):
        return tuple(c.entry[j]+index*c.direction[j]-(depth if j==1 else 0) for j in range(3))

    def stairs(self,c):
        return [self.point(c,i,i) for i in range(self.depth+1)]

    def adopt_path(self,c):
        # Keep the actual staircase and the current row, never old floating cells.
        c.path=[k for k in self.stairs(c) if k in c.open]
        if self.current:
            c.path.extend(k for k in self.row_stands if k in c.open and k not in c.path)

    def action(self,c,s,p):
        from mc_rl.mining_camp import add
        c.note['layered_trench']=dict(depth=self.depth,index=self.index,length=self.LENGTH,
                    stage=self.stage,completed_rows=self.completed_rows,rock_rows=self.rock_rows)
        if abs(s['y']-round(s['y']))>.05:return 'sneak'
        if self.stage=='row':
            goal=self.point(c,self.index,self.depth)
            if self.current is None:self.current=goal
            # Clear one column at a time from the previous row's floor down;
            # all higher layers of this strip have already been removed.
            stand=self.point(c,self.index-1,self.depth if self.index>self.depth else self.depth-1)
            if goal not in self.confirmed:
                a=c.route(s,stand)
                if a:return a
                top=c.entry[1]+3 if self.depth==1 else goal[1]+2
                for y in range(top,goal[1]-1,-1):
                    a=c.clear(s,p,(goal[0],y,goal[2]))
                    if a:return a
                a=c.floor(s,p,goal)
                if a:return a
                c.open.add(goal);c.daylight_cells.add(goal);self.confirmed.add(goal)
            a=c.walk(s,goal)
            if a:return a
            if goal not in self.row_stands:self.row_stands.append(goal)
            c.cut_steps+=1;self.adopt_path(c)
            if c.stone_mined>c.workface_stone_start:
                c.stone_reached=True;c.stone_level=goal[1]
            self.index+=1;self.current=None
            if self.index>self.LENGTH:self.stage='return';self.completed_rows+=1
            return 'sneak'
        anchor=self.point(c,self.depth,self.depth)
        a=c.route(s,anchor)
        if a:return a
        if c.stone_mined>self.rock_start:self.rock_rows+=1
        self.rock_start=c.stone_mined
        # After two full stone rows, change location and continue looking for coal.
        # The row geometry leaves one ascending step at each end of the approach.
        if self.rock_rows>=2 or self.depth>=self.LENGTH-1:
            c.retreat_reason='completed_layered_workface';c.transition('surface_return',s)
            return 'sneak'
        self.depth+=1;self.index=self.depth;self.stage='row';self.row_stands=[]
        self.current=None
        self.adopt_path(c)
        return 'sneak'
