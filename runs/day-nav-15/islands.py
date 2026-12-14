from test_teacher_shore import ShoreTests
for height in (0,1,2):
 for shore in (0,1,2,None):
  for xx,zz in ((.5,.5),(.7413,.1213)):
   t=ShoreTests();t.setUp()
   t.s.update(x=xx,z=zz,yaw=-165.)
   for x in range(-6,7):
    for z in range(-6,7):
     if shore is None or z<3:
      t.put(x,-1-height,z,"water")
     else:
      for dh in range(-1,shore):t.put(x,dh-height,z,"dirt")
   for dh in range(height+1):t.put(0,-1-dh,0,"dirt")
   moves=[]
   for i in range(23):
    moves.append(t.act())
    if moves[-1]=="forward_jump":break
   print("height",height,"shore",shore,"x",xx,len(moves),moves[-1],t.e.nav.note.get("replan"),t.e.bank,[(z,[t.e.nav.terrain.block(0,64+y,z) for y in range(-3,2)]) for z in range(1,4)] if len(moves)==23 and xx==.5 else '')
