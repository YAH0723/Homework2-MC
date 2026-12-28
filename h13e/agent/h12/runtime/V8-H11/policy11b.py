"""Guard the boundary between excavation and its learned pitch controller."""
from policy11 import *
class Drift11b(Drift9):
    def __init__(self):
        super().__init__()
        self.camera_phase=False
    def action(self,b,s,img):
        self.camera_phase=False
        op=super().action(b,s,img)
        # steps[0] can already point to the next waypoint after an upper cut.
        # Classify the actual request, never authorize from the queue alone.
        self.camera_phase=op in f11.LOOK
        return op
def closer(current,dest,op):
    projected={'look_up':max(-90,current-15),'look_down':min(90,current+15),'look_level':0}[op]
    return abs(projected-dest)<abs(current-dest)
class Controller11b(Controller11):
    def __init__(self,planner=None):
        super().__init__(planner=planner)
        self.mine=Drift11b()
        self.mine.camp=self.camp
    def select11(self,head,x):
        if head=='pitch' and not self.mine.camera_phase:return
        op=super().select11(head,x)
        if head=='pitch' and op is not None and not closer(self.pitch11,self.mine.steps[0],op):
            self.note11['why']='angle_guard'
            return
        return op
    def execute(self,k,obs,s):
        self.pitch11=s['pitch']
        self.mine.camera_phase=False
        return super().execute(k,obs,s)
