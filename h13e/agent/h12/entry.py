"""Student controller entry. Only course observations and the public action space."""
import importlib.util,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy12 import Controller12,H4
_spec=importlib.util.spec_from_file_location('h12_public_adapter',H4/'skills/submission.py')
_adapter=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_adapter)
from policy12 import Direct,HOME12
from wall12e import Wall
class Variant(Direct):
    def __init__(self):
        super().__init__()
        self.net=Wall(HOME12/'wall_e.npy',self.net)
    def reset(self):
        super().reset()
        if isinstance(self.net,Wall):self.net.last=0.
def build(task,deadline):
    assert (task,deadline)==('survive_day',11600)
    from hybrid13 import Hybrid
    return Hybrid(Variant(),'AB')
_adapter.Skills=build
agent=_adapter.agent
