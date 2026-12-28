import os,sys,torch,json
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
H4=HERE.parent/'V8-H4'
sys.path.insert(0,str(H4))
from control import Controller,NAMES
from options import Options
def online_features(planner):
    p,b,x,v,pos=planner.buf[-1]
    return dict(x=x[:100].copy(),v=v.copy(),pos=pos.copy(),p=p.copy(),b=b,h3=planner.current)

from options import read
