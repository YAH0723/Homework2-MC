import json,base64,os,time
from pathlib import Path
last=0
def atomic(path,data):
    path=Path(path)
    tmp=path.with_name('.'+path.name+'-'+str(os.getpid())+'.tmp')
    tmp.write_text(data,encoding='utf-8')
    os.replace(tmp,path)
def emit(path,obj):
    atomic(path,json.dumps(obj,ensure_ascii=False,allow_nan=False))
def show(path,frame,**kw):
    global last
    if time.monotonic()-last <2:return
    last=time.monotonic()
    from mc_rl.render import _png
    emit(path,dict(**kw,frame='data:image/png;base64,'+base64.b64encode(_png(frame)).decode('ascii')))
