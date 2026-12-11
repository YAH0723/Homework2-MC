import numpy as np,json
from pathlib import Path
d=Path(__file__).parent
for name in ['Treechop','ObtainDiamond']:
    with np.load(d/(name+'.npz'),allow_pickle=False) as z:
        a={k[7:]:z[k] for k in z.files if k.startswith('action$')}
    print(name,[(k,v.shape,str(v.dtype),str(v[0])) for k,v in a.items()])
    n=len(a['forward'])
    idle=np.all(a['camera']==0,axis=1)
    for k in ('place','equip','craft','nearbyCraft','nearbySmelt'):
        if k in a:
            idle &= a[k]=='none'
    result={'ticks':n,'camera_nonzero':int(np.any(a['camera']!=0,axis=1).sum())}
    for label,keys,width in [('forward',['forward'],8),('forward_jump',['forward','jump'],8),('chop',['attack'],48)]:
        ok=idle.copy()
        for k in ('forward','left','back','right','jump','sneak','sprint','attack'):
            ok &= a[k]==int(k in keys)
        starts=[]
        i=0
        while i+width<=n:
            if ok[i:i+width].all():
                starts.append(i)
                i+=width
            else:
                i+=1
        result[label]=starts
    (d/(name+'-probe.json')).write_text(json.dumps(result))
    print({k:len(v) if isinstance(v,list) else v for k,v in result.items()})