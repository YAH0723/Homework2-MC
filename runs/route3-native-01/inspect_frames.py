from PIL import Image,ImageDraw
import json,numpy as np,sys
from pathlib import Path
d=Path(__file__).parent
folder=next((d/sys.argv[1]).glob(sys.argv[2]+'-*'))
a=[json.loads(l) for l in (folder/'trace.jsonl').open()]
ids=list(range(int(sys.argv[3]),min(len(a),int(sys.argv[4]))))
canvas=Image.new('RGB',(6*132,((len(ids)+5)//6)*150))
draw=ImageDraw.Draw(canvas)
for k,i in enumerate(ids):
 r=a[i];x=k%6*132;y=k//6*150
 with np.load(folder/'raw'/f'{i:06d}.npz') as f:canvas.paste(Image.fromarray(f['pov']),(x,y))
 draw.text((x,y+129),f"{i} {r['executed']}",fill='white')
canvas.save('/mnt/e/Homework2-MC/route3-review-preview.png')
