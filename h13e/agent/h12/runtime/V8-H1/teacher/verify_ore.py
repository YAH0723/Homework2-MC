"""Re-run the frozen visual model on archived raw RGB, with no privileged fields."""
from regression import *
from landmarks import coal_view
from ore_track import Evidence,OreTrack,direction
from types import SimpleNamespace
import hashlib

def read(ver,k):
    p=next(Path('../DAPG'+str(ver), 'two' if ver==14 else 'four').glob('T*-'+str(k)))
    data=json.loads((p/'result.json').read_text())
    assert data['seed']==k and not data['privileged']
    for w in ('ore.pt','round3.pt'):
        assert hashlib.sha256(Path(w).read_bytes()).hexdigest()==data['sha'][w]
    a=[None]+[json.loads(l) for l in (p/'steps.jsonl').read_text().splitlines()]
    x=np.load(p/'replays/student.npz')['frames']
    assert len(x)==len(a)
    return a,x

def scan(ver,k,a,x,net):
    ev=Evidence()
    rows=[]
    n=0
    for i in range(2,len(a)):
        current=a[i];past=a[i-1]
        if current['skill']!='torch' or past['hand']!='wooden_pickaxe' or current['start']>=11120:
            ev=Evidence();continue
        n+=1
        raw=coal_view(net,x[i-1])
        accepted=ev.push(past,raw,past['macro'] in ('attack','dig_down','chop'))
        if raw or current['coal_view']:
            rows.append(dict(step=i,sec=current['start']/80,raw=raw,old=current['coal_view'],
                             prev=past['macro'],status=ev.status,passed=bool(accepted),
                             angle=[round(v,1) for v in direction(past,raw)] if raw else None))
    print(ver,k,n,'scanned',len(rows),'listed',[(r['step'],r['status']) for r in rows][:25])
    return dict(scanned=n,hits=rows)

def check_interruptions(a,x,rows):
    # Restore short local state from the recording for each pre/post-hit window.
    b=Skills('survive_day',11600);b.mining_start=1000;b.stable=2
    for hit in rows:
        for i in (hit['step']-1,hit['step']):
            s=at(a,i-1)
            if i==hit['step']-1:
                b.ore_track=OreTrack()
            b.history=[r['macro'] for r in a[i-18:i]]
            b.probe=(s['ticks']-80,s['x'],s['y'],s['z'],s['cobblestone'])
            b.mine.mode='drift';b.mine.source='wall';b.mine.stone_start=b.mine.xy=(s['x'],s['z'])
            b.mine.steps=[60,'lower',0,'advance','brake']
            inp,bias,phase=b.policy(dict(mask=student_mask(s),pov=x[i-1]),s)
            assert not b.reason.startswith('ore_'),(i,b.reason)
        assert b.ore_raw and b.ore_target is None,hit
    print('no ore interrupt on',len(rows),'candidate windows')

def side(a,x,mirror=False):
    model,_=load_checkpoint('round3.pt','cpu')
    model.eval()
    b=Skills('survive_day',11600);b.mining_start=1000;b.stable=2
    s=at(a,703)
    b.probe=(9300,s['x'],s['y'],s['z'],0)
    b.mine.mode='drift';b.mine.source='wall';b.mine.stone_start=b.mine.xy=(s['x'],s['z'])
    b.mine.steps=[60,'lower',0,'advance','brake']
    trace=[]
    for i in (704,705):
        s=at(a,i-1);s['xp']=0
        b.history=[r['macro'] for r in a[i-18:i]]
        img=x[i-1]
        if mirror:img=img[:,::-1].copy()
        inp,bias,phase=b.policy(dict(mask=student_mask(s),pov=img),s)
        z,_=model(to_tensors(as_batch([inp]),'cpu'))
        op=MACROS[int((z*b.scale+torch.as_tensor(bias)).argmax())]
        print(i,mirror,op,b.reason,b.ore_raw,b.ore_track.gate.status)
        trace.append([op,b.reason,b.ore_raw,b.ore_track.gate.status])
        if i==704:assert op==a[i]['macro']=='look_down' and b.trial
        else:
            assert b.reason=='ore_face' and not b.trial and b.probe is None
            assert op==('turn_right' if mirror else 'turn_left')
    return trace

def controls(a,x,net):
    # Dry-run the controller with a recently struck centre, then a clean repeated
    # centre. No artificial XP increment. The crop relocation is a unit test only.
    img=np.roll(x[703],(-32,12),axis=(0,1))
    b=SimpleNamespace(day=SimpleNamespace(ore=net),history=[],stable=2,falling=False)
    tr=OreTrack();s=at(a,703);s['xp']=0;s['pitch']=0
    result=[]
    for i,m in enumerate(['chop','sneak','sneak','chop','sneak']):
        b.history.append(m)
        q=tr.step(b,s,img if i!=4 else np.zeros_like(img))
        result.append(q and q[1]);s['ticks']+=8 if i!=2 else 48
    assert result==[None,None,'ore_break','ore_release','ore_collect'],result
    ev=Evidence()
    q=(.99,64,64,4)
    assert ev.push(s,q,False) is None
    assert ev.push(s,q,False) is None
    s['ticks']+=8;s['yaw']+=60
    assert ev.push(s,q,False) is None
    s['ticks']+=8;s['x']+=1
    assert ev.push(s,q,False) is None
    print('synthetic controls',result)
    return result

@torch.inference_mode()
def test():
    torch.set_num_threads(2)
    net=Skills('survive_day',11600).day.ore
    report={}
    for ver,k in [(14,211),(14,47),(13,211),(13,47)]:
        a,x=read(ver,k)
        item=report[str(ver)+'-'+str(k)]=scan(ver,k,a,x,net)
        if ver==14 and k==211:
            old=[r for r in item['hits'] if r['old']]
            assert not any(r['passed'] for r in item['hits'])
            check_interruptions(a,x,item['hits'])
            assert len(old)==11 and all(r['raw'] and not r['passed'] for r in old)
        if ver==14 and k==47:
            assert not any(r['passed'] for r in item['hits'] if 128<=r['sec']<136)
        if ver==13 and k==211:
            assert {705,706}<={r['step'] for r in item['hits'] if r['passed']}
            item['left']=side(a,x)
            item['right_control']=side(a,x,True)
            item['center_control']=controls(a,x,net)
        del x
    Path('validation.json').write_text(json.dumps(report,indent=2))
    print('PASS')
if __name__=='__main__':test()
