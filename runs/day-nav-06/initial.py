import json, math, itertools, sys, collections
C=collections.Counter
ds=lambda r: math.dist([r['before'][k] for k in 'xz'],[r['after'][k] for k in 'xz'])
R=[r for r in map(json.loads,open(sys.argv[1])) if r['after']['sealed']==0 and r['before']['ticks']<10800]
turn=lambda r:r['executed'].startswith('turn_')
right=lambda r: 'right' in r['executed']
direction=lambda r:1 if right(r) else -1
T=[r for r in R if turn(r)]
N=lambda r:r['audit']['navigation']
kind=lambda r:N(r).get('kind','-'+r['audit']['day_reason'])
key=lambda r: N(r).get('replan') or kind(r)
pairs=[(a,b) for a,b in zip(R,R[1:]) if turn(a) and turn(b)]
flip=[(a,b) for a,b in pairs if right(a)!=right(b)]
runs=[list(g) for k,g in itertools.groupby(R,key=turn) if k]
print('turn',len(T),'near still',sum(ds(r)<.1 for r in T),'reversal',len(flip),'exact',sum(a['executed'].endswith('big')==b['executed'].endswith('big') for a,b in flip),'same direction consecutive',len(pairs)-len(flip))
print('turn counts',C(key(r) for r in T))
print('runs',C(map(len,runs)),'top',[(a[0]['row'],len(a),round(sum(map(ds,a)),2)) for a in sorted(runs,key=len,reverse=True)[:10]])
print('reversals',C((key(a),key(b)) for a,b in flip).most_common(9))
print('same goal flips',sum(N(a).get('goal')==N(b).get('goal') for a,b in flip))
print('path angle combos',C((r['executed'], N(r).get('length')) for r in T if kind(r)=='scout').most_common(14))
print('moves',C(r['executed'] for r in R if not turn(r)))
def show(i,n):
 for r in R[max(0,i):i+n]:
  b=r['before'];q=N(r);print('%4d %5.1f %5.1f %4d %3d %-15s %-17s'%(r['row'],b['x'],b['z'],b['yaw'],b['pitch'],r['executed'],key(r)), str(tuple(round(x,1) for x in q.get('goal',[]))),q.get('path',[])[:3])
if __name__=='__main__':
 for a in sorted(runs,key=len,reverse=True)[:2]: show(a[0]['row']-1,len(a)+2)
 show(772,15)
