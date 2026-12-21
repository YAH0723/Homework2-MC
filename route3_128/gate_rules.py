"""Shared by the preflight audit and the capture queue, never imported by a policy."""
def reasons(summary,task):
    r=[]
    if int(summary['land'])<10369:r.append('连通陆地不足40%')
    if int(summary['sides'])<2:r.append('外延不足两侧')
    if float(summary['near'])<40:r.append('近岸干地不足40%')
    if int(summary['logs'])<6 or int(summary['stems'])<2:r.append('近处木材不足')
    if task in ('eat','hunt') and not int(summary['animals']):r.append('未检测到同片陆地猎物')
    if task=='torch' and int(summary['rock'])<6:r.append('缺少裸露石面')
    return r

def require_clearance(jobs,records):
    if len(jobs)!=90 or len(records)!=90:raise ValueError('必须具备首批全部 90 张图的检查记录')
    for j,r in zip(jobs,records):
        if any(j[k]!=r.get(k) for k in ('machine','order','task','seed','split','stage')):
            raise ValueError('资源记录与当前任务不匹配 '+str(j['seed']))
        why=reasons(r,j['task'])
        if why:raise ValueError('未通过资源检查 '+str(j['seed'])+' '+'、'.join(why))
