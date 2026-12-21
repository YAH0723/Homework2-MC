"""在同一个 MineRL 实例中依次采集单个任务的开发地图，保留每次结果。"""
import argparse, json, os, tempfile, time
from collections import Counter
from pathlib import Path
import numpy as np
from liveutil import emit,atomic,show
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.expert import Expert
from mc_rl.teachers import TEACHERS
from mc_rl.features import task_of_vectors
from mc_rl.tasks import TASK_INDEX, TASKS
from mc_rl.macros import MACROS
from mc_rl.render import save_replay
from survive_day.constants import EVAL_SEEDS
from check_episode import check
from viewer import build

def store(p,data):
    atomic(p,json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False))
class Pilot(TaskEnv):
    def observation(self,raw):
        a=raw['pov']
        assert a.shape==(128,128,3) and a.dtype==np.uint8,('unexpected native POV',a.shape)
        obs=super().observation(raw)
        assert np.array_equal(a,obs['pov'])
        return obs
    def _record(self,raw,macro,reward,newly):
        super()._record(raw,macro,reward,newly)
        self.trace[-1].update({k:self.state[k] for k in ('air','cobblestone','furnace','sealed','table_near')})
        if raw['pov'].shape!=(128,128,3): raise ValueError('unexpected native frame')

def capture(env,job,out):
    name,seed=job['task'],job['seed']
    begin=time.monotonic()
    out.mkdir(parents=True)
    print('BEGIN',out.name,time.ctime(),flush=True)
    emit(out.parents[1]/'status.json',dict(job=job,state='正在重置',started=time.time()))
    obs=env.reset(name,seed)
    assert type(env.expert.teacher) is TEACHERS[name]
    teacher_class=type(env.expert.teacher).__name__
    initial_food,initial_sat=env.state['food'],env.state['saturation']
    print('SPAWN',name,seed,initial_food,initial_sat,flush=True)
    if name=='eat':assert (initial_food,initial_sat)==(18,0)
    reset=time.monotonic()-begin
    data={k:[] for k in ('vec','pov','mask','groups','labels')}
    count=Counter()
    run_ticks=0
    escapes=0
    end=False
    def dump():
        n=len(data['labels'])
        a={k:np.stack(v) for k,v in data.items()}
        assert a['pov'].shape==(n,128,128,3) and a['vec'].shape==(n,67) and a['mask'].shape==(n,33)
        assert np.isfinite(a['vec']).all() and (task_of_vectors(a['vec'])==TASK_INDEX[name]).all()
        assert a['mask'][np.arange(n),a['labels']].all()
        np.savez_compressed(out/'partial.npz',**a)
        os.replace(out/'partial.npz',out/'demo.npz')
    with (out/'decisions.jsonl').open('x',buffering=1) as f,(out/'actions.jsonl').open('x',buffering=1) as a:
        while not end:
            teacher=env.expert
            lab=env.expert_action()
            assert 0<=lab<33 and obs['mask'][lab] and MACROS[lab]==teacher.last_intent
            n=len(data['labels'])+1
            before=env.mem.ticks
            prev=env.state
            # Read-only instrumentation after expert_action. Never passed to policy.
            terrain=teacher.terrain
            edge={}
            if terrain and not prev['sealed']:
                ox,oy,oz=terrain.origin
                edge=dict(origin=terrain.origin,support=terrain.rim,
                          ground=terrain.block(ox,oy-1,oz))
                if teacher.route_phase in ('主动下树','逐层下树','重选出口') or terrain.rim or edge['ground']==1 or 'veto_risk' in teacher.step_note or 'rim_exit' in teacher.step_note:
                    # The full collision grid is kept separately, aligned by pre-action step.
                    import base64,zlib
                    edge['grid8']=base64.b64encode(zlib.compress(np.asarray(terrain.grid,dtype=np.int8).tobytes())).decode('ascii')
            nxt,reward,end,info=env.step(lab)
            assert MACROS[lab]==info['macro']
            for key in ('vec','pov','mask'):data[key].append(obs[key].copy())
            data['groups'].append(seed);data['labels'].append(lab)
            count[MACROS[lab]]+=1
            s=env.state
            desc=dict(step=n,edge=edge,phase=teacher.route_phase,reason=teacher.route_reason,action=MACROS[lab],start=before,
                      ticks=info['ticks'],newly=info['newly'],life=s['life'],food=s['food'],hand=s['hand'],
                      bag={k:s[k] for k in ('log','planks','stick','crafting_table','wooden_sword','wooden_pickaxe','meat','dirt','coal','cobblestone','torch')},
                      dxz=round(float(np.hypot(s['x']-prev['x'],s['z']-prev['z'])),3))
            if MACROS[lab]=='sprint_jump':run_ticks+=info['ticks']-before
            escapes+=int(bool(teacher.loop_event))
            assert teacher.teacher.plan and type(teacher.teacher) is TEACHERS[name]
            w=teacher.wall
            tunnel=None if not w else dict(entry=w.entry,yaw=w.yaw,stage=w.stage,depth=round(w.depth,3),exit_reason=w.exit_reason)
            desc.update(stone_target=teacher.stone_target,
                        seen_stone=[k for k,(v,tick) in teacher.sight.memory.items()
                                    if v==5 and tick==before],
                        hand_before=prev['hand'],attack_hand=env.attack_hands[0] if env.attack_hands else None,
                        attack_hands=env.attack_hands,bri=prev.get('view_brightness'),tunnel=tunnel,
                        light_after=s['light'],sky_after=s['sky'],sealed_after=s['sealed'],
                        sealed_before=prev['sealed'],bri_after=s.get('view_brightness'),
                        coal_before=prev['coal'],torch_before=prev['torch'],
                        torch_placed=env.tracker.events.get('torch_placed',0),
                        torch_sealed=env.tracker.events.get('torch_sealed',0),
                        light_before=prev['light'],pitch_before=prev['pitch'],yaw_before=prev['yaw'],
                        x_before=prev['x'],z_before=prev['z'],x=s['x'],z=s['z'],
                        mine_reason=teacher.mine_reason)
            desc.update(teacher_class=teacher_class,plan=teacher.teacher.plan,
                        hunt_steps=teacher.hunt_steps,ledge_event=teacher.ledge_event,
                        food_before=prev['food'],saturation_before=prev['saturation'],
                        air_before=prev['air'],air=s['air'],water_event=teacher.water_event,
                        y_before=prev['y'],y=s['y'],saturation=s['saturation'],sprints=count['sprint_jump'],run_ticks=run_ticks,escapes=escapes,
                        recovery_level=teacher.recovery_level,planned_bank=teacher.cross_goal,
                        hunt_event=teacher.hunt_event,prey=teacher.prey,prey_id=teacher.prey_id,
                        loop_event=teacher.loop_event,shore_event=teacher.shore_event,
                        wet_before=teacher.swimming,pre_ray=teacher.aim_log)
            desc.update(tree_lock=teacher.grove.lock,tree_event=teacher.grove.note,
                        view_hint=teacher.view_hint,front_logs=teacher.sight.audit.get('logs'),
                        front_leaves=teacher.sight.audit.get('leaves'),
                        visible_entities=teacher.sight.audit.get('entities',[]),front_entities=[o['name'] for o in teacher.sight.audit.get('entities',[])],
                        pickup_goal=teacher.pickup,pending_log=teacher.pending_log,
                        trail_exit=teacher.exit_note,exit_origin=teacher.exit_origin,
                        exit_goal=teacher.exit_goal,exit_heading=teacher.exit_heading,
                        blocked=teacher.blocked,cut_goal=teacher.cut_goal,cut_cell=teacher.cut_cell,
                        cut_note=teacher.cut_note,loop_window=len(teacher.track.steps))
            desc.update(defense=teacher.guard.note,alarm=teacher.guard.note.get('alarm',''),
                        exit_plans=teacher.guard.exits.replans,sky=prev['sky'],life_before=prev['life'],
                        danger_zones=sum(expiry>before for _,expiry in teacher.guard.recent))
            desc.update(progress=teacher.approach.note,goal_stride=teacher.step_note,lead=teacher._lead,
                        attacks_on_lock=teacher._swings,meat_seen=teacher._pending_meat,
                        prey_hint=teacher._preparation)
            f.write(json.dumps(desc,ensure_ascii=False)+'\n')
            a.write(json.dumps([n,before,MACROS[lab],info['ticks'],info['newly'],s['log'],s['life'],s['food']],ensure_ascii=False)+'\n')
            show(out.parents[1]/'now.json',nxt['pov'],**desc,seed=seed,task=name,seconds=round(time.monotonic()-begin,1),reset=round(reset,1))
            obs=nxt
            if n%400==0:
                dump()
            if n%100==0 or info['newly']:
                print(name,seed,n,info['ticks'],teacher.route_phase,MACROS[lab],info['newly'],flush=True)
    duration=time.monotonic()-begin
    emit(out.parents[1]/'status.json',dict(job=job,state='保存及核验'))
    dump()
    frames=np.stack(env.frames)
    assert len(frames)==n+1 and np.array_equal(frames[:-1],np.stack(data['pov']))
    save_replay(str(out),'teacher',dict(frames=frames,trace=env.trace,episode=info['episode'],seed=seed))
    row=dict(**job,side=job['split'],source='route3_128_teacher',teacher_class=teacher_class,initial_food=initial_food,initial_saturation=initial_sat,status='complete',native=128,action_repeat=8,
             steps=n,ticks=env.mem.ticks,seconds=round(duration,2),reset_seconds=round(reset,2),actions=count,episode=info['episode'])
    store(out/'summary.json',row)
    print('END',out.name,row['seconds'],row['episode']['milestones'],flush=True)


def jobs_for(task, seeds):
    if not seeds:
        raise ValueError("请指定至少一个开发地图种子")
    if len(seeds) != len(set(seeds)):
        raise ValueError("本批次种子重复")
    if set(seeds).intersection(EVAL_SEEDS):
        raise ValueError("禁止使用正式评测种子")
    if any(not (-(2**63) <= seed < 2**63) for seed in seeds):
        raise ValueError("请使用 64 位有符号整数种子")
    return [dict(task=task, seed=seed, round=i, split="development")
            for i, seed in enumerate(seeds, 1)]


def checked(out, write=False):
    result = check(out)
    if write:
        store(out/'checked.json', result)
    print(out, json.dumps(result, ensure_ascii=False), flush=True)
    if not result['verified']:
        raise ValueError('轨迹完整性校验失败：' + result['error'])
    return result


def run(jobs):
    root = Path(__file__).resolve().parents[1]/'runs'
    root.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=jobs[0]['task']+'-', dir=str(root)))
    print('本次输出目录', dest, flush=True)
    store(dest/'jobs.json', jobs)
    # Keep MineRL and Java logs out of the source tree.
    os.chdir(dest)
    env = Pilot(make_base_factory('minerl', privileged=True, action_repeat=8,
                                  resolution=(128, 128)),
                expert=Expert(seed=1000), record=True, record_every=1, action_repeat=8,
                pov_size=128)
    try:
        for j in jobs:
            if (dest/'STOP_AFTER_MAP').exists():
                emit(dest/'status.json', dict(state='已暂停'))
                return
            out = dest/'demo'/(j['task']+'-'+str(j['seed']))
            capture(env, j, out)
            build(out)
            checked(out, write=True)
    except BaseException:
        emit(dest/'status.json', dict(state='中断，检查终端和本批目录'))
        raise
    finally:
        env.close()
    emit(dest/'status.json', dict(state='采集结束'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='仅检查任务、种子和源码配置，不启动游戏')
    mode.add_argument('--verify', metavar='EPISODE', type=Path, help='只读复核已有单局目录')
    ap.add_argument('task', choices=sorted(TEACHERS), nargs='?')
    ap.add_argument('seeds', type=int, nargs='*', metavar='SEED')
    args = ap.parse_args()
    if not __debug__:
        ap.error('请不要使用 Python 优化模式，采集时需要执行断言')
    if args.verify is not None:
        if args.task or args.seeds:
            ap.error('--verify 只接受一个单局目录')
        checked(args.verify)
        return
    if not args.task:
        ap.error('请选择任务并提供开发种子')
    try:
        jobs = jobs_for(args.task, args.seeds)
    except ValueError as exc:
        ap.error(str(exc))
    assert len(MACROS) == 33 and len(TEACHERS) == 10 and set(TEACHERS) == {t.name for t in TASKS}
    if args.check:
        print('仅预检，未启动游戏。128×128 / 33 宏动作 / repeat=8',
              TEACHERS[args.task].__name__, args.seeds)
        return
    run(jobs)


if __name__ == '__main__':
    main()
