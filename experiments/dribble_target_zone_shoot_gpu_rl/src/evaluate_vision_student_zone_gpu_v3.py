"""Native held-out comparison. All scoring features are read only after stepping."""
import sys, time, json, math, shutil, multiprocessing as mp
from pathlib import Path
from contextlib import ExitStack
import torch, numpy as np, mujoco
from tools import evaluate_vision_student_zone_gpu as native
from tools.evaluate_vision_student_zone_gpu import (FrontalMatch, SECONDS, OFFSET, StudentControl,
    reset_student_episode, confirmed_kick, front_goal, kick_in_zone, med, summarize, sha256, write_json)
from tools.evaluate_vision_student_zone_gpu_v2 import load_actor as load_v2
from q1_task.student_route2 import RouteStudent

R=Path(__file__).resolve().parent.parent
D=R.parents[1]
B=D/'checkpoints/student_route2_gpu_v2_final/best.pt'
BEST=D/'checkpoints'/R.name/'best.pt'
MEDIA=D/'media'/R.name
PIN='8e01735f0286e6602e6ddfdb4c2c9750d31818d48406c982516b9ed0e3294af1'
DEV=1892000
torch.set_num_threads(1)

def load_actor(path):
    if path==B:
        assert sha256(path)==PIN
        return load_v2(path)
    s=torch.load(path,map_location='cpu',weights_only=True)
    assert (s['format'],s['architecture'],s['vision_assistance'],s['initialization'],s['base_sha256'])==(
        'q1_route2_zone_gpu_v3','RouteStudent',0.,'locked_vision_zone_v2_step700',PIN)
    assert s['train_seed']>=50_000_000
    actor=RouteStudent()
    actor.load_state_dict(s['actor'],strict=True)
    return actor.eval(),s

def run_episode(env,actor,seed,on_frame=None,*,minimum_shot_speed=None):
    env.seconds=SECONDS
    obs=reset_student_episode(env,seed,OFFSET)
    controller=StudentControl(actor)
    p=env.player
    root=p.model.jnt_dofadr[p.root_joint]
    joints=np.unique(p.model.jnt_dofadr[p.model.actuator_trnid[:,0]])
    assert len(joints)==22
    goal=release=stop=None
    count=0
    trace=[]
    while True:
        if on_frame: on_frame(p,float(p.data.time),None)
        obs,cause=env.step(controller.action(obs),after_goal=goal is not None)
        now=float(p.data.time)
        if cause=='goal' and goal is None: goal=now
        if release is None and env.controlled_entry_s is not None:
            release=next((r['time_s'] for r in env.physical_releases if confirmed_kick(r)
                          and front_goal(r,env.controlled_entry_s,True)),None)
        v=p.data.qvel
        speed=float(np.linalg.norm(v[root:root+2]))
        yaw=abs(float(v[root+5]))
        joint=float(np.abs(v[joints]).mean())
        up=-float(obs[2])
        height=float(p.data.qpos[p.root_addr+2])
        if release is not None:
            still=up>.88 and height>.34 and speed<.12 and yaw<.25 and joint<.45
            count=count+1 if still else 0
            if count>=20 and stop is None: stop=now-release
            trace.append([now,speed,yaw,joint,up,height,count])
            env.seconds=max(SECONDS,release+2.)
        if cause=='goal' and now-goal+1e-9<1.5: continue
        if cause:
            if on_frame: on_frame(p,now,cause)
            break
    kicks=[r for r in env.physical_releases if confirmed_kick(r)]
    last=kicks[-1] if kicks else None
    ok=front_goal(last,env.controlled_entry_s,cause=='goal' and up>.85 and height>.34)
    endpoint=goal+1.5 if goal is not None else release+2. if release is not None else None
    sample=next((f for f in trace if f[0]+1e-8>=endpoint),None)
    return dict(seed=seed,goal_s=goal,release_s=release,end_s=now,termination=cause,
        fell=cause=='fall',post_fall=cause=='fall' and release is not None,
        zone_goal=ok,frontal_zone_goal=ok,stop_time_s=stop,stopped_frames=count,
        stopped=bool(sample and sample[-1]>=20 and cause!='fall'),
        final_planar_speed_m_s=sample[1] if sample else None,
        last_confirmed_kick_goalward_speed_m_s=last['goalward_speed'] if last else None,
        last_kick_heading_deg=math.degrees(last['heading_error_rad']) if last else None,
        trace=trace)

def trial(seed):
    a=native.run_episode(envA,actor,seed,minimum_shot_speed=None)
    b=run_episode(envB,actor,seed)
    assert a['legal_goal']==(b['goal_s'] is not None) and a['last_confirmed_kick_goalward_speed_m_s']==b['last_confirmed_kick_goalward_speed_m_s']
    return a,b

def metrics(rows):
    aa,bb=zip(*rows)
    out=summarize(aa)
    goals=[b for a,b in rows if a['zone_goal']]
    shots=[b for b in bb if b['release_s'] is not None]
    speeds=[k['goalward_speed'] for a in aa for k in a['physical_releases']
            if confirmed_kick(k) and k['contact_start_ball_xy_m'][0]>=5.]
    out.update(peak=max(speeds,default=None),extended_falls=sum(b['fell'] for b in bb),
        post_falls=sum(b['post_fall'] for b in bb),releases=len(shots),
        stopped_shots=sum(b['stopped'] for b in shots),
        shot_final_speed=med(b['final_planar_speed_m_s'] for b in shots),
        stopped_goals=sum(b['stopped'] for b in goals),
        stopped_rate=sum(b['stopped'] for b in goals)/len(goals) if goals else None,
        final_planar_speed_m_s=med(b['final_planar_speed_m_s'] for b in goals),
        stop_time_s=med(b['stop_time_s'] for b in goals if b['stopped']),
        final_joint_speed=med(b['trace'][-1][3] for b in goals if b['trace']),
        fast_goals=sum(a['zone_goal'] and a['last_kick_goalward_speed_m_s']>=2 for a in aa))
    return out

def evaluate(path,start):
    global actor,envA,envB
    digest=sha256(path)
    dest=R/f'{start}-{digest}.json'
    if not dest.exists():
        actor,s=load_actor(path)
        envA,envB=FrontalMatch(start,SECONDS),FrontalMatch(start,SECONDS)
        with mp.get_context('fork').Pool(5) as pool:
            rows=pool.map(trial,range(start,start+20),chunksize=1)
        write_json(dest,dict(sha256=digest,rows=rows,metrics=metrics(rows)))
    data=json.loads(dest.read_text())
    assert data['sha256']==digest and [a['seed'] for a,b in data['rows']]==list(range(start,start+20))
    print(path.name,start,json.dumps(data['metrics']),flush=True)
    return data

def development(folder):
    evaluate(B,DEV)
    for step in (range(100,601,100) if str(folder).endswith("round1") else range(700,901,100)):
        path=R/folder/f'ppo-{step:05}.pt'
        while not path.exists(): time.sleep(5)
        evaluate(path,DEV)

def render(checkpoint, media, split, expected, *, loader=load_actor, minimum_shot_speed=None):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    actor, _ = loader(checkpoint)
    seed = expected['seed']
    simulator = FrontalMatch(seed, SECONDS)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [5.45, 0., .28]
    camera.distance, camera.azimuth, camera.elevation = 4.6, 90., -27.
    fps, width, height = 25, 960, 544
    video = media/f'{split}-{seed}.mp4'
    temp = video.with_suffix('.partial.mp4')
    frame_count = 0
    with ExitStack() as stack:
        writer = stack.enter_context(imageio.get_writer(
            temp, fps=fps, codec='libx264', pixelformat='yuv420p', macro_block_size=2,
            output_params=['-movflags', '+faststart']))
        model = simulator.player.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        renderer = stack.enter_context(mujoco.Renderer(model, height=height, width=width))

        def frame(player, time, cause):
            nonlocal frame_count
            if cause is None and time + 1.e-8 < frame_count / fps:
                return
            renderer.update_scene(player.data, camera=camera)
            scene = renderer.scene
            for pos, size in (([5.5, -.35, .005], [.35, .008, .005]),
                              ([5.5, .35, .005], [.35, .008, .005]),
                              ([5.15, 0., .005], [.008, .35, .005]),
                              ([5.85, 0., .005], [.008, .35, .005])):
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                                    np.array(size), np.array(pos), np.eye(3).ravel(),
                                    np.array([.1, .9, 1., .8], dtype=np.float32))
                scene.ngeom += 1
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((14, 14, 435, 53), radius=6, fill=(16, 29, 44))
            text = f'Seed {seed} | {time:.2f} s'
            if cause or time >= expected.get('goal_s',float('inf')):
                text += f" | {expected['last_confirmed_kick_goalward_speed_m_s']:.2f} m/s"
                text += f" | heading {expected['last_kick_heading_deg']:.1f} deg"
            draw.text((24, 27), text, fill='white')
            rgb = np.asarray(image)
            for _ in range(1):
                writer.append_data(rgb)
                frame_count += 1

        actual = run_episode(simulator, actor, seed, on_frame=frame, minimum_shot_speed=minimum_shot_speed)
    if (not actual['frontal_zone_goal'] or actual['fell'] or actual['zone_goal'] != expected['zone_goal']
            or not math.isclose(actual['last_confirmed_kick_goalward_speed_m_s'],
                                expected['last_confirmed_kick_goalward_speed_m_s'], abs_tol=1.e-8)):
        raise ValueError(f'Replay differs from the locked result for seed {seed}')
    with imageio.get_reader(temp) as reader:
        assert reader.get_data(0).shape == (height, width, 3)
        assert reader.get_data(frame_count - 1).shape == (height, width, 3)
    temp.replace(video)
    write_json(media/f'{split}-{seed}-audit.json', actual)
    result = dict(path=str(video), seed=seed, split=split, sha256=sha256(video), frames=frame_count, fps=fps,
                speed_m_s=actual['last_confirmed_kick_goalward_speed_m_s'],
                heading_deg=actual['last_kick_heading_deg'])
    if minimum_shot_speed is None:
        result['zone_goal'] = actual['zone_goal']
    else:
        result['meets_fast_gate'] = actual['zone_goal']
    return result


def rank(m,ref):
    # Penalize lost entries, goals and instability before rewarding power and braking.
    deficit=(max(0,ref['zone_goals']-m['zone_goals'])*2+max(0,ref['zone_reached']-m['zone_reached'])
             +6*m['extended_falls']+4*m['falls'])
    quality=(m['stopped_goals']*2+m['fast_goals']+min(3,m['median_scoring_kick_goalward_speed_m_s'] or 0)
             +min(3,m['median_first_in_zone_speed_m_s'] or 0)
             -3*(m['final_planar_speed_m_s'] if m['final_planar_speed_m_s'] is not None else 2)
             -.04*(m['median_first_in_zone_heading_deg'] or 45))
    return (-deficit,quality,m['zone_goals'],m['zone_reached'])

def select():
    ref=evaluate(B,DEV)['metrics']
    choices=[]
    for folder in sorted(R.glob('round[12]')):
        cfg=json.loads((folder/'config.json').read_text())['power_stop_v3']
        log=[json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines()]
        assert log[-1]['update']==(600 if folder.name=='round1' else 900) and all(r['vision_assistance']==0 for r in log)
        assert cfg['base_sha256']==PIN and cfg['arguments']['envs']==1024
        for step in (range(100,601,100) if str(folder).endswith("round1") else range(700,901,100)):
            path=folder/f'ppo-{step:05}.pt'
            _,s=load_actor(path)
            assert s['step']==step and s['train_seed']==cfg['arguments']['seed']
            if step>600: assert s['restart_sha256']==cfg['restart_sha256']==sha256(R/'round1/ppo-00600.pt')
            data=evaluate(path,DEV)
            m=data['metrics']
            choices.append(dict(path=str(path),sha256=data['sha256'],metrics=m,rank=rank(m,ref)))
    winner=max(choices,key=lambda c:c['rank'])
    with (R/'selection.json').open('x') as f:
        json.dump(dict(development_seeds=list(range(DEV,DEV+20)),v2=ref,choices=choices,winner=winner),f,indent=2)
    BEST.parent.mkdir(exist_ok=True)
    with BEST.open('xb') as f: f.write(Path(winner['path']).read_bytes())
    (R/'training.jsonl').write_text(''.join((R/f/'training.jsonl').read_text() for f in ('round1','round2')))

def formal():
    selection=json.loads((R/'selection.json').read_text())
    assert sha256(BEST)==selection['winner']['sha256']
    results={}
    clips=[]
    MEDIA.mkdir(exist_ok=True,parents=True)
    for name,path in [('V2',B),('V3',BEST)]:
        total=[]
        for split,start in [('original',1890000),('held',1891000)]:
            d=evaluate(path,start)
            total.extend(d['rows'])
            results[name+' '+split]=d['metrics']
            if name=='V3':
                eligible=[(a,b) for a,b in d['rows'] if a['zone_goal'] and b['zone_goal'] and not b['fell']]
                eligible.sort(key=lambda pair:(pair[1]['stopped'],pair[0]['last_kick_goalward_speed_m_s']),reverse=True)
                if eligible:
                    first=eligible[0]
                    second=max(eligible,key=lambda pair:pair[0]['last_kick_goalward_speed_m_s'])
                    if second==first: second=min(eligible,key=lambda pair:(not pair[1]['stopped'],pair[1]['final_planar_speed_m_s']))
                    for a,b in [first]+([second] if second!=first else []):
                        clip=render(path,MEDIA,split,b,minimum_shot_speed=None)
                        assert b['end_s']-b['goal_s']>=1.5-1e-8
                        clip.update(stopped=b['stopped'],end_speed=b['final_planar_speed_m_s'],goal=b['goal_s'])
                        clips.append(clip)
        results[name+' total']=metrics(total)
    write_json(R/'benchmark.json',results)
    write_json(MEDIA/'manifest.json',clips)
    lines=['# Q1 原生闭环验收','',
           '|版本及组别|局数|入区|区内首脚|标准进球|跌倒 A|首脚误差 °|首脚 m/s|末脚 m/s|峰值 m/s|进球末脚 m/s|跌倒 B|射后跌倒|进球后末速 m/s|停稳进球|停稳率|达标耗时 s|',
           '|---|'+'---:|'*16]
    for k,m in results.items():
        fields=['episodes','zone_reached','kicked_in_zone','zone_goals','falls','median_first_in_zone_heading_deg',
        'median_first_kick_goalward_speed_m_s','median_last_kick_goalward_speed_m_s','peak',
        'median_scoring_kick_goalward_speed_m_s','extended_falls','post_falls','final_planar_speed_m_s',
        'stopped_goals','stopped_rate','stop_time_s']
        def fmt(v): return '—' if v is None else f'{v:.3f}' if isinstance(v,float) else str(v)
        lines.append('|'+k+'|'+'|'.join(fmt(m[f]) for f in fields)+'|')
    lines+=['','模式 A 沿用 V2 进球后 0.42 秒判定。首末脚和峰值统计触球起点 x ≥ 5 m 的确认脚触球，角度取区内首脚。速度与误差除峰值外均为中位数。总计按逐局数据重算。',
        '模式 B 对进球继续闭环运行 1.5 秒。无进球时取首次合格离脚后 2 秒的状态，提前出界或跌倒计未停稳。射后跌倒从首次合格离脚起计。',
        '进球后末速和停稳率针对 A 标准进球，跌倒计失败，末速只统计完整窗口。末尾连续 20 帧满足直立、高度、平移、偏航和关节速度五项阈值才计停稳。耗时从首次合格离脚至首次连续达标，仅统计最终停稳局。',
        '开发集固定 1892000–1892019，先按入区和进球缺口及跌倒扣分，再比较停稳、球速和朝向。正式集未参与调参。','',f'V3 SHA-256 `{sha256(BEST)}`']
    (R/'benchmark_v2_vs_v3.md').write_text('\n'.join(lines)+'\n')
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    canvas=Image.new('RGB',(1440,166*max(1,len(clips))),'#12202c')
    for i,c in enumerate(clips):
        with imageio.get_reader(c['path']) as reader:
            for j,t in enumerate([0,c['goal']-.9,c['goal'],c['goal']+.5,c['goal']+1,c['goal']+1.5]):
                img=reader.get_data(min(round(t*25),c['frames']-1))
                canvas.paste(Image.fromarray(img).resize((240,136)),(240*j,166*i+30))
        ImageDraw.Draw(canvas).text((8,166*i+8),f"{c['split']} {c['seed']}   shot {c['speed_m_s']:.3f} m/s   final {c['end_speed']:.3f} m/s   stopped {c['stopped']}",fill='white')
    canvas.save(MEDIA/'replay-qa.png')
    write_json(R/'compliance.json',dict(base_sha256=sha256(B),best_sha256=sha256(BEST),
        actor='RouteStudent',history=[50,79],actions=22,vision_assistance=0,camera_degrees=25,
        native_driver='StudentControl',formal_seeds=[1890000,1891000],episodes_per_split=20,
        protected_count=len((R/'protected-after.txt').read_text().splitlines()),
        pytest=(R/'pytest-final.txt').read_text().strip().splitlines()[-1],clips=clips,
        scripts={p.name:sha256(p) for p in [Path(__file__),R/'train_vision_student_zone_gpu_v3.py',R/'continue_v3.py']}))

if __name__=='__main__':
    if sys.argv[1]=='formal':
        if not (R/'selection.json').exists(): select()
        formal()
    else: development(sys.argv[1])
