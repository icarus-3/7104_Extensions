"""Measure shooting outcomes at a grid of actual positions; no xG claims."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
import torch
from q1_demo.config import CHECKPOINT
from q1_demo.session import write_json
from q1_demo.startup import StartupBlend
from .environment import MatchEnv
from .rules import profile_document
from expert.policy import ActorCritic


def wilson(wins,n):
    z=1.96;p=wins/n
    center=p+z*z/(2*n);spread=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(center-spread)/(1+z*z/n),(center+spread)/(1+z*z/n)]


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--trials',type=int,default=5);cli.add_argument('--seconds',type=float,default=30.)
    args=cli.parse_args();args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    if args.trials<1:raise ValueError('Positive trials required')
    rows=[];cells=[];expert=None
    for cell,(x,y) in enumerate((x,y) for x in (-3.,0.,3.,5.) for y in (-2.5,0.,2.5)):
        wins=0
        for trial in range(args.trials):
            seed=1030021+cell*100+trial;torch.manual_seed(seed)
            env=MatchEnv(seed,'uniform',args.seconds);p=env.player
            direction=np.array([7.-x,-y]);direction/=np.linalg.norm(direction)
            robot=np.array([x,y])-1.8*direction
            yaw=math.atan2(direction[1],direction[0])+np.random.default_rng(seed).uniform(-.15,.15)
            layout=dict(robot_xy=robot.tolist(),ball_xy=[x,y],yaw=yaw,cohort='shot_calibration')
            obs=env.reset(seed,layout=layout);hist=np.repeat(obs[None],50,0)
            if expert is None:
                expert=ActorCritic(p.cfg);expert.load_state_dict(torch.load(CHECKPOINT,map_location='cpu',weights_only=True)['model']);expert.eval()
            policy=StartupBlend(expert,.5,.4)
            cause=None
            while not cause:
                with torch.inference_mode():action=policy(torch.from_numpy(obs[None]),torch.from_numpy(hist[None]))[0].numpy()
                obs,cause=env.step(action);hist=np.concatenate((obs[None],hist[:-1]),0)
            won=env.referee.event=='goal';wins+=won
            rows.append(dict(cell=cell,ball_xy=[x,y],seed=seed,layout=layout,legal_goal=won,termination=cause))
        cells.append(dict(ball_xy=[x,y],trials=args.trials,legal_goals=wins,
                          observed_rate=wins/args.trials,wilson95=wilson(wins,args.trials)))
        report=dict(rule_profile=profile_document(),checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
            seconds=args.seconds,cells=cells,episodes=rows,
            conditions='Static robot 1.8m behind ball facing goal +/-0.15rad, neutral hold .5s ramp .4s; no goalkeeper',
            limitations='Small-sample, initial-state-specific rates, not validated probabilities after dribbling; must validate transfers separately')
        write_json(args.output/'shooting-atlas.json',report)
        print(x,y,wins,'/',args.trials,flush=True)


if __name__=='__main__':main()
