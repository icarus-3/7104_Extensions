"""Timed neutral-to-policy startup; uses only policy observations and history."""
import math
import torch


class StartupBlend(torch.nn.Module):
    def __init__(self,policy,hold_seconds=.5,ramp_seconds=.4,control_dt=.02):
        super().__init__()
        if not all(math.isfinite(x) and x>=0 for x in (hold_seconds,ramp_seconds)):
            raise ValueError('Startup durations must be finite and nonnegative')
        if not math.isfinite(control_dt) or control_dt<=0: raise ValueError('Invalid control timestep')
        self.policy=policy
        self.hold_seconds,self.ramp_seconds,self.control_dt=hold_seconds,ramp_seconds,control_dt
        self.steps=0

    def forward(self,observations,history):
        elapsed=self.steps*self.control_dt
        scale=min(1.,max(0.,(elapsed-self.hold_seconds)/self.ramp_seconds)) if self.ramp_seconds else float(elapsed>=self.hold_seconds)
        self.steps+=1
        return self.policy(observations,history)*scale
