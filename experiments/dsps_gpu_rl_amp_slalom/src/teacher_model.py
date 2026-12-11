"""Asymmetric Actor-Critic + AMP Discriminator + Running Normalizer for Stage 1 Teacher."""
from __future__ import annotations

import torch
import torch.nn as nn


class RunningNormalizer(nn.Module):
    """Welford running mean/std normalizer stored in state_dict for exact checkpoint portability."""

    def __init__(self, dim: int, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))
        self.clip = float(clip)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        b_cnt = float(x.shape[0])
        if b_cnt < 1.0:
            return
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        cnt = float(self.count.item())
        tot = cnt + b_cnt
        delta = b_mean - self.mean
        self.mean.add_(delta * (b_cnt / tot))
        m_a = self.var * cnt
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta * delta) * (cnt * b_cnt / tot)
        self.var.copy_((m2 / tot).clamp_min(1e-6))
        self.count.fill_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-4), -self.clip, self.clip)


class TeacherActorCritic(nn.Module):
    """Phase-free Asymmetric Actor-Critic with dual value heads (Task + AMP)."""

    def __init__(self, actor_dim: int, critic_dim: int, act_dim: int = 22, init_logstd: float = -0.7):
        super().__init__()
        self.actor_norm = RunningNormalizer(actor_dim)
        self.critic_norm = RunningNormalizer(critic_dim)

        self.actor = nn.Sequential(
            nn.Linear(actor_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
            nn.Linear(256, act_dim),
        )
        # Dual critics: [task_value, amp_value]
        self.critic_task = nn.Sequential(
            nn.Linear(critic_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.critic_amp = nn.Sequential(
            nn.Linear(critic_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 1),
        )
        self.logstd = nn.Parameter(torch.full((act_dim,), float(init_logstd)))

        # Orthogonal init (small final actor weights -> smooth standing at iteration 0!)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic_task[-1].weight, gain=1.0)
        nn.init.orthogonal_(self.critic_amp[-1].weight, gain=1.0)

    def act_mean(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.actor_norm(actor_obs))

    def act(self, actor_obs: torch.Tensor):
        mean = self.act_mean(actor_obs)
        std = torch.exp(self.logstd.clamp(-2.3, 0.3)).expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def values(self, critic_obs: torch.Tensor):
        c = self.critic_norm(critic_obs)
        return self.critic_task(c).squeeze(-1), self.critic_amp(c).squeeze(-1)


class AMPDiscriminator(nn.Module):
    """Least-squares AMP style discriminator with gradient penalty on (s_t, s_{t+1})."""

    def __init__(self, amp_trans_dim: int):
        super().__init__()
        self.norm = RunningNormalizer(amp_trans_dim)
        self.net = nn.Sequential(
            nn.Linear(amp_trans_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x))

    @torch.no_grad()
    def predict_reward(self, x: torch.Tensor) -> torch.Tensor:
        # LSGAN style reward in [0, 1] (Peng et al. AMP)
        d = self.forward(x).squeeze(-1)
        return torch.clamp(1.0 - 0.25 * (d - 1.0) ** 2, min=0.0, max=1.0)
