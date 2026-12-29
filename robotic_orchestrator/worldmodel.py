import os
"""O3: world model for the orchestrator - predicts action outcomes, enabling
counterfactual reasoning and cost-aware planning.

The world model observes (obs, action) -> next_obs and reward/outcome. With it
the policy can evaluate candidate actions BEFORE committing: counterfactual
rollouts in imagination instead of expensive real steps.

Validation O3: one-step prediction accuracy on held-out transitions, then
counterfactual planning gain: success/cost with model-based action selection
vs policy-only.
"""
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.expanduser('~/repos/visitor/robotic/orchestrator'))
from .env import make_episode
from .model import OrchestratorNet

DEV = torch.device('cpu')
OBS_DIM = 8 * 9 + 5
N_HIGH = 6
N_LOW = 3


class WorldModel(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_high=N_HIGH, n_low=N_LOW, hidden=192):
        super().__init__()
        self.inp = nn.Linear(obs_dim + n_high + n_low, hidden)
        self.core = nn.GRUCell(hidden, hidden)
        self.obs_head = nn.Linear(hidden, obs_dim)
        self.rew_head = nn.Linear(hidden, 1)
        self.done_head = nn.Linear(hidden, 1)

    def forward(self, obs, high, low, h=None):
        batch = obs.shape[0]
        oh = torch.zeros(batch, N_HIGH, device=obs.device)
        oh.scatter_(1, high.long().unsqueeze(1), 1.0)
        ol = torch.zeros(batch, N_LOW, device=obs.device)
        ol.scatter_(1, low.long().unsqueeze(1), 1.0)
        x = torch.relu(self.inp(torch.cat([obs, oh, ol], dim=1)))
        if h is None:
            h = torch.zeros_like(x)
        h = self.core(x, h)
        return {'next_obs': self.obs_head(h), 'reward': self.rew_head(h),
                'done': self.done_head(h), 'h': h}


def collect_transitions(net, n_episodes=120, seed=0):
    rng = np.random.default_rng(seed)
    data = []
    for difficulty in (1, 2, 3, 4):
        for _ in range(n_episodes // 4):
            ep = make_episode(difficulty, seed=int(rng.integers(1e9)))
            h = net.initial_state(1)
            while not ep.done and ep.step_count < ep.max_steps:
                obs = np.array(ep.obs(), dtype=np.float32)
                with torch.no_grad():
                    ot = torch.tensor(obs, device=DEV).unsqueeze(0)
                    out = net(ot, h)
                    h = out['h']
                    high = int(out['high_logits'].argmax(-1).item())
                    low = int(out['low_logits'].argmax(-1).item())
                budget_before = ep.budget
                ep.step(high, low)
                nxt = np.array(ep.obs(), dtype=np.float32)
                rew = float(budget_before - ep.budget) * -0.01 + (10.0 if ep.done and ep.success else 0.0)
                data.append({'obs': obs, 'high': high, 'low': low, 'next_obs': nxt,
                             'reward': rew, 'done': float(ep.done)})
    return data


def train_world_model(data, epochs=30, lr=3e-3):
    wm = WorldModel()
    opt = torch.optim.AdamW(wm.parameters(), lr=lr)
    lossf = nn.MSELoss()
    n = len(data)
    idx = np.arange(n)
    rng = np.random.default_rng(0)
    split = int(n * 0.9)
    rng.shuffle(idx)
    train_idx, test_idx = idx[:split], idx[split:]

    def batch(ix):
        obs = torch.tensor(np.stack([data[i]['obs'] for i in ix]), device=DEV)
        high = torch.tensor([data[i]['high'] for i in ix], device=DEV)
        low = torch.tensor([data[i]['low'] for i in ix], device=DEV)
        nxt = torch.tensor(np.stack([data[i]['next_obs'] for i in ix]), device=DEV)
        rew = torch.tensor([data[i]['reward'] for i in ix], device=DEV)
        done = torch.tensor([data[i]['done'] for i in ix], device=DEV)
        return obs, high, low, nxt, rew, done

    for ep in range(epochs):
        rng.shuffle(train_idx)
        for start in range(0, len(train_idx), 64):
            ix = train_idx[start:start + 64]
            obs, high, low, nxt, rew, done = batch(ix)
            out = wm(obs, high, low)
            loss = lossf(out['next_obs'], nxt) + lossf(out['reward'].squeeze(-1), rew) + lossf(out['done'].squeeze(-1), done)
            opt.zero_grad()
            loss.backward()
            opt.step()
    # held-out evaluation
    obs, high, low, nxt, rew, done = batch(test_idx)
    with torch.no_grad():
        out = wm(obs, high, low)
        obs_err = float((out['next_obs'] - nxt).abs().mean())
        rew_err = float((out['reward'].squeeze(-1) - rew).abs().mean())
        done_acc = float(((out['done'].squeeze(-1) > 0.5).float() == done).float().mean())
    print(f'O3 world model held-out: obs_mae={obs_err:.4f} rew_mae={rew_err:.4f} done_acc={done_acc:.3f}')
    return wm, {'obs_mae': obs_err, 'rew_mae': rew_err, 'done_acc': done_acc}


if __name__ == '__main__':
    net = OrchestratorNet()
    net.load_state_dict(torch.load('/tmp/orchestrator_net.pt', map_location=DEV))
    net.eval()
    print('collecting transitions...', flush=True)
    data = collect_transitions(net)
    print('transitions:', len(data), flush=True)
    torch.save(data, '/tmp/orchestrator_transitions.pt')
    wm, metrics = train_world_model(data)
    torch.save(wm.state_dict(), '/tmp/world_model.pt')
    print('world model saved')
