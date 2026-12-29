import os
"""O4: counterfactual planning with the world model.

At each step, evaluate the top-k candidate high-level actions by imagined
one-step outcomes (predicted reward + value of predicted next state), and pick
the best imagined instead of the raw policy choice. Measure: success rate and
cost vs the policy-only baseline on held-out episodes.

This is the mechanism that should make the orchestrator cheaper: the PPO
policy is conservative (verifies too much, spends budget); counterfactual
evaluation can skip actions whose imagined outcome is worthless.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.expanduser('~/repos/visitor/robotic/orchestrator'))
from .env import make_episode
from .model import OrchestratorNet
from .worldmodel import WorldModel

DEV = torch.device('cpu')


def rollout_counterfactual(net, wm, difficulty, rng, k_candidates=3, greedy=True):
    ep = make_episode(difficulty, seed=int(rng.integers(1e9)))
    h = net.initial_state(1)
    while not ep.done and ep.step_count < ep.max_steps:
        obs = torch.tensor(ep.obs(), dtype=torch.float32, device=DEV).unsqueeze(0)
        mask = torch.tensor(ep.action_mask(), dtype=torch.float32, device=DEV).unsqueeze(0)
        with torch.no_grad():
            out = net(obs, h)
            logits = out['high_logits'].clone()
            logits[mask == 0] = -1e9
            # top-k candidate high actions by policy prior
            topk = torch.topk(logits.squeeze(0), min(k_candidates, int(mask.sum().item())))
            best_score, best_high = None, int(topk.indices[0].item())
            for cand in topk.indices.tolist():
                # imagine each candidate with the policy's preferred low action
                low = int(out['low_logits'].argmax(-1).item())
                res = wm(obs, torch.tensor([cand], device=DEV), torch.tensor([low], device=DEV))
                imagined_rew = float(res['reward'].item())
                # value of imagined next state under the policy's value head
                nobs = res['next_obs']
                nout = net(nobs, h)
                future_val = float(nout['value'].item()) if 'value' in nout else 0.0
                policy_prior = float(logits.squeeze(0)[cand].item())
                score = imagined_rew + 0.5 * future_val + 0.1 * policy_prior
                if best_score is None or score > best_score:
                    best_score, best_high = score, cand
            high = best_high
            low = int(out['low_logits'].argmax(-1).item())
            h = out['h']
        ep.step(high, low)
    return ep.success, ep.spent


def rollout_policy_only(net, difficulty, rng):
    ep = make_episode(difficulty, seed=int(rng.integers(1e9)))
    h = net.initial_state(1)
    while not ep.done and ep.step_count < ep.max_steps:
        obs = torch.tensor(ep.obs(), dtype=torch.float32, device=DEV).unsqueeze(0)
        mask = torch.tensor(ep.action_mask(), dtype=torch.float32, device=DEV).unsqueeze(0)
        with torch.no_grad():
            out = net(obs, h)
            h = out['h']
            logits = out['high_logits'].clone()
            logits[mask == 0] = -1e9
            high = int(logits.argmax(-1).item())
            low = int(out['low_logits'].argmax(-1).item())
        ep.step(high, low)
    return ep.success, ep.spent


def main(n_episodes=30, seed=77):
    net = OrchestratorNet()
    net.load_state_dict(torch.load('/tmp/orchestrator_net.pt', map_location=DEV))
    net.eval()
    wm = WorldModel()
    wm.load_state_dict(torch.load('/tmp/world_model.pt', map_location=DEV))
    wm.eval()
    print('difficulty | policy-only succ/cost | counterfactual succ/cost')
    for difficulty in (2, 3, 4):
        rng = np.random.default_rng(seed)
        p_succ, p_cost, c_succ, c_cost = [], [], [], []
        seeds = [int(rng.integers(1e9)) for _ in range(n_episodes)]
        for s in seeds:
            r1 = np.random.default_rng(s)
            succ, cost = rollout_policy_only(net, difficulty, r1)
            p_succ.append(succ)
            p_cost.append(cost)
            r2 = np.random.default_rng(s)
            succ2, cost2 = rollout_counterfactual(net, wm, difficulty, r2)
            c_succ.append(succ2)
            c_cost.append(cost2)
        print(f'  tier {difficulty}: {np.mean(p_succ):.0%}/{np.mean(p_cost):.1f} | '
              f'{np.mean(c_succ):.0%}/{np.mean(c_cost):.1f}')


if __name__ == '__main__':
    main()
