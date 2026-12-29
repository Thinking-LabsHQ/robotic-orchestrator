"""Orchestrator training: imitation warmup then PPO with curriculum.

O1: behavior cloning on expert episodes -> measure action agreement on held-out.
O2: PPO fine-tuning -> measure success/cost vs imitation-only and heuristic baseline.
"""
import json
import sys
import time

import numpy as np
import torch

from .env import make_episode, N_HIGH_ACTIONS, N_AGENTS, ACT_TERMINATE
from .model import OrchestratorNet, masked_categorical
from .expert import expert_action, evaluate_heuristic

DEV = torch.device('cpu')


def rollout_episode(net, difficulty, rng, greedy=False, record_for_imitation=False):
    ep = make_episode(difficulty, seed=int(rng.integers(1e9)))
    h = net.initial_state(1)
    traj = []
    while not ep.done and ep.step_count < ep.max_steps:
        obs = torch.tensor(ep.obs(), dtype=torch.float32, device=DEV).unsqueeze(0)
        mask = torch.tensor(ep.action_mask(), dtype=torch.float32, device=DEV).unsqueeze(0)
        if record_for_imitation:
            high, low = expert_action(ep)
            ep.step(high, low)
            traj.append({'obs': obs.squeeze(0), 'mask': mask.squeeze(0),
                         'expert_high': high, 'expert_low': low})
        else:
            with torch.no_grad():
                out = net(obs, h)
                h = out['h']
                dist_h = masked_categorical(out['high_logits'], mask)
                dist_l = torch.distributions.Categorical(logits=out['low_logits'])
                if greedy:
                    high = int(dist_h.logits.argmax(-1).item())
                    low = int(dist_l.logits.argmax(-1).item())
                else:
                    high = int(dist_h.sample().item())
                    low = int(dist_l.sample().item())
                logp = dist_h.log_prob(torch.tensor(high)) + dist_l.log_prob(torch.tensor(low))
                val = float(out['value'].item())
            reward, done, _ = ep.step(high, low)
            traj.append({'obs': obs.squeeze(0), 'mask': mask.squeeze(0),
                         'high': high, 'low': low, 'logp': float(logp.item()), 'value': val,
                         'reward': reward, 'done': done})
    return ep, traj


def imitation_warmup(net, epochs=60, episodes_per_epoch=16, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for epoch in range(epochs):
        batch = []
        for _ in range(episodes_per_epoch):
            diff = int(rng.integers(1, 5))
            _, traj = rollout_episode(net, diff, rng, record_for_imitation=True)
            batch += traj
        if not batch:
            continue
        obs = torch.stack([t['obs'] for t in batch]).to(DEV)
        masks = torch.stack([t['mask'] for t in batch]).to(DEV)
        target_h = torch.tensor([t['expert_high'] for t in batch], device=DEV)
        target_l = torch.tensor([t['expert_low'] for t in batch], device=DEV)
        # teacher forcing with fresh GRU state per sample (approximation: batch mean)
        h0 = net.initial_state(obs.shape[0])
        out = net(obs, h0)
        dist_h = masked_categorical(out['high_logits'], masks)
        dist_l = torch.distributions.Categorical(logits=out['low_logits'])
        loss = -(dist_h.log_prob(target_h).mean() + dist_l.log_prob(target_l).mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net


def evaluate_imitation_agreement(net, n_episodes=24, seed=999):
    rng = np.random.default_rng(seed)
    agree_h, total = 0, 0
    for _ in range(n_episodes):
        diff = int(rng.integers(1, 5))
        ep = make_episode(diff, seed=int(rng.integers(1e9)))
        h = net.initial_state(1)
        while not ep.done and ep.step_count < ep.max_steps:
            obs = torch.tensor(ep.obs(), dtype=torch.float32).unsqueeze(0)
            mask = torch.tensor(ep.action_mask(), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                out = net(obs, h)
                h = out['h']
                pred = int(masked_categorical(out['high_logits'], mask).logits.argmax(-1).item())
            high, low = expert_action(ep)
            agree_h += int(pred == high)
            total += 1
            ep.step(high, low)
    return agree_h / max(total, 1)


def evaluate_policy_success(net, difficulty, n_episodes=24, seed=1234):
    rng = np.random.default_rng(seed)
    succ, cost = [], []
    for _ in range(n_episodes):
        ep, _ = rollout_episode(net, difficulty, rng, greedy=True)
        succ.append(float(ep.success))
        cost.append(ep.spent)
    return {'difficulty': difficulty, 'success': sum(succ) / len(succ), 'avg_cost': sum(cost) / len(cost)}


def ppo_train(net, epochs=80, episodes_per_epoch=16, seed=1, lr=1e-3,
              curriculum=True, log_path='/tmp/orch_ppo_log.json'):
    """Proper PPO: per-step env rewards, GAE, full-trajectory backprop through
    the GRU, minibatch reuse with clipping."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    tier = 1
    tier_hist = []
    log = []
    gamma, lam, clip = 0.97, 0.92, 0.2
    for epoch in range(epochs):
        episodes = []
        succs = []
        for _ in range(episodes_per_epoch):
            diff = tier if curriculum else 4
            if curriculum and rng.random() < 0.3:
                diff = max(1, tier - 1)
            ep, traj = rollout_episode(net, diff, rng, greedy=False)
            if len(traj) < 1:
                continue
            rewards = [t['reward'] for t in traj]
            vals = [t['value'] for t in traj] + [0.0]
            adv = []
            gae = 0.0
            for i in reversed(range(len(traj))):
                delta = rewards[i] + gamma * vals[i + 1] * (0.0 if traj[i]['done'] else 1.0) - vals[i]
                gae = delta + gamma * lam * gae
                adv.insert(0, gae)
            ret = [a + v for a, v in zip(adv, vals[:-1])]
            episodes.append({'traj': traj, 'adv': adv, 'ret': ret})
            succs.append(float(ep.success))
        if not episodes:
            continue
        mean_succ = sum(succs) / len(succs)
        if curriculum:
            tier_hist.append(mean_succ)
            if len(tier_hist) >= 4 and np.mean(tier_hist[-4:]) > 0.8 and tier < 4:
                tier += 1
                tier_hist = []
        # normalize advantages across the batch
        all_adv = [a for e in episodes for a in e['adv']]
        amean, astd = float(np.mean(all_adv)), float(np.std(all_adv) + 1e-8)
        for _ in range(3):  # reuse epochs
            for e in episodes:
                traj = e['traj']
                h = net.initial_state(1)
                logps, vals_pred, ents = [], [], []
                for t in traj:
                    obs = t['obs'].unsqueeze(0).to(DEV)
                    mask = t['mask'].unsqueeze(0).to(DEV)
                    out = net(obs, h)
                    h = out['h']
                    dist_h = masked_categorical(out['high_logits'], mask)
                    dist_l = torch.distributions.Categorical(logits=out['low_logits'])
                    lp = dist_h.log_prob(torch.tensor(t['high'])) + dist_l.log_prob(torch.tensor(t['low']))
                    logps.append(lp)
                    vals_pred.append(out['value'])
                    ents.append(dist_h.entropy() + dist_l.entropy())
                loss = 0.0
                for i, t in enumerate(traj):
                    adv_t = torch.tensor((e['adv'][i] - amean) / astd, dtype=torch.float32)
                    ratio = torch.exp(logps[i] - torch.tensor(t['logp']))
                    surr = torch.min(ratio * adv_t, torch.clamp(ratio, 1 - clip, 1 + clip) * adv_t)
                    ret_t = torch.tensor(float(e['ret'][i]))
                    loss = loss - surr + 0.5 * (vals_pred[i] - ret_t) ** 2 - 0.03 * ents[i]
                loss = loss / len(traj)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        log.append({'epoch': epoch, 'tier': tier, 'mean_success': mean_succ})
        if epoch % 10 == 0:
            print(f'epoch {epoch} tier {tier} success {mean_succ:.2f}', flush=True)
        with open(log_path, 'w') as f:
            json.dump(log, f)
    return log


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    torch.manual_seed(0)
    net = OrchestratorNet()
    t0 = time.time()
    print('== heuristic baseline ==')
    for d in [1, 2, 3, 4]:
        print('heuristic', evaluate_heuristic(d, n_episodes=30, seed=42 + d))
    if mode in ('imitate', 'all'):
        print('== imitation warmup ==')
        imitation_warmup(net, epochs=60, episodes_per_epoch=12)
        agreement = evaluate_imitation_agreement(net)
        print(f'O1 imitation agreement on held-out expert decisions: {agreement:.3f}')
        print('== imitation-only policy success (greedy) ==')
        for d in [1, 2, 3, 4]:
            print('imitated', evaluate_policy_success(net, d, n_episodes=24, seed=100 + d))
    if mode in ('ppo', 'all'):
        print('== PPO fine-tuning ==')
        ppo_train(net, epochs=80, episodes_per_epoch=12)
        torch.save(net.state_dict(), '/tmp/orchestrator_net.pt')
        print('== PPO policy success (greedy) ==')
        results = []
        for d in [1, 2, 3, 4]:
            r = evaluate_policy_success(net, d, n_episodes=24, seed=200 + d)
            results.append(r)
            print('ppo', r)
        print(f'total time {time.time() - t0:.1f}s')
        with open('/tmp/orch_results.json', 'w') as f:
            json.dump({'ppo': results}, f)


if __name__ == '__main__':
    main()
