"""Orchestration environment: multi-agent task graphs with event sourcing,
action masking, rollback checkpoints, and curriculum difficulty tiers.

The environment simulates a task decomposed into subtasks executed by agents.
The orchestrator (the learning system) decides which agent runs next, whether
to verify, rollback, or terminate. Episodes are logged as immutable JSONL event
streams so every run can be replayed, re-scored, or branched counterfactually.
"""
import json
import os
import time
import uuid
import numpy as np

# High-level actions (strategy level)
ACT_DELEGATE = 0      # run next pending subtask with best-fit agent
ACT_PARALLEL = 1      # run two independent pending subtasks (if available)
ACT_VERIFY = 2        # verify completed work before proceeding
ACT_ROLLBACK = 3      # revert to last checkpoint, discarding failed branch
ACT_REPLAN = 4        # replan: reshuffle remaining subtask order
ACT_TERMINATE = 5     # end episode and submit
N_HIGH_ACTIONS = 6

# Low-level: agent selection index (3 agent types)
N_AGENTS = 3

AGENT_TYPES = {
    0: {'name': 'coder',   'cost': 2.0, 'skill': {'code': 0.9, 'search': 0.4, 'review': 0.5}},
    1: {'name': 'searcher','cost': 1.0, 'skill': {'code': 0.3, 'search': 0.9, 'review': 0.4}},
    2: {'name': 'reviewer','cost': 1.5, 'skill': {'code': 0.5, 'search': 0.4, 'review': 0.9}},
}

SUBTASK_KINDS = ['code', 'search', 'review']


class Episode:
    def __init__(self, difficulty, rng):
        """difficulty tier: 1 = single chain, 2 = chain+branches,
        3 = with failures, 4 = long horizon with tight budget."""
        self.id = uuid.uuid4().hex[:12]
        self.difficulty = difficulty
        self.rng = rng
        n_subtasks = {1: 3, 2: 5, 3: 6, 4: 8}[difficulty]
        self.subtasks = []
        for i in range(n_subtasks):
            kind = SUBTASK_KINDS[rng.integers(0, len(SUBTASK_KINDS))]
            # dependency: each subtask may depend on one earlier subtask
            dep = int(rng.integers(0, i)) if i > 0 and rng.random() < 0.5 else -1
            self.subtasks.append({
                'id': i, 'kind': kind, 'dep': dep,
                'status': 'pending',   # pending|running|done|failed
                'agent': -1, 'attempts': 0,
            })
        self.budget = {1: 30.0, 2: 45.0, 3: 50.0, 4: 60.0}[difficulty]
        self.spent = 0.0
        self.step_count = 0
        self.max_steps = 40
        self.checkpoints = []  # snapshots for rollback
        self.events = []
        self.done = False
        self.success = False
        self._log('episode_start', difficulty=difficulty, n_subtasks=n_subtasks, budget=self.budget)

    def _log(self, kind, **fields):
        self.events.append({'t': time.time(), 'step': self.step_count, 'event': kind, **fields})

    def snapshot(self):
        return {
            'subtasks': [dict(s) for s in self.subtasks],
            'spent': self.spent,
        }

    def restore(self, snap):
        self.subtasks = [dict(s) for s in snap['subtasks']]
        self.spent = snap['spent']

    def ready_subtasks(self):
        done_ids = {s['id'] for s in self.subtasks if s['status'] == 'done'}
        return [s for s in self.subtasks if s['status'] == 'pending'
                and (s['dep'] == -1 or s['dep'] in done_ids)]

    def obs(self):
        """Feature vector encoding the full orchestration state."""
        feats = []
        for s in self.subtasks:
            kind_oh = [1.0 if s['kind'] == k else 0.0 for k in SUBTASK_KINDS]
            status_oh = [1.0 if s['status'] == st else 0.0 for st in ['pending', 'running', 'done', 'failed']]
            feats += kind_oh + status_oh + [s['attempts'] / 3.0, 1.0 if s['dep'] != -1 else 0.0]
        # pad to max 8 subtasks
        per = 3 + 4 + 2
        feats += [0.0] * (per * (8 - len(self.subtasks)))
        feats += [self.spent / self.budget, len(self.ready_subtasks()) / 4.0,
                  sum(1 for s in self.subtasks if s['status'] == 'done') / 8.0,
                  1.0 if self.checkpoints else 0.0, self.difficulty / 4.0]
        return np.array(feats, dtype=np.float32)

    def action_mask(self):
        """Which high-level actions are legal right now."""
        ready = self.ready_subtasks()
        any_done_or_failed = any(s['status'] in ('done', 'failed') for s in self.subtasks)
        mask = np.zeros(N_HIGH_ACTIONS, dtype=np.float32)
        mask[ACT_DELEGATE] = 1.0 if ready else 0.0
        mask[ACT_PARALLEL] = 1.0 if len(ready) >= 2 else 0.0
        mask[ACT_VERIFY] = 1.0 if any_done_or_failed else 0.0
        mask[ACT_ROLLBACK] = 1.0 if self.checkpoints else 0.0
        mask[ACT_REPLAN] = 1.0 if ready else 0.0
        mask[ACT_TERMINATE] = 1.0
        return mask

    def _execute(self, subtask, agent_id):
        agent = AGENT_TYPES[agent_id]
        self.spent += agent['cost']
        p = agent['skill'][subtask['kind']]
        # verification quality matters: a verifier-aware run reduces hidden failure
        success = self.rng.random() < p
        subtask['attempts'] += 1
        subtask['agent'] = agent_id
        latent_flaw = False
        if success:
            # difficulty 3+: some "successes" are latently flawed (need verification)
            if self.difficulty >= 3 and self.rng.random() < 0.3 and subtask['kind'] == 'code':
                latent_flaw = True
                subtask['flawed'] = True
            subtask['status'] = 'done'
        else:
            subtask['status'] = 'pending' if subtask['attempts'] < 3 else 'failed'
        return success, latent_flaw

    def step(self, high_action, agent_id):
        assert not self.done
        self.step_count += 1
        reward = -0.5  # time penalty per step
        info = {'executed': high_action}
        ready = self.ready_subtasks()

        if high_action == ACT_DELEGATE and ready:
            st = ready[0]
            if not self.checkpoints or self.step_count % 3 == 0:
                self.checkpoints.append(self.snapshot())
                self._log('checkpoint', depth=len(self.checkpoints))
            ok, flawed = self._execute(st, agent_id)
            self._log('delegate', subtask=st['id'], agent=agent_id, success=ok, latent_flaw=flawed)
            reward += 1.0 if ok else -1.0
        elif high_action == ACT_PARALLEL and len(ready) >= 2:
            cost_before = self.spent
            for st in ready[:2]:
                ok, flawed = self._execute(st, agent_id)
                reward += 1.0 if ok else -1.0
            self.spent = cost_before + (self.spent - cost_before) * 0.7  # parallel discount
            self._log('parallel', subtasks=[s['id'] for s in ready[:2]])
        elif high_action == ACT_VERIFY:
            flawed = [s for s in self.subtasks if s.get('flawed')]
            self.spent += 1.0
            if flawed:
                for s in flawed:
                    s['flawed'] = False
                    s['status'] = 'pending'
                    s['attempts'] = 0
                reward += 1.5  # catching latent flaws is valuable
                self._log('verify_caught', count=len(flawed))
            else:
                reward -= 0.3  # wasted verification
                self._log('verify_clean')
        elif high_action == ACT_ROLLBACK and self.checkpoints:
            snap = self.checkpoints.pop()
            self.restore(snap)
            reward -= 0.5
            self._log('rollback', depth=len(self.checkpoints))
        elif high_action == ACT_REPLAN and ready:
            # reshuffle: move depended-upon ready tasks first (simple replan effect)
            reward -= 0.2
            self._log('replan')
        elif high_action == ACT_TERMINATE:
            self.done = True
            self._log('terminate')

        # terminal evaluation
        all_done = all(s['status'] == 'done' for s in self.subtasks)
        any_failed = any(s['status'] == 'failed' for s in self.subtasks)
        if high_action == ACT_TERMINATE or self.step_count >= self.max_steps or self.spent >= self.budget:
            self.done = True
            flawed_left = any(s.get('flawed') for s in self.subtasks)
            if all_done and not flawed_left and self.spent <= self.budget:
                self.success = True
                reward += 10.0 + max(0.0, (self.budget - self.spent) * 0.1)
            elif all_done and flawed_left:
                reward -= 5.0  # shipped latent flaws
                self._log('shipped_flaws')
            else:
                # partial credit for completed work; quitting with nothing done is worst
                done_frac = sum(1 for s in self.subtasks if s['status'] == 'done') / len(self.subtasks)
                reward += -3.0 + 4.0 * done_frac - (2.0 if high_action == ACT_TERMINATE and done_frac == 0 else 0.0)
            self._log('episode_end', success=self.success, spent=self.spent,
                      steps=self.step_count, reward_tail=reward)
        return reward, self.done, info

    def write_jsonl(self, path):
        with open(path, 'a') as f:
            for ev in self.events:
                ev2 = dict(ev)
                ev2['episode_id'] = self.id
                f.write(json.dumps(ev2) + '\n')


def make_episode(difficulty, seed=None):
    rng = np.random.default_rng(seed)
    return Episode(difficulty, rng)
