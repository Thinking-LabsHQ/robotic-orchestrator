import os
"""Generate the orchestration distillation dataset: episodes from the trained
PPO policy, serialized as text (state -> decision) pairs.

This is the training corpus that will consolidate orchestration capability
INTO the model's weights once the training infrastructure (T-series) is ready.
Until then the orchestrator net is the oracle that generates the data.

Format per record (JSONL):
  state_text: natural language serialization of the task graph state
  decision_text: what the trained policy decided, in words
  outcome: episode success at the end (for quality filtering)
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.expanduser('~/repos/visitor/robotic/orchestrator'))
from .env import make_episode, ACT_TERMINATE
from .model import OrchestratorNet

DEV = torch.device('cpu')

HIGH_NAMES = {
    0: 'assign next pending subtask',
    1: 'verify the last completed subtask',
    2: 'rollback to the last checkpoint',
    3: 'create a checkpoint',
    4: 'wait for running agents',
    5: 'terminate the episode and ship',
}
AGENT_NAMES = ['coder', 'searcher', 'reviewer']


def state_text(ep):
    # compact serialization: the full verbose form is 600+ chars and does not fit
    # training context alongside the decision. compact keeps every decision-relevant field.
    parts = [f"step{ep.step_count} budget{int(ep.budget)}"]
    for i, st in enumerate(ep.subtasks):
        parts.append(f"t{i}:{st['status'][:4]}/{st['kind'][:4]}/d{st['dep']}/{str(st.get('agent','-'))[:4]}/a{st['attempts']}")
    if ep.events:
        ev = ep.events[-1]
        if isinstance(ev, dict):
            desc = str(ev.get('event', ev.get('kind', 'ev')))[:40]
        else:
            desc = str(ev)[:40]
        parts.append(f"last:{desc}")
    return ' | '.join(parts)


def decision_text(high, low):
    if high == ACT_TERMINATE:
        return "Decision: terminate the episode and ship the completed work."
    agent = AGENT_NAMES[low] if low < len(AGENT_NAMES) else str(low)
    return f"Decision: {HIGH_NAMES.get(high, 'action ' + str(high))} using the {agent} agent."


def generate(n_episodes_per_tier=30, out_path='/tmp/orchestrator_episodes_compact.jsonl', seed=0):
    net = OrchestratorNet()
    net.load_state_dict(torch.load('/tmp/orchestrator_net.pt', map_location=DEV))
    net.eval()
    rng = np.random.default_rng(seed)
    records = []
    stats = {'episodes': 0, 'successes': 0, 'steps': 0}
    for difficulty in (1, 2, 3, 4):
        for _ in range(n_episodes_per_tier):
            ep = make_episode(difficulty, seed=int(rng.integers(1e9)))
            h = net.initial_state(1)
            ep_records = []
            while not ep.done and ep.step_count < ep.max_steps:
                obs = torch.tensor(ep.obs(), dtype=torch.float32, device=DEV).unsqueeze(0)
                mask = torch.tensor(ep.action_mask(), dtype=torch.float32, device=DEV).unsqueeze(0)
                st_text = state_text(ep)
                with torch.no_grad():
                    out = net(obs, h)
                    h = out['h']
                    logits = out['high_logits'].clone()
                    logits[mask == 0] = -1e9
                    high = int(logits.argmax(-1).item())
                    low = int(out['low_logits'].argmax(-1).item())
                ep_records.append({
                    'difficulty': difficulty,
                    'step': ep.step_count,
                    'state_text': st_text,
                    'decision_text': decision_text(high, low),
                    'high': high, 'low': low,
                })
                ep.step(high, low)
            success = ep.success
            stats['episodes'] += 1
            stats['successes'] += int(success)
            stats['steps'] += len(ep_records)
            for r in ep_records:
                r['outcome_success'] = success
                records.append(r)
    with open(out_path, 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    print(json.dumps(stats))
    print('success rate:', stats['successes'] / stats['episodes'])
    print('records:', len(records), '->', out_path)


if __name__ == '__main__':
    generate()
