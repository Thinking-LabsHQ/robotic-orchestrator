"""Scripted expert orchestrator: a competent hand-written policy used to
bootstrap imitation learning. Also serves as the heuristic baseline that the
learned policy must beat (O2).
"""
from .env import ACT_DELEGATE, ACT_PARALLEL, ACT_VERIFY, ACT_ROLLBACK, ACT_REPLAN, ACT_TERMINATE, SUBTASK_KINDS, AGENT_TYPES


def best_agent(kind):
    return max(AGENT_TYPES, key=lambda a: AGENT_TYPES[a]['skill'][kind])


def expert_action(ep):
    """Heuristic: verify if latent flaws likely, parallelize when possible,
    delegate otherwise, terminate when everything is done."""
    ready = ep.ready_subtasks()
    all_done = all(s['status'] == 'done' for s in ep.subtasks)
    if all_done:
        return ACT_TERMINATE, 0
    # verify periodically at higher difficulties once several tasks are done
    done_count = sum(1 for s in ep.subtasks if s['status'] == 'done')
    verified_flag = getattr(ep, '_expert_verified_at', -1)
    if ep.difficulty >= 3 and done_count >= 2 and verified_flag != done_count and done_count % 2 == 0:
        ep._expert_verified_at = done_count
        return ACT_VERIFY, 0
    if len(ready) >= 2 and ep.difficulty >= 2:
        kind = ready[0]['kind']
        return ACT_PARALLEL, best_agent(kind)
    if ready:
        kind = ready[0]['kind']
        return ACT_DELEGATE, best_agent(kind)
    # nothing ready but not all done: failed deps -> rollback if possible
    if ep.checkpoints and any(s['status'] == 'failed' for s in ep.subtasks):
        return ACT_ROLLBACK, 0
    return ACT_TERMINATE, 0


def run_episode_with(ep, policy, max_steps=40):
    """policy: (ep) -> (high_action, agent_id). Returns (success, spent, steps)."""
    while not ep.done and ep.step_count < max_steps:
        high, low = policy(ep)
        ep.step(high, low)
    return ep.success, ep.spent, ep.step_count


def evaluate_heuristic(difficulty, n_episodes=40, seed=0):
    import numpy as np
    from env import make_episode
    rng = np.random.default_rng(seed)
    succ, cost = [], []
    for i in range(n_episodes):
        ep = make_episode(difficulty, seed=int(rng.integers(1e9)))
        s, c, _ = run_episode_with(ep, expert_action)
        succ.append(float(s))
        cost.append(c)
    return {'difficulty': difficulty, 'success': sum(succ) / len(succ), 'avg_cost': sum(cost) / len(cost)}
