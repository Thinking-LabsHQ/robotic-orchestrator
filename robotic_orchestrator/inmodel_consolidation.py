import os
"""Orchestration-in-model proof of methodology: consolidate the distillation
dataset into a language model's weights via the real trainer (T5 pipeline),
then measure whether the model's generated decisions agree with the oracle
policy on held-out states.

This is the exact methodology that will consolidate orchestration into the
Robotic GGUF body: episodes serialized as text -> fine-tune-scale training ->
behavioral verification. Here it runs on a small torch transformer because
tonight's hardware cannot fine-tune 1.7B in minutes; the mechanism is the same.
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

# the trainer machinery lives in the robotic-training repository:
# clone it alongside this repo and pip-install it, or point ROBOTIC_TRAINING at it
_training = os.environ.get('ROBOTIC_TRAINING', os.path.join(os.path.dirname(__file__), '..', '..', 'robotic-training', 'code'))
sys.path.insert(0, os.path.abspath(_training))
from trainer import Trainer, make_optimizer
from t5_throughput import TinyLM

DEV = torch.device('cpu')
CTX = 640


def load_records(path=os.path.expanduser('~/robotic-lab/datasets/orchestrator_episodes_compact.jsonl')):
    records = []
    for line in open(path):
        records.append(json.loads(line))
    return records


def byte_encode(s, vocab_off=3):
    return [b + vocab_off for b in s.encode('utf-8', errors='replace')]


def build_dataset(records, ctx=CTX):
    """text format: state\n\n<decision\nloss masked to decision tokens only"""
    examples = []
    for r in records:
        text = r['state_text'] + '\n\n'
        decision = r['decision_text']
        full = text + decision
        ids = byte_encode(full)[:ctx - 1]
        prompt_len = len(byte_encode(text))
        examples.append({'ids': ids, 'prompt_len': min(prompt_len, len(ids))})
    return examples


def pad_batch(examples, ctx, pad_id=0):
    batch = len(examples)
    x = torch.zeros(batch, ctx - 1, dtype=torch.long)
    y = torch.full((batch, ctx - 1), -100, dtype=torch.long)
    for i, ex in enumerate(examples):
        ids = ex['ids'][:ctx]
        for j in range(len(ids) - 1):
            x[i, j] = ids[j]
            y[i, j] = ids[j + 1] if j + 1 >= ex['prompt_len'] else -100
    return x, y


def main(steps=5000, batch=8):
    torch.manual_seed(0)
    torch.set_num_threads(6)
    records = load_records()
    print('records:', len(records))
    examples = build_dataset(records)
    rng = np.random.default_rng(0)
    idx = np.arange(len(examples))
    rng.shuffle(idx)
    split = int(len(idx) * 0.9)
    train_ex = [examples[i] for i in idx[:split]]
    test_ex = [examples[i] for i in idx[split:]]

    vocab = 259
    model = TinyLM(vocab, d=192, layers=3, ctx=CTX)
    opts = make_optimizer(model)
    tr = Trainer(model, opts)
    lossf = nn.CrossEntropyLoss(ignore_index=-100)

    def batch_fn():
        sel = [train_ex[i] for i in rng.integers(0, len(train_ex), size=batch)]
        x, y = pad_batch(sel, CTX)
        logits = model(x)
        return lossf(logits.reshape(-1, vocab), y.reshape(-1))

    def eval_batch():
        sel = [test_ex[i] for i in rng.integers(0, len(test_ex), size=8)]
        x, y = pad_batch(sel, CTX)
        with torch.no_grad():
            logits = model(x)
        return float(lossf(logits.reshape(-1, vocab), y.reshape(-1)))

    print('training...', flush=True)
    t0 = time.time()
    tr.train_steps(steps, batch_fn, eval_batch, eval_every=200)
    print(f'trained in {time.time()-t0:.0f}s')

    # behavioral agreement: greedy-generate the decision for held-out states
    def greedy_decision(ex, max_new=60):
        ids = ex['ids'][:ex['prompt_len']]
        x = torch.tensor([ids + [0] * (CTX - len(ids))], dtype=torch.long)
        plen = len(ids)
        out = []
        with torch.no_grad():
            for t in range(max_new):
                pos = plen + t - 1
                if pos >= CTX - 1:
                    break
                logits = model(x[:, :plen + t])
                nxt = int(logits[0, -1].argmax().item())
                out.append(nxt)
                x[0, plen + t] = nxt
                if nxt in (10, 0):  # newline or pad ends
                    break
        return bytes([b - 3 for b in out if b >= 3]).decode('utf-8', errors='replace')

    agree, total = 0, 0
    examples_out = []
    for ex in test_ex[:25]:
        truth = bytes([b - 3 for b in ex['ids'][ex['prompt_len']:ex['prompt_len'] + 60] if b >= 3]).decode('utf-8', errors='replace')
        gen = greedy_decision(ex)
        # agreement: generated decision starts with same 'Decision: <action>' phrase
        key = lambda s: s.split(' using')[0].strip()[:60]
        match = key(gen) == key(truth) and len(key(truth)) > 5
        agree += int(match)
        total += 1
        if len(examples_out) < 3:
            examples_out.append({'truth': truth[:80], 'generated': gen[:80], 'match': match})
    print(f'decision agreement on held-out: {agree}/{total}')
    for e in examples_out:
        print(' truth:', e['truth'])
        print('  gen :', e['generated'], 'MATCH' if e['match'] else 'no')
    torch.save(model.state_dict(), '/tmp/orch_inmodel.pt')


if __name__ == '__main__':
    main()
