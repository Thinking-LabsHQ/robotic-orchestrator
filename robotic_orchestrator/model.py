"""Orchestrator brain: graph attention encoder + GRU core + hierarchical
policy (high-level strategy, low-level agent selection) + value head.
Torch CPU. Small on purpose: the orchestrator sits in the hot path of every
agent step, so decisions must cost milliseconds.
"""
import torch
import torch.nn as nn

from .env import N_HIGH_ACTIONS, N_AGENTS

OBS_DIM = 8 * 9 + 5  # per-subtask 9 features x max 8 subtasks + 5 global
HIDDEN = 96
GRU_HIDDEN = 96


class OrchestratorNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=HIDDEN, gru_hidden=GRU_HIDDEN):
        super().__init__()
        self.obs_dim = obs_dim
        self.gru_hidden = gru_hidden
        # graph encoder: treat the 8 subtask slots as nodes of a graph
        self.node_proj = nn.Linear(9, hidden)
        self.attn_q = nn.Linear(hidden, hidden)
        self.attn_k = nn.Linear(hidden, hidden)
        self.attn_v = nn.Linear(hidden, hidden)
        self.global_proj = nn.Linear(5, hidden)
        self.fuse = nn.Linear(hidden * 2, hidden)
        # temporal memory
        self.gru = nn.GRUCell(hidden, gru_hidden)
        # heads
        self.high_head = nn.Linear(gru_hidden, N_HIGH_ACTIONS)
        self.low_head = nn.Linear(gru_hidden, N_AGENTS)
        self.value_head = nn.Linear(gru_hidden, 1)

    def encode(self, obs):
        # obs: (batch, obs_dim)
        b = obs.shape[0]
        nodes = obs[:, :8 * 9].reshape(b, 8, 9)
        glob = obs[:, 8 * 9:]
        n = torch.relu(self.node_proj(nodes))           # (b, 8, hidden)
        q = self.attn_q(n)                              # graph attention over task graph
        k = self.attn_k(n)
        v = self.attn_v(n)
        att = torch.softmax(q @ k.transpose(1, 2) / (n.shape[-1] ** 0.5), dim=-1)
        gn = (att @ v).mean(dim=1)                      # (b, hidden)
        g = torch.relu(self.global_proj(glob))
        return torch.relu(self.fuse(torch.cat([gn, g], dim=-1)))

    def forward(self, obs, h):
        x = self.encode(obs)
        h_next = self.gru(x, h)
        return {
            'high_logits': self.high_head(h_next),
            'low_logits': self.low_head(h_next),
            'value': self.value_head(h_next).squeeze(-1),
            'h': h_next,
        }

    def initial_state(self, batch=1):
        return torch.zeros(batch, self.gru_hidden)


def masked_categorical(logits, mask):
    neg = torch.where(mask > 0, logits, torch.full_like(logits, -1e9))
    return torch.distributions.Categorical(logits=neg)
