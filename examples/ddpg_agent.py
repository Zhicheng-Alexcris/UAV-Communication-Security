"""Portable excerpt of the UAV simulation's PyTorch DDPG agent."""

from collections import deque
import random

import numpy as np
import torch
from torch import nn


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=512):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Sigmoid(),
        )

    def forward(self, states):
        return self.layers(states)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states, actions):
        return self.layers(torch.cat((states, actions), dim=-1))


class ReplayMemory:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add_memo(self, state, action, reward, next_state, done):
        self.buffer.append(
            (
                np.array(state, dtype=np.float32, copy=True),
                np.array(action, dtype=np.float32, copy=True),
                float(reward),
                np.array(next_state, dtype=np.float32, copy=True),
                bool(done),
            )
        )

    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(
            *random.sample(self.buffer, batch_size)
        )
        return (
            np.stack(states),
            np.stack(actions),
            np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
            np.stack(next_states),
            np.asarray(dones, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.buffer)


class DDPGAgent:
    def __init__(self, state_dim, action_dim, *, device="cpu", batch_size=256):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.gamma = 0.95
        self.tau = 0.02
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim, action_dim).to(self.device)

        self.actor_target = Actor(state_dim, action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        self.replay_buffer = ReplayMemory(capacity=100_000)

    @torch.no_grad()
    def get_action(self, state):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return self.actor(state.unsqueeze(0))[0].cpu().numpy()

    def update(self):
        if len(self.replay_buffer) < self.batch_size:
            return False

        states, actions, rewards, next_states, dones = (
            torch.as_tensor(array, device=self.device)
            for array in self.replay_buffer.sample(self.batch_size)
        )
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            next_values = self.critic_target(next_states, next_actions)
            targets = rewards + self.gamma * (1.0 - dones) * next_values

        critic_loss = nn.functional.mse_loss(self.critic(states, actions), targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        try:
            actor_loss = -self.critic(states, self.actor(states)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)

        with torch.no_grad():
            for online, target in (
                (self.actor, self.actor_target),
                (self.critic, self.critic_target),
            ):
                for parameter, target_parameter in zip(
                    online.parameters(), target.parameters()
                ):
                    target_parameter.lerp_(parameter, self.tau)
        return True
