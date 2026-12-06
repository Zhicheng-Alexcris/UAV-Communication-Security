"""Exercise the public agent with synthetic transitions."""

import random

import numpy as np
import torch

from ddpg_agent import DDPGAgent


def main():
    seed = 23
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    agent = DDPGAgent(state_dim=4, action_dim=2, batch_size=32)
    state = rng.normal(size=4).astype(np.float32)
    initial_action = agent.get_action(state)
    initial_actor = next(agent.actor.parameters()).detach().clone()
    initial_critic = next(agent.critic.parameters()).detach().clone()
    initial_target = next(agent.actor_target.parameters()).detach().clone()

    for index in range(64):
        action = rng.uniform(size=2).astype(np.float32)
        next_state = state + rng.normal(scale=0.2, size=4).astype(np.float32)
        reward = -float(np.linalg.norm(next_state))
        done = (index + 1) % 16 == 0
        agent.replay_buffer.add_memo(state, action, reward, next_state, done)
        state = rng.normal(size=4).astype(np.float32) if done else next_state

    assert agent.update()
    assert initial_action.shape == (2,)
    assert np.all((0.0 <= initial_action) & (initial_action <= 1.0))
    assert not torch.equal(initial_actor, next(agent.actor.parameters()))
    assert not torch.equal(initial_critic, next(agent.critic.parameters()))
    assert not torch.equal(initial_target, next(agent.actor_target.parameters()))
    print("Actor output, replay sampling, and one DDPG update verified.")


if __name__ == "__main__":
    main()
