# UAV Communication Security

**A PyTorch DDPG agent for continuous control in a simulated UAV communication network.**

The simulator models a UAV that makes movement and task-offloading decisions, alongside ground users, base stations, buildings, and an intelligent reflecting surface. This page shows selected implementation code and recorded simulation results.

[Agent implementation](examples/ddpg_agent.py) · [CPU demo](examples/smoke_demo.py) · [Simulation results](#simulation-results)

## Selected implementation

The public agent is a portable excerpt of the simulation's DDPG implementation. It retains the sigmoid actor, state–action critic, experience replay, terminal-state masking, and soft target updates. The demo supplies synthetic transitions and runs one optimization step independently of the full simulator.

| File | What to look for |
| --- | --- |
| [ddpg_agent.py](examples/ddpg_agent.py) | Continuous actions in the range 0 to 1, replay minibatches, Bellman targets, and separate actor and critic updates |
| [smoke_demo.py](examples/smoke_demo.py) | A fixed-seed CPU example that checks action bounds and verifies changes to the actor, critic, and target parameters |

Run from the repository root.

```bash
python -m pip install -r examples/requirements.txt
python examples/smoke_demo.py
```

Tested with Python 3.13 and PyTorch 2.9.1 on CPU.

## How the agent fits the simulation

```mermaid
flowchart LR
    Actor["Actor"] -->|Continuous action| Simulator["UAV simulator"]
    Simulator -->|Transition| Replay["Replay buffer"]
    Replay -->|Minibatch| Update["Actor and critic updates"]
    Update -->|Policy parameters| Actor
    Update -->|Soft updates| Target["Target networks"]
    Target -->|Bootstrap value| Update
```

## Simulation results

### Checkpoint evaluation

A CPU evaluation of the saved actor used **seed 23** and recorded **81 policy steps** and **102 logged positions**. The simulator reported an episode return of **98.95**. The figure shows the horizontal trajectory and altitude at each recorded position. The position log includes simulator-generated movement around the policy steps.

![Horizontal track and altitude profile from the seed-23 UAV evaluation](assets/evaluation-trajectory.png)

### Training return

The training log contains **10,000 episodes**. The trailing mean shows substantial variation across the run. The first and last 1,000 episodes averaged **78.0** and **34.8** simulator reward units, respectively. The curve documents the behavior of this run, and the trajectory illustrates one checkpoint evaluation.

![Logged DDPG episode returns and their 200-episode trailing mean](assets/training-return.png)
