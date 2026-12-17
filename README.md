# Decision-Making Agents

Two reinforcement-learning agents built from scratch: a tabular **Q-learning** delivery robot and a **Deep Q-Network (DQN)** that crosses a continuous maze.

<p align="center">
  <img src="project_b/solution.gif" alt="DQN agent crossing the continuous maze from start to goal" width="420">
</p>

## Results at a glance

| Project | Method | Result |
|---|---|---|
| [A: Delivery robot](project_a/PROJECT_DOC.md) | Tabular Q-learning, 8×8 grid, 128 states | Learns to pick up the package and deliver it; average reward of +24 to +27 across every setting tested |
| [B: Continuous maze](project_b/PROJECT_DOC.md) | DQN in PyTorch | Reaches the goal in 50 of 50 greedy test runs, every time in 22 steps, which is the optimal route length |

## Project A: Q-learning delivery robot

A robot on an 8×8 city grid has to find a package and carry it to a customer, avoiding walls and traffic jams. Its state is its row, its column and whether it is carrying the package.

- **Experiment A, exploration decay:** fast ε-decay beat slow decay on this small map (27.43 vs 25.38 average reward), which is the opposite of the usual textbook expectation. The write-up explains why problem size flips the result.
- **Experiment B, learning rate:** all three α values converge, and the smallest one (0.01) ends highest, because the environment is deterministic.

Outputs: a learned-policy plot, a Q-table heatmap and the saved Q-table.

## Project B: DQN on a continuous maze

The agent moves through a continuous [0, 1]² space from left to right, past seven danger zones (−100) and two walls. A plain DQN with the raw sparse reward never reached the goal at all. The working design came from a documented series of failed attempts:

| Step | Outcome |
|---|---|
| Plain DQN, sparse reward | 0 successes |
| + waypoint reward shaping | First success at episode 6, peaks at 36%, then collapses |
| + Huber loss, gradient clipping, best-checkpoint saving | 97% success |
| + exploration restart, benchmark over 3 seeds | 100% best checkpoint, 50/50 greedy runs at the optimal 22 steps |

- **Architecture experiment:** 1 layer of 32 units never learns (0%), while 2 layers of 128 units reach 98% success.
- **Learning-rate experiment:** 1e-3 is the best balance (96%). 1e-4 never takes off, and 5e-3 learns fastest but stays unstable (91%).

## Run it

```bash
pip install numpy torch gymnasium pygame matplotlib seaborn imageio

cd project_a && python main.py            # train the Q-learning agent, save plots
cd project_b && python main.py            # train the DQN, save the curve and GIF
cd project_b && python evaluate.py --episodes 10   # load trained weights, report success rate
```

Each project folder has a `PROJECT_DOC.md` with the full design, hyperparameter reasoning and analysis.
