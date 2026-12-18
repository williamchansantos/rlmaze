# Q-Learning and Deep Q-Network for a Maze

Course project for ECE 653 (Neural Networks) at the University of Miami, Fall 2026.

An agent learns the shortest route through a 5 × 5 maze with reinforcement learning. The project solves the maze twice, once with tabular Q-Learning and once with a Deep Q-Network (DQN), and then tests how the learning rate, discount factor, and exploration rate change what each agent learns.

**Q-Learning**

![The trained Q-Learning agent reaching the goal in 8 moves](results/trained_agent_QLearning.png)

**DQN**

![The trained DQN agent reaching the goal in 8 moves](results/trained_agent_DQN.png)

Red square: agent. Black cells: walls. Yellow circle: goal. Both agents take a shortest route, 8 moves.

## The maze

- The agent starts in the top left cell and the goal is in the bottom right cell. Three cells are walls.
- The actions are up, right, down, and left.
- A normal move gives −1, and so does walking into the outer border.
- Walking into a wall gives −10 and leaves the agent in place.
- Reaching the goal gives +10 and ends the episode.

The shortest route takes 8 moves, so the best possible episode reward is 7 × (−1) + 10 = 3.

## Approach

Both agents choose actions with an ε-greedy rule. ε starts at 0.9 and is multiplied by 0.995 after every episode, with a minimum of 0.01.

**Q-Learning.** A 25 × 4 table holds one value per cell and action, starting at zero. Each step updates one entry:

```
Q(s, a) ← Q(s, a) + α [ r + γ max Q(s', a') − Q(s, a) ]
```

**DQN.** A fully connected network replaces the table. It takes a one-hot vector of the agent's cell (25 inputs), has two hidden layers of 64 ReLU units, and returns one value per action, for 6,084 parameters in total. It trains on random batches of 64 transitions from a replay buffer of 1,000, with the Adam optimizer and a mean squared error loss.

**Default settings**

| Setting | Q-Learning | DQN |
| --- | --- | --- |
| Episodes | 500 | 500 |
| Learning rate α | 0.1 | 0.0001 |
| Discount factor γ | 0.99 | 0.99 |
| Starting exploration rate ε₀ | 0.9 | 0.9 |

## Results

After every training episode the agent is also run once with exploration switched off, to check whether it follows a shortest path. This separates what the agent has learned from the random moves it still makes while training.

All numbers are averages over five random seeds. "Episodes until optimal" is the first episode that starts ten passed checks in a row.

### With the default settings

| | Q-Learning | DQN |
| --- | --- | --- |
| Episodes until optimal | 31 | 53 |
| Checks passed, last 100 episodes | 100% | 99.6% |
| Cells from which the agent follows a shortest path (of 21) | 20 | 14 |
| Time per step | about 8 µs | about 1.5 ms |
| Time for 500 episodes | about 0.06 s | about 20 s |

### Hyperparameter sweep

Each experiment changes one setting and keeps the others at their defaults, shown in bold.

| Setting | Q-Learning value | Episodes until optimal | Checks passed, last 100 | DQN value | Episodes until optimal | Checks passed, last 100 |
| --- | --- | --- | --- | --- | --- | --- |
| Learning rate | 0.01 | never | 37% | 0.00001 | 287 | 89% |
| | **0.1** | 31 | 100% | **0.0001** | 53 | 99.6% |
| | 0.5 | 8 | 100% | 0.001 | 10 | 98% |
| | 1 | 7 | 100% | 0.01 | never | 0% |
| Discount factor | 0.1 | 249 | 99.8% | 0.1 | 200 (3 of 5 runs) | 27% |
| | 0.5 | 58 | 100% | 0.5 | 37 | 100% |
| | 0.9 | 46 | 100% | 0.9 | 32 | 100% |
| | **0.99** | 31 | 100% | **0.99** | 53 | 99.6% |
| Starting exploration rate | 0.01 | 73 | 100% | 0.01 | 23 (3 of 5 runs) | 60% |
| | 0.1 | 66 | 100% | 0.1 | 39 | 100% |
| | 0.5 | 60 | 100% | 0.5 | 60 | 99.4% |
| | **0.9** | 31 | 100% | **0.9** | 53 | 99.6% |

"3 of 5 runs" means only three runs reached ten passed checks in a row, and the episode count is the average of those three.

![Effect of the learning rate on Q-Learning and DQN](results/compare_learning_rate.png)

In each figure, the upper panels show the training reward per episode and the lower panels show the share of runs whose learned policy follows a shortest path. An asterisk marks the default. The figures for the [discount factor](results/compare_discount_factor.png) and the [exploration rate](results/compare_epsilon.png) are in `results/`.

### Main findings

- **The table is the better tool for a maze this small.** It is more than 150 times faster per step, more stable, and failed with only one setting, the smallest learning rate.
- **The DQN is sensitive to its settings.** It never learned the route with a learning rate of 0.01, could not keep it with a discount factor of 0.1, and failed in two of five runs with a starting exploration rate of 0.01.
- **A stuck DQN stays stuck.** In the failed runs, the agent repeats the same few moves. Within about two episodes the replay buffer holds nothing else, so the goal reward disappears from the training data.
- **Training reward can mislead.** Q-Learning already had a stable shortest path after about 31 episodes, while its training reward still averaged about −48 because most of its moves were random.

## Limitations

- **The target network is not independent.** The starter code creates it with `copy.copy()`, which is a shallow copy, so it always has the same weights as the network being trained. All DQN results here were obtained that way. Using `copy.deepcopy()` would give a separate target network and might make training more stable, but this project does not test it.
- **One maze, one setting at a time.** The sweep shows trends around the defaults, not the best combination of settings, and the results may not carry over to larger mazes.

## Repository layout

```
main.py                   trains one agent and shows the maze window
QLearning.py              tabular Q-Learning agent
DQN.py                    DQN agent, network, and replay buffer
utils.py                  maze window and reward plot
experiments.py            hyperparameter sweep, figures, and summary table
render_trained_agent.py   step-by-step pictures of the trained agents
discussion_analysis.py    learned values against the exact optimal values
results/                  selected output figures
requirements.txt
```

## How to run

```
python -m venv .venv
.venv\Scripts\activate        (Windows)
source .venv/bin/activate     (macOS or Linux)
pip install -r requirements.txt
```

**Train one agent and watch it:**

```
python main.py
```

Choose the method by setting `config.Learning_method` to `'QLearning'` or `'DQN'` at the top of `main()`. The reward curve is saved as `Result.jpg`.

**Reproduce the experiments:**

```
python experiments.py              all 100 training runs
python experiments.py QLearning    Q-Learning only, takes a few seconds
python experiments.py --replot     redraw the figures from the last sweep
python render_trained_agent.py     pictures of both trained agents
python discussion_analysis.py      value maps and stability numbers
```

The DQN runs take up most of the full sweep's time. Run the full sweep before `discussion_analysis.py`, which reads the `results/raw_runs.json` file it saves. Everything is written to `results/`. The Q-Learning results repeat exactly with the same seeds, while the DQN results can differ slightly between computers.

`render_trained_agent.py` takes screenshots of the real window on Windows. On other systems, or with `--offscreen`, it draws the same frames without a window.

## Credits

The course provided the starter code: the maze window, the environment rules, the training loop, and the DQN training scaffold. I wrote the action selection, the Q-table update, the network architecture, and the DQN target calculation, along with `experiments.py`, `render_trained_agent.py`, and `discussion_analysis.py`.

## Author

William Chan Santos
