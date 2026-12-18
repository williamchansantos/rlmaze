import csv
import json
import os
import random
import sys
import time
from collections import deque
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")

EPISODES = 500          # same as main.py
MAX_STEPS = 500         # same as main.py
SEEDS = [0, 1, 2, 3, 4]
WINDOW = 10             # moving-average window, same as utils.draw_rewards
STABLE_STREAK = 10      # "learned" = greedy policy optimal for this many episodes in a row

# main.py defaults (QTable hard-codes learning_rate = 0.1 in its constructor).
BASELINE = {
    "QLearning": dict(learning_rate=0.1, discount_factor=0.99, epsilon=0.9),
    "DQN": dict(learning_rate=1e-4, discount_factor=0.99, epsilon=0.9),
}
SWEEPS = {
    "QLearning": dict(
        learning_rate=[0.01, 0.1, 0.5, 1.0],
        discount_factor=[0.1, 0.5, 0.9, 0.99],
        epsilon=[0.01, 0.1, 0.5, 0.9],
    ),
    "DQN": dict(
        learning_rate=[1e-5, 1e-4, 1e-3, 1e-2],
        discount_factor=[0.1, 0.5, 0.9, 0.99],
        epsilon=[0.01, 0.1, 0.5, 0.9],
    ),
}


def make_config(method, hp):
    """Same maze and settings as main.py."""
    config = SimpleNamespace()
    config.Learning_method = method
    config.MAZE_SIZE = 5
    config.Start_point = [0, 0]
    config.End_point = [4, 4]
    config.maze_setting = np.zeros((config.MAZE_SIZE, config.MAZE_SIZE), dtype=int)
    config.wall_number = 4
    np.random.seed(26)
    for _ in range(config.wall_number):
        x = np.random.randint(1, config.MAZE_SIZE)
        y = np.random.randint(1, config.MAZE_SIZE)
        config.maze_setting[x, y] = 1

    config.discount_factor = hp["discount_factor"]
    config.epsilon = hp["epsilon"]
    config.learning_rate = hp["learning_rate"]
    if method == "DQN":
        import torch.nn as nn
        config.loss_fn = nn.MSELoss()
        config.capacity = 1000
        config.target_network_update_frequency = 10
        config.batch_size = 64
    return config


def shortest_path_length(config):
    """Fewest moves from start to goal (breadth-first search)."""
    n = config.MAZE_SIZE
    start, goal = tuple(config.Start_point), tuple(config.End_point)
    dist = {start: 0}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        if (x, y) == goal:
            return dist[(x, y)]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x + dx, y + dy)
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and config.maze_setting[nxt] == 0 and nxt not in dist:
                dist[nxt] = dist[(x, y)] + 1
                queue.append(nxt)
    return None


def greedy_rollout(agent, config):
    """Follow the learned policy with no exploration. Leaves the agent and RNG untouched."""
    saved = (np.random.get_state(), agent.epsilon, agent.robot_pos)
    agent.epsilon = 0.0
    agent.robot_pos = list(config.Start_point)
    pos = list(config.Start_point)
    path = [tuple(pos)]
    reached = False
    # A deterministic policy that has not arrived after visiting every cell is looping.
    for _ in range(config.MAZE_SIZE * config.MAZE_SIZE):
        _, _, pos, _, reached = agent.step(pos)
        path.append(tuple(pos))
        if reached:
            break
    np.random.set_state(saved[0])
    agent.epsilon, agent.robot_pos = saved[1], saved[2]
    return reached, path


def train(method, hp, seed):
    """Train one agent with main.py's loop. Returns (agent, config, per-episode results)."""
    config = make_config(method, hp)
    optimal_len = shortest_path_length(config)

    np.random.seed(seed)
    random.seed(seed)
    if method == "DQN":
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        from DQN import QNetwork
        agent = QNetwork(config)
    else:
        from QLearning import QTable
        agent = QTable(config)
        agent.learning_rate = hp["learning_rate"]

    rewards, greedy_optimal = [], []
    learning_step = 1
    total_steps = 0
    train_time = 0.0
    for _ in range(EPISODES):
        t0 = time.perf_counter()
        steps, total_reward, done = 1, 0, False
        pos = list(config.Start_point)
        while not done and steps < MAX_STEPS:
            steps += 1
            old_pos, action, new_pos, reward, done = agent.step(pos)
            total_reward += reward
            if method == "DQN":
                agent.replay_buffer.push(old_pos, action, new_pos, reward, done)
                if len(agent.replay_buffer) > config.batch_size:
                    learning_step += 1
                    agent.learn()
                if learning_step % config.target_network_update_frequency == 0:
                    agent.target_update()
            else:
                agent.update_q_table(old_pos, action, new_pos, reward, done)
            pos = new_pos
        agent.epsilon_decline()
        train_time += time.perf_counter() - t0
        total_steps += steps - 1
        rewards.append(total_reward)

        reached, path = greedy_rollout(agent, config)
        greedy_optimal.append(bool(reached and len(path) - 1 == optimal_len))

    reached, path = greedy_rollout(agent, config)
    results = dict(
        method=method, hp=hp, seed=seed, rewards=rewards, greedy_optimal=greedy_optimal,
        total_steps=total_steps, train_time=train_time,
        final_reached=bool(reached), final_path=path, optimal_len=optimal_len,
    )
    return agent, config, results


def train_one(job):
    """Process-pool worker: train one (method, hyperparameters, seed) job, return its results."""
    return train(*job)[2]


def first_stable_episode(flags):
    """First episode that starts a run of STABLE_STREAK greedy-optimal episodes, else None."""
    streak = 0
    for i, ok in enumerate(flags):
        streak = streak + 1 if ok else 0
        if streak == STABLE_STREAK:
            return i - STABLE_STREAK + 1
    return None


def hp_key(method, hp):
    return (method, hp["learning_rate"], hp["discount_factor"], hp["epsilon"])


def summarize(runs):
    last = [np.mean(r["rewards"][-50:]) for r in runs]
    stable = [first_stable_episode(r["greedy_optimal"]) for r in runs]
    stable_ok = [s for s in stable if s is not None]
    return dict(
        avg_reward_last50=float(np.mean(last)),
        avg_reward_last50_std=float(np.std(last)),
        episodes_to_stable_optimal=float(np.mean(stable_ok)) if stable_ok else None,
        seeds_stable_optimal=len(stable_ok),
        seeds=len(runs),
        greedy_optimal_last100=float(np.mean([r["greedy_optimal"][-100:] for r in runs])),
        seeds_final_reaches_goal=sum(r["final_reached"] for r in runs),
        total_steps=float(np.mean([r["total_steps"] for r in runs])),
        train_time_s=float(np.mean([r["train_time"] for r in runs])),
    )


# ---------------------------------------------------------------- plotting

SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SERIES_STYLES = ["-", "--", "-.", ":"]   # line styles, so the curves differ without color too
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

PARAM_TITLE = {"learning_rate": "learning rate", "discount_factor": "discount factor",
               "epsilon": "starting exploration rate"}
PARAM_SYMBOL = {"learning_rate": r"$\alpha$", "discount_factor": r"$\gamma$", "epsilon": r"$\varepsilon_0$"}
METHOD_TITLE = {"QLearning": "Q-Learning", "DQN": "DQN"}


def moving_average(values):
    return np.convolve(values, np.ones(WINDOW), "valid") / WINDOW


def style_axis(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)


def plot_sweep(method, param, values, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    base = BASELINE[method]
    fig_w, fig_h = 9, 5.6                    # inches

    def from_top(inches):                    # figure-fraction y of a point this far below the top edge
        return 1 - inches / fig_h

    fig, (ax_r, ax_g) = plt.subplots(2, 1, figsize=(fig_w, fig_h), sharex=True,
                                     gridspec_kw=dict(height_ratios=[3, 2], hspace=0.42))
    x = np.arange(WINDOW - 1, EPISODES)
    for i, value in enumerate(values):
        runs = results[hp_key(method, dict(base, **{param: value}))]
        label = f"{PARAM_SYMBOL[param]} = {value:g}" + ("  (default)" if value == base[param] else "")
        kw = dict(color=SERIES_COLORS[i], linestyle=SERIES_STYLES[i], linewidth=2, label=label)
        ax_r.plot(x, moving_average(np.mean([r["rewards"] for r in runs], axis=0)), **kw)
        ax_g.plot(x, moving_average(np.mean([r["greedy_optimal"] for r in runs], axis=0)), **kw)

    ax_r.set_yscale("symlog", linthresh=10)
    ax_r.set_ylim(top=10)
    ax_r.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax_r.set_ylabel("Total reward per episode\n(symmetric log scale)", color=INK_2, fontsize=10)
    ax_r.set_title(f"Training reward (with exploration), {WINDOW}-episode moving average",
                   loc="left", color=INK, fontsize=10)
    ax_g.set_ylim(-0.05, 1.05)
    ax_g.set_ylabel("Share of runs", color=INK_2, fontsize=10)
    ax_g.set_xlabel("Episode", color=INK_2, fontsize=10)
    ax_g.set_title(f"Runs whose greedy policy (no exploration) follows a shortest path, "
                   f"{WINDOW}-episode moving average", loc="left", color=INK, fontsize=10)
    for ax in (ax_r, ax_g):
        style_axis(ax)
    ax_r.tick_params(labelbottom=True)
    fig.legend(*ax_r.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.06, from_top(0.64)),
               ncol=len(values), frameon=False, fontsize=10, labelcolor=INK_2, handlelength=3.2)

    others = ", ".join(f"{PARAM_SYMBOL[p]} = {base[p]:g}" for p in base if p != param)
    n_seeds = len(results[hp_key(method, base)])
    fig.suptitle(f"{METHOD_TITLE[method]}: effect of {PARAM_TITLE[param]}", x=0.07, y=from_top(0.19),
                 ha="left", color=INK, fontsize=14, fontweight="bold")
    fig.text(0.07, from_top(0.56), f"Other settings at their defaults ({others}). Mean of {n_seeds} seeds, "
             f"{EPISODES} episodes, 5x5 maze.", color=INK_2, fontsize=10)
    fig.subplots_adjust(left=0.12, right=0.97, top=from_top(1.43), bottom=0.6 / fig_h)
    path = os.path.join(RESULTS_DIR, f"{method}_{param}.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def plot_comparison(methods, results, params, name):
    """Side-by-side figure: a column per method, a pair of panels per hyperparameter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig_w, row_h = 6.5, 1.56                # inches
    top, bottom, gap = 0.47, 0.42, 0.68     # inches: space for title + legend, x labels, and between rows
    fig_h = top + bottom + row_h * len(params) + gap * (len(params) - 1)
    fig = plt.figure(figsize=(fig_w, fig_h))
    outer = fig.add_gridspec(len(params), len(methods), left=0.105, right=0.985,
                             top=1 - top / fig_h, bottom=bottom / fig_h, hspace=gap / row_h, wspace=0.14)
    x = np.arange(WINDOW - 1, EPISODES)
    for row, param in enumerate(params):
        for col, method in enumerate(methods):
            base = BASELINE[method]
            inner = outer[row, col].subgridspec(2, 1, height_ratios=[3, 2], hspace=0.1)
            ax_r = fig.add_subplot(inner[0])
            ax_g = fig.add_subplot(inner[1], sharex=ax_r)
            for i, value in enumerate(SWEEPS[method][param]):
                runs = results[hp_key(method, dict(base, **{param: value}))]
                kw = dict(color=SERIES_COLORS[i], linestyle=SERIES_STYLES[i], linewidth=1.3,
                          label=f"{value:g}" + ("*" if value == base[param] else ""))
                ax_r.plot(x, moving_average(np.mean([r["rewards"] for r in runs], axis=0)), **kw)
                ax_g.plot(x, moving_average(np.mean([r["greedy_optimal"] for r in runs], axis=0)), **kw)

            ax_r.set_yscale("symlog", linthresh=10)
            ax_r.set_ylim(top=10)
            ax_r.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax_g.set_ylim(-0.08, 1.08)
            ax_g.set_yticks([0, 0.5, 1])
            ax_g.set_yticklabels(["0", "0.5", "1"])
            for ax in (ax_r, ax_g):
                style_axis(ax)
                ax.tick_params(labelsize=7, length=2.5)
            ax_r.tick_params(labelbottom=False)
            if col == 0:
                ax_r.set_ylabel("Episode reward", color=INK_2, fontsize=7)
                ax_g.set_ylabel("Share optimal", color=INK_2, fontsize=7)
            if row == len(params) - 1:
                ax_g.set_xlabel("Episode", color=INK_2, fontsize=7.5)
            ax_r.set_title(f"{METHOD_TITLE[method]}: {PARAM_TITLE[param]} {PARAM_SYMBOL[param]}",
                           loc="left", color=INK, fontsize=8.5, fontweight="bold", pad=19)
            ax_r.legend(loc="lower left", bbox_to_anchor=(-0.015, 0.99), ncol=len(SWEEPS[method][param]),
                        frameon=False, fontsize=7, labelcolor=INK_2, handlelength=2.4, handletextpad=0.5,
                        columnspacing=1.3, borderaxespad=0.0, borderpad=0.2)
    fig.align_ylabels()
    path = os.path.join(RESULTS_DIR, name)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- main

def main():
    args = sys.argv[1:]
    replot = "--replot" in args
    methods = [a for a in args if a != "--replot"] or ["QLearning", "DQN"]
    for m in methods:
        if m not in BASELINE:
            raise SystemExit(f"Unknown method '{m}'. Choose from {list(BASELINE)}.")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    raw_path = os.path.join(RESULTS_DIR, "raw_runs.json")

    if replot:
        # Rebuild plots and summary from the last training run without retraining.
        with open(raw_path) as f:
            all_runs = [r for r in json.load(f) if r["method"] in methods]
        methods = [m for m in methods if any(r["method"] == m for r in all_runs)]
        print(f"Loaded {len(all_runs)} saved runs from {raw_path}")
    else:
        configs = {}
        for method in methods:
            for param, values in SWEEPS[method].items():
                for value in values:
                    hp = dict(BASELINE[method], **{param: value})
                    configs[hp_key(method, hp)] = (method, hp)
        jobs = [(method, hp, seed) for method, hp in configs.values() for seed in SEEDS]

        workers = max(1, min((os.cpu_count() or 2) - 2, 12))
        print(f"{len(configs)} configurations x {len(SEEDS)} seeds = {len(jobs)} runs on {workers} processes", flush=True)
        all_runs = []
        t0 = time.perf_counter()
        with Pool(workers) as pool:
            for n, run in enumerate(pool.imap_unordered(train_one, jobs), 1):
                all_runs.append(run)
                if n % 10 == 0 or n == len(jobs):
                    print(f"  {n}/{len(jobs)} runs done ({time.perf_counter() - t0:.0f} s)", flush=True)
        with open(raw_path, "w") as f:
            json.dump(all_runs, f)

    results = {}
    for run in sorted(all_runs, key=lambda r: r["seed"]):
        results.setdefault(hp_key(run["method"], run["hp"]), []).append(run)

    rows = []
    for method in methods:
        base = BASELINE[method]
        base_run = results[hp_key(method, base)][0]
        print(f"\n{method}: shortest path = {base_run['optimal_len']} moves; baseline seed 0 greedy path "
              f"({'reaches goal' if base_run['final_reached'] else 'FAILS'}): {base_run['final_path']}")
        for param, values in SWEEPS[method].items():
            print(f"  wrote {plot_sweep(method, param, values, results)}")
            for value in values:
                hp = dict(base, **{param: value})
                rows.append(dict(method=method, swept=param, value=value, **hp,
                                 **summarize(results[hp_key(method, hp)])))

    if len(methods) > 1:        # compact Q-Learning vs DQN figures, one per hyperparameter
        print()
        for param in SWEEPS[methods[0]]:
            print(f"  wrote {plot_comparison(methods, results, [param], f'compare_{param}.png')}")

    csv_path = os.path.join(RESULTS_DIR, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Print the summary table
    print(f"\n{'method':<10}{'swept':<17}{'value':>8}{'reward(last50)':>18}{'ep. to optimal':>16}"
          f"{'seeds':>7}{'optimal last100':>17}{'steps':>9}{'time(s)':>9}")
    for r in rows:
        eto = "never" if r["episodes_to_stable_optimal"] is None else f"{r['episodes_to_stable_optimal']:.0f}"
        print(f"{r['method']:<10}{r['swept']:<17}{r['value']:>8g}"
              f"{r['avg_reward_last50']:>10.1f} +/-{r['avg_reward_last50_std']:<5.1f}{eto:>15}"
              f"{str(r['seeds_stable_optimal']) + '/' + str(r['seeds']):>7}{r['greedy_optimal_last100']:>16.0%}"
              f"{r['total_steps']:>10.0f}{r['train_time_s']:>9.1f}")
    print(f"\nSummary saved to {csv_path}")


if __name__ == "__main__":
    main()
