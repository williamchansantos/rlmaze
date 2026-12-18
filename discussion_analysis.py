import json
import os
import sys
from collections import deque

import numpy as np

import experiments

N = 5
ACTIONS = ["up", "right", "down", "left"]
GAMMA = experiments.BASELINE["QLearning"]["discount_factor"]
FIGURE_SEED = 0


def move(config, pos, a):
    """The environment rules of step(): returns (next position, reward, done)."""
    x, y = pos
    if ACTIONS[a] == "up":
        new = [x, max(y - 1, 0)]
    elif ACTIONS[a] == "down":
        new = [x, min(y + 1, N - 1)]
    elif ACTIONS[a] == "left":
        new = [max(x - 1, 0), y]
    else:
        new = [min(x + 1, N - 1), y]
    if new == list(config.End_point):
        return new, 10, True
    if config.maze_setting[new[0], new[1]] == 1:
        return [x, y], -10, False
    return new, -1, False


def exact_q(config, gamma):
    """Optimal Q-values by value iteration (the maze is deterministic)."""
    q = np.zeros((N * N, 4))
    for _ in range(5000):
        new_q = np.zeros_like(q)
        for x in range(N):
            for y in range(N):
                if config.maze_setting[x, y] == 1 or [x, y] == list(config.End_point):
                    continue
                for a in range(4):
                    nxt, r, done = move(config, [x, y], a)
                    new_q[x * N + y, a] = r + (0 if done else gamma * q[nxt[0] * N + nxt[1]].max())
        if np.abs(new_q - q).max() < 1e-12:
            break
        q = new_q
    return q


def distances(config):
    """Fewest moves from every free cell to the goal (breadth-first search)."""
    goal = tuple(config.End_point)
    dist = {goal: 0}
    todo = deque([goal])
    while todo:
        cur = todo.popleft()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb = (cur[0] + dx, cur[1] + dy)
            if 0 <= nb[0] < N and 0 <= nb[1] < N and config.maze_setting[nb[0], nb[1]] == 0 and nb not in dist:
                dist[nb] = dist[cur] + 1
                todo.append(nb)
    return dist


def greedy_moves(config, q, start):
    """Moves the greedy policy of q needs from start to the goal, or None if it does not get there."""
    pos, moves = list(start), 0
    while moves < 60:
        pos, _, done = move(config, pos, int(np.argmax(q[pos[0] * N + pos[1]])))
        moves += 1
        if done:
            return moves
    return None


def q_values(method, agent):
    if method == "QLearning":
        return np.array(agent.q_table, dtype=float)
    import torch
    with torch.no_grad():
        return agent.network(torch.eye(N * N)).numpy().astype(float)


def draw_value_maps(config, q_star, trained, path):
    """One 5 x 5 map per entry: colour and number = max_a Q(s, a), arrow = greedy action."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    ink, accent, goal_color = "#191919", "#f47230", "#f2a600"
    ramp = LinearSegmentedColormap.from_list("blue", ["#f4f8fe", "#bcd8f8", "#6fa9ec", "#257de0", "#12509c"])
    dirs = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}       # up, right, down, left (y grows downward)
    goal = tuple(config.End_point)
    walls = {(x, y) for x in range(N) for y in range(N) if config.maze_setting[x, y] == 1}
    panels = [("Exact optimal values", q_star, True)] + [(title, q, False) for title, q in trained]
    values = [q[x * N + y].max() for _, q, _ in panels for x in range(N) for y in range(N)
              if (x, y) not in walls and (x, y) != goal]
    vmin, vmax = min(0.0, float(np.floor(min(values)))), 10.0

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 2.62))
    for ax, (title, q, exact) in zip(axes, panels):
        for x in range(N):
            for y in range(N):
                if (x, y) in walls:
                    ax.add_patch(Rectangle((x, y), 1, 1, facecolor=ink, edgecolor="white", linewidth=1.5))
                    continue
                if (x, y) == goal:
                    ax.add_patch(Circle((x + 0.5, y + 0.5), 0.3, facecolor=goal_color, edgecolor="none"))
                    ax.text(x + 0.5, y + 0.5, "goal", ha="center", va="center", fontsize=6, color=ink)
                    continue
                row, best = q[x * N + y], q_star[x * N + y]
                level = (min(max(float(row.max()), vmin), vmax) - vmin) / (vmax - vmin)
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=ramp(level), edgecolor="white", linewidth=1.5))
                text_color = "white" if level > 0.62 else ink
                ax.text(x + 0.5, y + 0.3, f"{row.max():.1f}", ha="center", va="center", fontsize=7, color=text_color)
                optimal = [a for a in range(4) if best[a] >= best.max() - 1e-9]
                shown = optimal if exact else [int(np.argmax(row))]
                if len(shown) == 1:                   # one arrow, centred in the lower half of the cell
                    dx, dy = dirs[shown[0]]
                    segments = [((x + 0.5 - 0.17 * dx, y + 0.68 - 0.13 * dy), (x + 0.5 + 0.17 * dx, y + 0.68 + 0.13 * dy))]
                else:                                 # several optimal moves: arrows leave one shared corner
                    sx, sy = sum(dirs[a][0] for a in shown), sum(dirs[a][1] for a in shown)
                    ox, oy = x + 0.5 - 0.13 * sx, y + 0.67 - 0.1 * sy
                    segments = [((ox, oy), (ox + 0.28 * dirs[a][0], oy + 0.22 * dirs[a][1])) for a in shown]
                for tail, head in segments:
                    ax.add_patch(FancyArrowPatch(tail, head, arrowstyle="-|>", mutation_scale=7, linewidth=0.9,
                                                 color=text_color, shrinkA=0, shrinkB=0))
                if not exact and shown[0] not in optimal:      # this cell's greedy move is not on a shortest path
                    ax.add_patch(Rectangle((x + 0.07, y + 0.07), 0.86, 0.86, fill=False, edgecolor=accent,
                                           linewidth=1.3, linestyle=(0, (3, 1.6))))
        ax.set_xlim(0, N)
        ax.set_ylim(N, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=8.5, fontweight="bold", color=ink, loc="left", pad=5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.08)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def main():
    config = experiments.make_config("QLearning", dict(experiments.BASELINE["QLearning"]))
    goal, start = tuple(config.End_point), tuple(config.Start_point)
    dist = distances(config)
    free = [c for c in dist if c != goal]
    q_star = exact_q(config, GAMMA)
    v_star = q_star.max(1)
    index = lambda c: c[0] * N + c[1]
    print(f"{len(free)} free cells besides the goal")
    print("exact Q at the start cell (up, right, down, left):", np.round(q_star[index(start)], 3))
    print("exact state value by distance to the goal:",
          {d: round(float(v_star[index(c)]), 3) for c, d in sorted(dist.items(), key=lambda t: t[1]) if c != goal})

    # ---- what the default agents learned in every cell
    figure_panels = []
    for method, title in (("QLearning", "Q-Learning (trained)"), ("DQN", "DQN (trained)")):
        print(f"\n{method}, default settings")
        rows = []
        for seed in experiments.SEEDS:
            agent, cfg, res = experiments.train(method, dict(experiments.BASELINE[method]), seed)
            q = q_values(method, agent)
            v = q.max(1)
            route = [tuple(p) for p in res["final_path"]]
            error = lambda cells: float(np.mean([abs(v[index(c)] - v_star[index(c)]) for c in cells]))
            moves = {c: greedy_moves(cfg, q, c) for c in free}
            row = dict(optimal=sum(moves[c] == dist[c] for c in free), reaches=sum(moves[c] is not None for c in free),
                       on_route=error([c for c in free if c in route]), off_route=error([c for c in free if c not in route]))
            rows.append(row)
            print(f"  seed {seed}: greedy policy follows a shortest path from {row['optimal']}/{len(free)} cells and reaches the "
                  f"goal from {row['reaches']}; mean |V - V*| on its route {row['on_route']:.3f}, elsewhere {row['off_route']:.3f}; "
                  f"V(start) {v[index(start)]:.3f}; not optimal from {[c for c in free if moves[c] != dist[c]]}")
            if seed == FIGURE_SEED:
                figure_panels.append((title, q))
        print("  mean of the five runs: " + ", ".join(f"{k} {np.mean([r[k] for r in rows]):.3f}" for k in rows[0]))

    # ---- the saved default runs: stability after convergence, and reward at that moment
    with open(os.path.join(experiments.RESULTS_DIR, "raw_runs.json")) as f:
        runs = json.load(f)
    for method in ("QLearning", "DQN"):
        default = sorted([r for r in runs if r["method"] == method and r["hp"] == experiments.BASELINE[method]],
                         key=lambda r: r["seed"])
        failed = later = 0
        eps, reward = [], []
        print(f"\n{method}, default settings, after the run first held a shortest path for ten checks")
        for r in default:
            first = experiments.first_stable_episode(r["greedy_optimal"])
            fails = sum(1 for ok in r["greedy_optimal"][first:] if not ok)
            failed, later = failed + fails, later + len(r["greedy_optimal"]) - first
            eps.append(experiments.BASELINE[method]["epsilon"] * 0.995 ** first)
            reward.append(float(np.mean(r["rewards"][first:first + 10])))
            print(f"  seed {r['seed']}: from episode {first}, later checks failed {fails}, epsilon then {eps[-1]:.2f}, "
                  f"mean training reward of the next ten episodes {reward[-1]:.1f}")
        print(f"  total: {failed} of {later} later checks failed ({100 * failed / later:.1f}%); "
              f"mean epsilon {np.mean(eps):.2f}, mean reward {np.mean(reward):.1f}")

    # ---- where the failed DQN runs end up
    print("\nDQN runs whose final greedy policy does not reach the goal (first eight positions of the greedy run)")
    for r in sorted(runs, key=lambda r: (r["hp"]["learning_rate"], r["hp"]["discount_factor"], r["hp"]["epsilon"], r["seed"])):
        if r["method"] == "DQN" and not r["final_reached"]:
            cells = [tuple(p) for p in r["final_path"]]
            print(f"  learning rate {r['hp']['learning_rate']:g}, gamma {r['hp']['discount_factor']:g}, "
                  f"epsilon0 {r['hp']['epsilon']:g}, seed {r['seed']}: {cells[:8]}, distinct cells {len(set(cells))}")

    path = draw_value_maps(config, q_star, figure_panels, os.path.join(experiments.RESULTS_DIR, "value_maps.png"))
    print(f"\nwrote {path}")

    if "--stuck-run" in sys.argv:
        stuck_run_values()


def stuck_run_values():
    """Retrain one failing DQN run (learning rate 0.01, seed 0; several minutes) and print the values it ends with."""
    hp = dict(experiments.BASELINE["DQN"], learning_rate=0.01)
    agent, config, res = experiments.train("DQN", hp, 0)
    q = q_values("DQN", agent)
    print(f"\nDQN with learning rate 0.01, seed 0: {res['total_steps']} steps, final greedy run reaches the goal: "
          f"{res['final_reached']}")
    print("  Q at the start cell (up, right, down, left):", np.round(q[0], 2))
    print(f"  value of walking into the border forever, -1 / (1 - gamma): {-1 / (1 - hp['discount_factor']):.1f}")


if __name__ == "__main__":
    main()
