import matplotlib.pyplot as plt
import numpy as np

plt.ion()

# the colors of the game window
BACKGROUND = "#13161f"
ABOVE = "#60a5fa"  # blue
BELOW = "#fb923c"  # orange
RECORD = "#ffd140"  # yellow
INK = "#eef1f8"
MUTED = "#9ea8be"
FAINT = "#3c455b"


def rolling_mean(values, window):
    """Mean of the last `window` values at every position (shorter at the start)."""
    values = np.asarray(values, dtype=float)
    total = np.cumsum(values)
    total[window:] = total[window:] - total[:-window]
    return total / np.minimum(np.arange(1, len(values) + 1), window)


def plot(scores, record_games):
    """scores: score of every game so far; record_games: indices of record-breaking games."""
    scores = np.asarray(scores)
    games = np.arange(1, len(scores) + 1)
    avg20 = rolling_mean(scores, 20)
    avg100 = rolling_mean(scores, 100)
    # each game is judged against the 20-game average as it stood before that game
    before = np.concatenate(([scores[0]], avg20[:-1]))
    above = scores > before

    plt.clf()
    plt.gcf().set_facecolor(BACKGROUND)
    ax = plt.gca()
    ax.set_facecolor(BACKGROUND)
    ax.tick_params(colors=MUTED)
    ax.plot(games, scores, color=FAINT, linewidth=0.8, zorder=1)
    ax.scatter(games[above], scores[above], s=14, marker="^", color=ABOVE,
               label="Above the 20-game average", zorder=2)
    ax.scatter(games[~above], scores[~above], s=14, marker="v", color=BELOW,
               label="At or below the 20-game average", zorder=2)
    ax.plot(games, avg100, color=MUTED, linewidth=1.5, linestyle="--",
            label="Average of last 100 games", zorder=3)
    ax.plot(games, avg20, color=INK, linewidth=2, label="Average of last 20 games", zorder=4)
    if record_games:
        idx = np.asarray(record_games)
        ax.scatter(games[idx], scores[idx], s=130, marker="*", color=RECORD,
                   edgecolors=BACKGROUND, linewidths=0.6, label="Record breaker", zorder=5)
        last = idx[-1]  # label only the current record
        ax.annotate(str(scores[last]), (games[last], scores[last]), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)

    verdict = "▲ above" if above[-1] else "▼ at or below"
    title = (f"Game {len(scores)}: score {scores[-1]}, {verdict} "
             f"the 20-game average ({before[-1]:.1f})")
    if record_games and record_games[-1] == len(scores) - 1:
        title += "  ★ NEW RECORD"
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel("Game", color=MUTED)
    ax.set_ylabel("Score", color=MUTED)
    ax.set_ylim(bottom=-0.03 * max(1, scores.max()))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(FAINT)
    ax.grid(axis="y", color=FAINT, linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=INK)
    plt.show(block=False)
    plt.pause(0.001)
