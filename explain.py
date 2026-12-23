"""Draws how the networks think: finds a moment where the two clearly disagree, and saves
two images that explain the decision."""

import os
import sys
import time

import matplotlib
import numpy as np
import pygame
import torch
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.patheffects import withStroke

import screen
from board import COLS, ROWS, TEMPERATURE, BoardAgent, choose_from, load_position, save_position
from screen import CELL, MARGIN
from snake import SnakeGameAI
from state import ONE_HOT, PATH, SAFE, cells_ahead

GAMES = 16  # played at the same time
SECONDS = 45  # how long to look for a good moment
SURE = 0.9  # the board network must give its move at least this chance
FROM_SCORE = 40  # with a shorter snake there is not much to see

WIDTH, DPI = 10.6, 160  # inches and pixels per inch; the texts suit a width of 850 pixels
# moves are named as they look on the screen, because the snake's left can be any direction
WAYS = {(1, 0): "right", (-1, 0): "left", (0, -1): "up", (0, 1): "down"}

# the first of these that is installed; matplotlib brings the last one along
FONTS = ("Noto Sans", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans")
installed = {font.name for font in font_manager.fontManager.ttflist}
matplotlib.rcParams["font.family"] = next(font for font in FONTS if font in installed)


# where a name can go: next to its cell or, if need be, one cell further away
SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
PLACES = [(dx, dy, gap) for gap in (0.7, 1.7) for dx, dy in SIDES]


def rgb(color):
    return tuple(part / 255 for part in color)


BOARD, TEXT, MUTED = rgb(screen.BOARD), rgb(screen.TEXT), rgb(screen.MUTED)
TRACK = rgb(screen.CARD_CHOSEN)  # the empty part of a bar
BLUE, ORANGE = rgb(screen.GOOD), rgb(screen.BAD)
BACKGROUND = rgb(screen.WINDOW)
STEPS_LEFT = LinearSegmentedColormap.from_list(
    "steps left", [rgb((28, 42, 72)), rgb((45, 88, 160)), BLUE, rgb((205, 226, 255))]
)
PALE = (1, 0.86, 0.62)
GLOW = LinearSegmentedColormap.from_list("glow", [(*ORANGE, 0), (*ORANGE, 0.55), (*PALE, 0.95)])
# the same on the dark board, for the scale below the image
GLOW_SCALE = LinearSegmentedColormap.from_list(
    "scale", [BOARD, [0.55 * c + 0.03 for c in ORANGE], [0.95 * c for c in PALE]]
)


class Moment:
    """One situation, and what both networks make of it."""

    def __init__(self, agent, game):
        self.agent, self.game = agent, game
        self.seen = agent.look([game])
        self.allowed = agent.allowed(self.seen)
        with torch.no_grad():
            self.preferences = agent.net(*self.seen)[0]
        self.small, self.board = (
            choose_from(preferences, self.allowed).probs[0].tolist()
            for preferences in (self.seen[4] / TEMPERATURE, self.preferences)
        )
        self.small_move, self.move = (int(np.argmax(p)) for p in (self.small, self.board))
        self.cells = cells_ahead(game)
        self.ways = [
            WAYS[(cell.x - game.head.x) // CELL, (cell.y - game.head.y) // CELL]
            for cell in self.cells
        ]
        self.food_blocked = not self.seen[0][0, PATH].any()
        self.any_safe = bool(self.seen[0][0, SAFE].any())

    def picture(self):
        """The board as the game window shows it, as an array."""
        game, seen = self.game, self.seen
        window = screen.Screen(COLS * CELL, ROWS * CELL)
        thought = self.agent.describe(
            game, seen[0][0].numpy(), torch.tensor(self.board), self.move, 1
        )
        window.draw(game.snake, game.food, game.score, "", thought)
        pixels = pygame.surfarray.array3d(window.window).transpose(1, 0, 2)
        return pixels[MARGIN : MARGIN + ROWS * CELL, MARGIN : MARGIN + COLS * CELL] / 255

    def importance(self):
        """For every cell: how much the preference for the chosen move changes when the
        body and food in the 3 x 3 cells around it are erased."""
        n = ROWS * COLS
        row, col = torch.arange(n) // COLS, torch.arange(n) % COLS
        erased = ((row[:, None] - row).abs() <= 1) & ((col[:, None] - col).abs() <= 1)
        with torch.no_grad():
            changed = self.agent.net(
                *(part.expand(n, *part.shape[1:]) for part in self.seen),
                erased=erased.view(n, ROWS, COLS),
            )[0]
        return (self._lead(changed) - self._lead(self.preferences)).abs().view(ROWS, COLS).numpy()

    def _lead(self, preferences):
        others = [move for move in range(3) if move != self.move and self.allowed[0, move]]
        return preferences[:, self.move] - preferences[:, others].logsumexp(1)


def find_moment(agent):
    """Plays for a while and returns the moment where the networks disagree most clearly."""
    games = [SnakeGameAI(visible=False) for _ in range(GAMES)]
    best, position = 0, None
    until = time.monotonic() + SECONDS
    try:
        while time.monotonic() < until:
            seen = agent.look(games)
            moves, board, _ = agent.choose(seen)
            small = choose_from(seen[4] / TEMPERATURE, agent.allowed(seen)).probs
            sure, choice = board.max(1)
            # how much more the small network would like to do something else
            gap = small.amax(1) - small.gather(1, choice[:, None])[:, 0]
            for i, (game, move) in enumerate(zip(games, moves.tolist())):
                if gap[i] > best and sure[i] > SURE and game.score >= FROM_SCORE:
                    best = gap[i]
                    position = save_position(game) | {"steps_since_food": game.steps_since_food}
                if game.play_step(ONE_HOT[move])[1]:
                    game.reset()
    except KeyboardInterrupt:
        pass  # make do with what was found so far
    if position is None:
        return None
    load_position(games[0], position)
    return Moment(agent, games[0])


class Drawing:
    """An image with a dark background. Heights are inches from the top, so that texts
    keep their distance whatever the height of the image."""

    def __init__(self, height):
        self.height = height
        self.figure = Figure(figsize=(WIDTH, height), dpi=DPI, facecolor=BACKGROUND)

    def text(self, x, y, text, size=11, color=MUTED, **options):
        """y: the line the letters of the first row stand on"""
        for i, row in enumerate(text.split("\n")):
            at = 1 - (y + i * 1.75 * size / 72) / self.height
            self.figure.text(x, at, row, fontsize=size, color=color, **options)

    def title(self, x, y, text):
        self.text(x, y, text, 15, TEXT, weight="bold")

    def axes(self, x, y, w, h):
        """x and w: shares of the width"""
        return self.figure.add_axes((x, 1 - (y + h) / self.height, w, h / self.height))

    def board(self, x, y, w):
        """An empty board. One unit is one cell."""
        axes = self.axes(x, y, w, w * WIDTH * ROWS / COLS)
        axes.set(xlim=(0, COLS), ylim=(ROWS, 0), xticks=[], yticks=[], facecolor=BOARD)
        for side in axes.spines.values():
            side.set_color(rgb(screen.WALL))
        return axes

    def bar(self, x, y, w, share, color, height=0.19):
        for width, fill in ((w, TRACK), (w * share, color)):
            corner = (x, 1 - (y + height / 2) / self.height)
            self.figure.add_artist(
                Rectangle(corner, width, height / self.height, color=fill, linewidth=0)
            )

    def scale(self, y, colors, low, high):
        axes = self.axes(0.39, y, 0.22, 0.15)
        self.figure.colorbar(ScalarMappable(cmap=colors), cax=axes, orientation="horizontal")
        axes.set_axis_off()
        self.text(0.38, y + 0.13, low, 10.5, ha="right")
        self.text(0.62, y + 0.13, high, 10.5)

    def save(self, path):
        self.figure.savefig(path, facecolor=BACKGROUND)


def middle(cell):
    return cell.x / CELL + 0.5, cell.y / CELL + 0.5


def draw_arrow(axes, moment):
    """From the head into the cell the snake moves to, and a little further."""
    x, y = middle(moment.game.head)
    to_x, to_y = middle(moment.cells[moment.move])
    dx, dy = to_x - x, to_y - y
    style = "-|>,head_width=0.32,head_length=0.6"
    tip = np.clip((x + 2.8 * dx, y + 2.8 * dy), 0.1, (COLS - 0.1, ROWS - 0.1))
    axes.annotate(
        "",
        tip,
        (x + 0.55 * dx, y + 0.55 * dy),
        arrowprops={"arrowstyle": style, "color": "white", "lw": 2.4, "shrinkA": 0, "shrinkB": 0},
        zorder=8,
    )


def draw_names(axes, moment, cell_size):
    """Writes head, tail and food next to them, where the text hides as little as possible.
    cell_size: in points"""
    game = moment.game
    named = [(game.head, "head"), (game.snake[-1], "tail"), (game.food, "food")]
    cost = (game.leaves_in > 0).astype(float)
    # the arrow and the three squares next to the head
    x, y = middle(game.head)
    to_x, to_y = middle(moment.cells[moment.move])
    marked = [(x + step * (to_x - x), y + step * (to_y - y)) for step in range(4)]
    marked += [middle(cell) for cell in moment.cells + [cell for cell, _ in named]]
    for x, y in marked:
        if 0 <= x < COLS and 0 <= y < ROWS:
            cost[int(y), int(x)] = 20
    half_w, half_h = 14 / cell_size, 7 / cell_size  # of a name, in cells
    for cell, name in named:
        x, y = middle(cell)
        places = []
        for dx, dy, gap in PLACES:
            at_x = x + dx * (half_w + gap)
            at_y = y + dy * (half_h + gap)
            left, right = at_x - half_w, at_x + half_w
            top, bottom = at_y - half_h, at_y + half_h
            if left < 0 or top < 0 or right > COLS or bottom > ROWS:
                continue
            area = np.s_[int(top) : int(np.ceil(bottom)), int(left) : int(np.ceil(right))]
            places.append((cost[area].sum() + 3 * gap, len(places), at_x, at_y, area))
        _, _, at_x, at_y, area = min(places, key=lambda place: place[:2])
        cost[area] += 20  # keeps the next name away
        axes.text(
            at_x,
            at_y,
            name,
            fontsize=10.5,
            color=TEXT,
            ha="center",
            va="center",
            zorder=9,
            path_effects=[withStroke(linewidth=3, foreground=BOARD)],
        )


def percent(chance):
    if 0.995 <= chance < 1:
        return f"{int(chance * 1000) / 10}%"  # not quite 100%
    return f"{chance:.0%}"


def draw_votes(drawing, x, y, name, inputs, moment, chances, color):
    """What one network thinks of each move."""
    drawing.text(x, y, name, 12.5, TEXT, weight="bold")
    drawing.text(x, y + 0.28, inputs, 10.5)
    for i, chance in enumerate(chances):
        row = y + 0.72 + 0.42 * i
        if i == int(np.argmax(chances)):
            style, fill = {"color": TEXT, "weight": "bold"}, color
        else:
            style, fill = {}, MUTED
        style["size"] = 11.5
        drawing.text(x, row + 0.055, moment.ways[i].capitalize(), **style)
        drawing.bar(x + 0.07, row, 0.31, chance, fill)
        drawing.text(x + 0.448, row + 0.055, percent(chance), ha="right", **style)


def draw_decision(moment, picture, path):
    """The situation, what the board network sees, and how likely each move is."""
    drawing = Drawing(9.55)
    left, right, w = 0.025, 0.513, 0.462
    drawing.title(left, 0.4, "1  The situation")
    if moment.food_blocked:
        note = "Its own body blocks every way to the food right now."
    else:
        note = "The arrow shows which way it will move."
    drawing.text(left, 0.7, f"A real moment at {moment.game.score} points.\n{note}")
    axes = drawing.board(left, 1.15, w)
    axes.imshow(picture, extent=(0, COLS, ROWS, 0))
    draw_arrow(axes, moment)

    drawing.title(right, 0.4, "2  What the board network sees")
    drawing.text(
        right,
        0.7,
        "The brighter a cell, the longer it takes until the body\n"
        "has moved out of it. Black cells are free.",
    )
    axes = drawing.board(right, 1.15, w)
    left_in = np.ma.masked_equal(moment.game.leaves_in, 0)
    axes.imshow(left_in, extent=(0, COLS, ROWS, 0), cmap=STEPS_LEFT, interpolation="nearest")
    game = moment.game
    ends = ((game.head, screen.HEAD), (game.snake[-1], screen.TAIL), (game.food, screen.FOOD))
    for cell, color in ends:
        axes.scatter(*middle(cell), s=46, color=rgb(color), edgecolors=BOARD, zorder=5)
    draw_names(axes, moment, w * WIDTH * 72 / COLS)

    y = 1.15 + w * WIDTH * ROWS / COLS + 0.6
    drawing.title(left, y, "3  How it decides")
    drawing.text(
        left,
        y + 0.28,
        f"The small network would rather go {moment.ways[moment.small_move]}. "
        "The board network starts from that and corrects it.",
    )
    y += 0.9
    draw_votes(
        drawing, left, y, "The small network", "It only gets 20 facts about the board",
        moment, moment.small, ORANGE,
    )
    draw_votes(
        drawing, 0.527, y, "The board network", "It gets the same facts and the whole board",
        moment, moment.board, BLUE,
    )
    n_allowed = int(moment.allowed.sum())
    if not moment.any_safe:
        note = "no move is safe any more, so all three are allowed"
    elif n_allowed == 3:
        note = "all three moves are allowed, because the snake can still reach its tail"
    else:
        note = f"{n_allowed} of the 3 moves are allowed, the other would trap or kill the snake"
    drawing.text(0.5, y + 2.2, "Safety check: " + note, ha="center")
    y += 2.65
    drawing.figure.add_artist(
        FancyBboxPatch(
            (0.31, 1 - (y + 0.21) / drawing.height),
            0.38,
            0.42 / drawing.height,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=rgb(screen.CARD_CHOSEN),
            edgecolor="none",
        )
    )
    outcome = f"The snake goes {moment.ways[moment.move]}"
    drawing.text(0.5, y + 0.07, outcome, 13.5, TEXT, weight="bold", ha="center")
    drawing.save(path)


def draw_focus(moment, picture, path):
    """A heat map of the cells that matter for the decision."""
    drawing = Drawing(9.4)
    drawing.title(0.03, 0.42, "Which parts of the board matter for this decision")
    drawing.text(
        0.03,
        0.73,
        "Each spot of 3 x 3 cells was erased in turn. The brighter a spot, the more this changed "
        f"the network's wish to go {moment.ways[moment.move]}.\n"
        "Empty areas stay dark, because there is nothing to erase.",
    )
    axes = drawing.board(0.03, 1.2, 0.94)
    everywhere = (0, COLS, ROWS, 0)
    gray = picture.mean(2, keepdims=True).repeat(3, 2)
    axes.imshow(0.42 * gray + 0.03, extent=everywhere)
    importance = moment.importance()
    top = max(np.quantile(importance, 0.995), 1e-6)
    axes.imshow(importance, extent=everywhere, cmap=GLOW, vmin=0, vmax=top, interpolation="bicubic")
    # the ends of the snake and the food keep their colors
    visible = np.zeros((*picture.shape[:2], 1))
    game = moment.game
    for cell in (game.head, game.snake[-1], game.food):
        visible[int(cell.y) : int(cell.y) + CELL, int(cell.x) : int(cell.x) + CELL] = 1
    axes.imshow(np.dstack([picture, visible]), extent=everywhere, zorder=4)
    draw_arrow(axes, moment)
    draw_names(axes, moment, 0.94 * WIDTH * 72 / COLS)
    drawing.scale(9.02, GLOW_SCALE, "no effect", "strong effect")
    drawing.save(path)


def explain(path, folder):
    """path: the board network; folder: where the images go"""
    # nothing is shown on the screen, but the picture of the board needs a hidden window
    pygame.display.quit()
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.display.init()
    agent = BoardAgent()
    agent.load(path)
    print(f"Playing with {path.name} for {SECONDS} seconds, to find a moment where the two")
    print("networks clearly disagree. Ctrl+C stops the search earlier.", flush=True)
    moment = find_moment(agent)
    if moment is None:
        sys.exit("Found no such moment. Try again: every search plays new games.")
    print(
        f"Found one at {moment.game.score} points: the small network would rather go "
        f"{moment.ways[moment.small_move]} ({percent(moment.small[moment.small_move])}), "
        f"the board network goes {moment.ways[moment.move]} ({percent(moment.board[moment.move])})."
    )
    folder.mkdir(exist_ok=True)
    try:
        picture = moment.picture()
        for draw, name in ((draw_decision, "decision.png"), (draw_focus, "focus.png")):
            draw(moment, picture, folder / name)
            print("Saved", folder / name)
    except KeyboardInterrupt:
        sys.exit("\nStopped before both images were finished.")
