"""Everything you see in the game window."""

from functools import lru_cache

import pygame

pygame.init()
# the first of these that is installed; without any, pygame uses its own font
FONTS = "notosans,segoeui,helveticaneue,arial"
SMALL = pygame.font.SysFont(FONTS, 15)
BOLD = pygame.font.SysFont(FONTS, 15, bold=True)
MEDIUM = pygame.font.SysFont(FONTS, 20)
TITLE = pygame.font.SysFont(FONTS, 26, bold=True)
HUGE = pygame.font.SysFont(FONTS, 44, bold=True)

CELL = 20  # pixels
MARGIN = 20  # free space around the board and the panel
PANEL_W = 300  # width of the panel right of the board
PAD = 14  # free space inside a card of the panel

WINDOW = (19, 22, 31)
BOARD = (10, 12, 18)
DOT = (32, 37, 50)  # marks the middle of every free cell
WALL = (62, 71, 94)
CARD = (29, 34, 46)
CARD_CHOSEN = (45, 53, 72)
TRACK = (60, 69, 91)  # the empty part of a bar
TEXT = (238, 241, 248)
MUTED = (158, 168, 190)
GOOD = (96, 165, 250)  # blue and orange differ for color-blind people too
BAD = (251, 146, 60)

BODY = ((132, 120, 255), (56, 136, 246), (14, 140, 128))  # from the head to the tail
SHADES = 48  # steps in which the body changes color
BODY_W = 14  # leaves a gap to the parts of the body in the next cells
HEAD = (255, 209, 64)
TAIL = (120, 250, 180)
FOOD = (255, 90, 95)
LEAF = (150, 220, 130)

MOVE_NAMES = ("Straight", "Right", "Left")
# the way to the next cell on each side, and the angle that turns a picture towards it
SIDES = {(CELL, 0): 0, (0, -CELL): 90, (-CELL, 0): 180, (0, CELL): 270}
FINE = 4  # pictures are drawn this much larger and then shrunk, for smooth edges
BIG = CELL * FINE


@lru_cache(maxsize=300)
def written(text, color, font):
    """Most texts are the same in the next frame, and drawing letters is slow."""
    return font.render(text, True, color)


def picture(paint, background=BOARD):
    """A cell-sized picture. paint gets a surface that is FINE times larger."""
    large = pygame.Surface((BIG, BIG), pygame.SRCALPHA)
    large.fill(background)
    paint(large)
    small = pygame.transform.smoothscale(large, (CELL, CELL))
    return small.convert() if background == BOARD else small


def shade(i):
    """The color of the body, from i = 0 behind the head to SHADES - 1 at the tail."""
    at = i / (SHADES - 1) * (len(BODY) - 1)
    k = min(int(at), len(BODY) - 2)
    return [a + (b - a) * (at - k) for a, b in zip(BODY[k], BODY[k + 1])]


def body_picture(color, ahead, behind, arrow):
    """A piece of the body between two sides of its cell. The arrow points to the head."""
    half, wide = BIG // 2, BODY_W * FINE // 2
    middle = pygame.Vector2(half, half)
    # for a bend: the corner of the cell it goes around
    corner = middle + pygame.Vector2(ahead[0] + behind[0], ahead[1] + behind[1]) * FINE / 2

    def paint(large):
        if corner == middle:
            along = pygame.Rect(0, 0, BIG, 2 * wide) if ahead[0] else pygame.Rect(0, 0, 2 * wide, BIG)
            along.center = middle
            pygame.draw.rect(large, color, along)
        else:
            pygame.draw.circle(large, color, corner, half + wide)
            pygame.draw.circle(large, BOARD, corner, half - wide)
        if arrow:
            tip = pygame.Vector2(ahead[0] - behind[0], ahead[1] - behind[1])
            tip.scale_to_length(BIG * 0.18)
            side = tip.rotate(90)
            at = middle if corner == middle else corner + (middle - corner).normalize() * half
            light = [c + (255 - c) * 0.7 for c in color]
            pygame.draw.polygon(large, light, [at + tip, at - tip + side, at - tip / 3, at - tip - side])

    return picture(paint)


def paint_head(large):  # looks to the right, like the tail
    pygame.draw.rect(
        large, HEAD, large.get_rect(), border_radius=BIG * 9 // 20,
        border_top_left_radius=BIG // 7, border_bottom_left_radius=BIG // 7,
    )
    for y in (0.27, 0.73):
        pygame.draw.circle(large, BOARD, (BIG * 0.62, BIG * y), BIG * 0.15)
        pygame.draw.circle(large, TEXT, (BIG * 0.67, BIG * (y - 0.04)), BIG * 0.05)


def paint_tail(large):
    # how wide it is on its way to the point
    outline = [(0, BODY_W / CELL), (0.35, 0.58), (0.7, 0.34), (0.95, 0.08)]
    upper = [(BIG * x, BIG * (1 - wide) / 2) for x, wide in outline]
    lower = [(x, BIG - y) for x, y in reversed(upper)]
    pygame.draw.polygon(large, TAIL, upper + lower)


def paint_food(large):
    pygame.draw.circle(large, FOOD, (BIG * 0.5, BIG * 0.55), BIG * 0.4)
    pygame.draw.circle(large, TEXT, (BIG * 0.36, BIG * 0.42), BIG * 0.07)
    pygame.draw.ellipse(large, LEAF, (BIG * 0.5, BIG * 0.02, BIG * 0.32, BIG * 0.18))


def frame(color, width):
    """Marks a cell the snake can move to, and leaves what is in the cell visible."""

    def paint(large):
        pygame.draw.rect(large, color, large.get_rect(), width * FINE, 5 * FINE)

    return picture(paint, (0, 0, 0, 0))


class Screen:
    def __init__(self, w, h):
        """w, h: size of the board"""
        self.window = pygame.display.set_mode((w + PANEL_W + 3 * MARGIN, h + 2 * MARGIN))
        pygame.display.set_caption("Snake")
        self.cells = w * h // CELL**2

        # everything that looks the same in every frame is drawn only once
        self.body, self.body_arrow = (
            [
                {a + b: body_picture(shade(i), a, b, arrow) for a in SIDES for b in SIDES if a != b}
                for i in range(SHADES)
            ]
            for arrow in (False, True)
        )
        head, tail = picture(paint_head), picture(paint_tail)
        self.heads = {side: pygame.transform.rotate(head, angle) for side, angle in SIDES.items()}
        self.tails = {side: pygame.transform.rotate(tail, angle) for side, angle in SIDES.items()}
        self.food = picture(paint_food)
        self.chosen_frame, self.other_frame = frame(TEXT, 2), frame(MUTED, 1)

        self.window.fill(WINDOW)
        board = pygame.Rect(MARGIN, MARGIN, w, h)
        pygame.draw.rect(self.window, WALL, board.inflate(4, 4), border_radius=3)
        pygame.draw.rect(self.window, BOARD, board)
        for x in range(board.x, board.right, CELL):
            for y in range(board.y, board.bottom, CELL):
                self.window.fill(DOT, (x + CELL // 2 - 1, y + CELL // 2 - 1, 2, 2))
        panel = pygame.Rect(board.right + MARGIN, MARGIN, PANEL_W, h)
        self.left, self.right = panel.x + PAD, panel.right - PAD  # of the texts in the panel
        self.score_y, self.moves_y, self.speed_y = panel.y, panel.y + 126, panel.y + 406
        for y, height in ((self.score_y, 116), (self.moves_y, 270), (self.speed_y, 74)):
            pygame.draw.rect(self.window, CARD, (panel.x, y, PANEL_W, height), border_radius=10)
        self._text("Score", self.left, self.score_y + 20, MUTED)
        self._row("Speed", "", self.speed_y + 17)
        self._row("LEFT / RIGHT", "slower / faster", self.speed_y + 37, TEXT, MUTED)
        self._row("SPACE", "keep showing", self.speed_y + 57, TEXT, MUTED)
        self.background = self.window.copy()

    def _text(self, text, x, y, color=TEXT, font=SMALL, right=False):
        """y is the middle of the line. x is where it starts, or ends if right is set."""
        image = written(text, color, font)
        if right:
            x -= image.get_width()
        self.window.blit(image, (x, y - image.get_height() // 2 - 1))

    def _row(self, name, value, y, name_color=MUTED, value_color=TEXT, font=SMALL, x=None):
        self._text(name, x or self.left, y, name_color, font)
        self._text(value, self.right, y, value_color, font, right=True)

    def _bar(self, y, share, color, height=6):
        bar = pygame.Rect(self.left, y, self.right - self.left, height)
        pygame.draw.rect(self.window, TRACK, bar, border_radius=3)
        bar.w = int(bar.w * share)
        pygame.draw.rect(self.window, color, bar, border_radius=3)

    def draw(self, snake, food, score, speed, thought):
        """thought: what the agent is about to do. It comes from Agent.describe."""
        self.window.blit(self.background, (0, 0))
        self._draw_snake(snake)
        if food.x >= 0:  # there is none on a full board
            self.window.blit(self.food, (food.x + MARGIN, food.y + MARGIN))

        self._text(str(score), self.left, self.score_y + 57, font=HUGE)
        self._bar(self.score_y + 98, len(snake) / self.cells, HEAD)
        self._text(speed, self.right, self.speed_y + 17, font=BOLD, right=True)
        if thought:
            self._draw_facts(thought, len(snake))
            self._draw_moves(thought)
        pygame.display.flip()

    def _draw_snake(self, snake):
        """One long tube that changes color from head to tail. Parts that only lie next
        to each other have a gap between them, and arrows show which way the snake runs."""
        last = len(snake) - 1
        pieces = []
        for i, ((ax, ay), (x, y), (bx, by)) in enumerate(zip(snake, snake[1:], snake[2:]), 1):
            # the arrows keep to certain cells, so they stay in place while the snake moves
            body = self.body if (x + 2 * y) % (5 * CELL) else self.body_arrow
            image = body[i * SHADES // last][ax - x, ay - y, bx - x, by - y]
            pieces.append((image, (x + MARGIN, y + MARGIN)))
        for pictures, end, next_to in (
            (self.heads, snake[0], snake[1]),
            (self.tails, snake[-1], snake[-2]),
        ):
            image = pictures[end.x - next_to.x, end.y - next_to.y]
            pieces.append((image, (end.x + MARGIN, end.y + MARGIN)))
        self.window.blits(pieces, False)

    def _draw_facts(self, t, length):
        facts = [("Game", str(t["game"]))]
        if t["record"]:
            facts += [("Record", str(t["record"])), ("Avg of last 20", f"{t['avg20']:.1f}")]
        if "explore" in t:
            facts.append(("Random moves", f"{t['explore']:.0%}"))
        facts.append(("Board filled", f"{length / self.cells:.0%}"))
        y = self.score_y + 48 - 9 * (len(facts) - 1)
        for name, value in facts:
            self._row(name, value, y, x=self.left + 104)
            y += 18

    def _draw_moves(self, t):
        # the three cells it is choosing between; the chosen one is white
        for i, cell in enumerate(t["cells"]):
            image = self.chosen_frame if i == t["choice"] else self.other_frame
            self.window.blit(image, (cell.x + MARGIN, cell.y + MARGIN))

        # the small network predicts rewards; the board network gives chances
        chances = "title" in t
        self._text(t.get("title", "Expected reward per move"), self.left, self.moves_y + 19, font=BOLD)
        scale = max(1.0, max(abs(q) for q in t["q"]))
        for i, name in enumerate(MOVE_NAMES):
            y = self.moves_y + 35 + 60 * i
            q = t["q"][i]
            color, font = MUTED, SMALL
            if i == t["choice"]:
                color, font = TEXT, BOLD
                row = (self.left - 7, y, self.right - self.left + 14, 58)
                pygame.draw.rect(self.window, CARD_CHOSEN, row, border_radius=7)
            self._row(name, f"{q:.0%}" if chances else f"{q:+.1f}", y + 13, color, color, font)
            self._bar(y + 26, abs(q) / scale, GOOD if q >= 0 else BAD)
            if t["danger"][i]:
                note, color = "blocked: instant death", BAD
            elif not t["safe"][i]:
                note, color = "trap: no way back to the tail", BAD
            elif t["room"][i] < 1:
                note, color = f"tight: fits {t['room'][i]:.0%} of the snake", BAD
            elif t["path"][i]:
                note, color = "safe, shortest way to the food", GOOD
            else:
                note, color = "safe", MUTED
            self._text(note, self.left, y + 44, color)

        if t["random"]:
            why = "Chose at random (exploring)"
        else:
            safe_q = [q for q, safe in zip(t["q"], t["safe"]) if safe]
            if not safe_q:
                note = "no safe move left"
            elif t["q"][t["choice"]] == max(safe_q):
                note = "best safe move"
            elif chances:  # the board network draws lots with these chances
                note = "a less likely pick"
            else:
                note = "close to the best"
            why = f"Chose {MOVE_NAMES[t['choice']].lower()} ({note})"
        self._text(why, self.left, self.moves_y + 229)
        self._text("Food is " + (t["food"] or "here"), self.left, self.moves_y + 250, MUTED)

    def show_status(self, lines):
        """Shown instead of the board while games are hidden for speed. The first line is
        the title; the others are "name: value" or a plain sentence."""
        self.window.fill(WINDOW)
        card = self.window.get_rect().inflate(-2 * MARGIN, -2 * MARGIN)
        pygame.draw.rect(self.window, CARD, card, border_radius=10)
        x, y = card.x + 40, card.y + 55
        self._text(lines[0], x, y, font=TITLE)
        y += 68
        for line in lines[1:]:
            pygame.draw.line(self.window, TRACK, (x, y - 26), (card.right - 40, y - 26))
            name, colon, value = line.partition(": ")
            self._text(name, x, y, MUTED if colon else TEXT, MEDIUM)
            self._text(value, x + 240, y, font=MEDIUM)
            y += 52
        pygame.display.flip()
