import random
import time
from collections import namedtuple
from enum import Enum

import numpy as np
import pygame

pygame.init()
font = pygame.font.SysFont("arial", 25)
small_font = pygame.font.SysFont("arial", 16)


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x, y")

WHITE = (255, 255, 255)
RED = (200, 0, 0)
BODY_FRONT = (70, 110, 255)  # blue behind the head, changing to
BODY_BACK = (0, 150, 110)  # dark green at the tail
GAP = 3  # free pixels around the body in each cell
HEAD = (255, 214, 0)  # yellow
TAIL = (0, 230, 118)  # green
BLACK = (0, 0, 0)

BLOCK_SIZE = 20
SPEED = 30  # steps per second in games that are shown; hidden games run uncapped
SPEEDUPS = (1, 2, 4, 8, 16, None)  # chosen with the arrow keys; None is as fast as possible
MAX_FPS = 60  # at higher speeds, not every step is drawn
PANEL_W = 300  # width of the "thinking" panel right of the board

GREY = (120, 120, 120)
PANEL_BG = (25, 25, 25)
GOOD = (51, 140, 237)  # positive expected reward
BAD = (231, 102, 36)  # negative expected reward
CHOSEN = (255, 255, 255)
MOVE_NAMES = ("Straight", "Right", "Left")


def flood_step(region, free, row):
    """Grows a region by one cell in every direction, staying on free cells.
    Boards are integers with one bit per cell, so this moves every cell at once."""
    return (region | region << 1 | region >> 1 | region << row | region >> row) & free


class SnakeGameAI:
    def _text(self, text, x, y, color=WHITE, f=None):
        self.display.blit((f or small_font).render(text, True, color), (x, y))

    def _update_ui(self, thought=None):
        self.display.fill(BLACK)
        self._draw_body()
        self._draw_tail(self.snake[-1], self.snake[-2])
        self._draw_head(self.snake[0], self.snake[1])

        pygame.draw.rect(
            self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE)
        )
        self._text("Score: " + str(self.score), 0, 0, f=font)
        if thought:
            self._draw_thought(thought)
        pygame.display.flip()

    def _draw_body(self):
        """One long tube that changes color from head to tail. Parts that only lie next
        to each other have a gap between them, so it shows which way the snake runs."""
        width = BLOCK_SIZE - 2 * GAP
        last = len(self.snake) - 1
        for i in range(last - 1, 0, -1):
            pt, ahead = self.snake[i], self.snake[i - 1]
            here = pygame.Rect(pt.x + GAP, pt.y + GAP, width, width)
            color = [a + (b - a) * i // last for a, b in zip(BODY_FRONT, BODY_BACK)]
            # reaches into the next cell, which closes the gap between the two
            joined = here.union(here.move(ahead.x - pt.x, ahead.y - pt.y))
            pygame.draw.rect(self.display, color, joined)

    def _draw_head(self, head, neck):
        """A yellow block with two eyes on the side it is moving towards."""
        pygame.draw.rect(self.display, HEAD, pygame.Rect(head.x, head.y, BLOCK_SIZE, BLOCK_SIZE))
        dx, dy = (head.x - neck.x) // BLOCK_SIZE, (head.y - neck.y) // BLOCK_SIZE
        x, y = head.x + BLOCK_SIZE // 2, head.y + BLOCK_SIZE // 2
        for side in (-5, 5):
            eye = pygame.Rect(0, 0, 5, 5)
            eye.center = (x + 4 * dx + side * dy, y + 4 * dy + side * dx)
            pygame.draw.rect(self.display, BLACK, eye)

    def _draw_tail(self, tail, before):
        """A green point, narrowing away from the body."""
        dx, dy = (tail.x - before.x) // BLOCK_SIZE, (tail.y - before.y) // BLOCK_SIZE
        half = BLOCK_SIZE // 2
        x, y = tail.x + half, tail.y + half
        wide = half - GAP
        base = half + GAP  # reaches into the body, which closes the gap to it
        points = [
            (x - base * dx + wide * dy, y - base * dy + wide * dx),
            (x - base * dx - wide * dy, y - base * dy - wide * dx),
            (x + wide * dx, y + wide * dy),
        ]
        pygame.draw.polygon(self.display, TAIL, points)

    def _draw_thought(self, t):
        """Shows the decision the agent is about to make. t comes from Agent.describe."""
        # the three cells it is choosing between; the chosen one is white
        for i, pt in enumerate(t["cells"]):
            color = CHOSEN if i == t["choice"] else GREY
            pygame.draw.rect(
                self.display, color, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE), 2
            )

        x = self.w + 12
        pygame.draw.rect(self.display, PANEL_BG, pygame.Rect(self.w, 0, PANEL_W, self.h))
        self._text(f"Game {t['game']}", x, 10, f=font)
        if t["record"]:
            self._text(f"Record {t['record']}   Avg of last 20: {t['avg20']:.1f}", x, 46)
        if "explore" in t:
            self._text(f"Random moves: {t['explore']:.0%}", x, 68, GREY)

        # the small network predicts rewards; the board network gives chances
        self._text(t.get("title", "Expected reward per move"), x, 108)
        scale = max(1.0, max(abs(q) for q in t["q"]))
        y = 134
        for i, name in enumerate(MOVE_NAMES):
            chosen = i == t["choice"]
            q = t["q"][i]
            self._text(("> " if chosen else "   ") + name, x, y, CHOSEN if chosen else GREY)
            self._text(f"{q:.0%}" if "title" in t else f"{q:+.1f}", x + 190, y, CHOSEN if chosen else GREY)
            bar = int(abs(q) / scale * 150)
            pygame.draw.rect(self.display, (50, 50, 50), pygame.Rect(x, y + 22, 150, 8))
            pygame.draw.rect(self.display, GOOD if q >= 0 else BAD, pygame.Rect(x, y + 22, bar, 8))
            if t["danger"][i]:
                note, color = "blocked: instant death", BAD
            elif t["room"][i] < 1:
                note, color = f"tight: fits {t['room'][i]:.0%} of the snake", BAD
            elif not t["safe"][i]:
                note, color = "trap: no way back to the tail", BAD
            elif t["path"][i]:
                note, color = "safe, shortest way to the food", GOOD
            else:
                note, color = "safe", GREY
            self._text(note, x, y + 34, color)
            y += 66

        if t["random"]:
            why = "Chose at random (exploring)"
        else:
            safe_q = [q for q, safe in zip(t["q"], t["safe"]) if safe]
            if not safe_q:
                note = "no safe move left"
            elif t["q"][t["choice"]] == max(safe_q):
                note = "best safe move"
            elif "title" in t:  # the board network draws lots with these chances
                note = "a less likely pick"
            else:
                note = "close to the best"
            why = f"Chose {MOVE_NAMES[t['choice']].lower()} ({note})"
        self._text(why, x, y + 6)
        self._text("Food is " + (t["food"] or "here"), x, y + 30, GREY)
        speedup = SPEEDUPS[self.speedup]
        speed = f"{speedup}x" if speedup else "maximum"
        self._text(f"Speed: {speed}", x, self.h - 70)
        self._text("LEFT / RIGHT: slower / faster", x, self.h - 48, GREY)
        self._text("SPACE: keep showing", x, self.h - 26, GREY)

    def show_status(self, lines):
        """Shown instead of the board while games are hidden for speed."""
        self.display.fill(BLACK)
        for i, line in enumerate(lines):
            self._text(line, 20, 20 + 34 * i, f=font)
        pygame.display.flip()

    def __init__(self, w=640, h=480, visible=True):  # dimensions
        self.w = w
        self.h = h
        # one bit per cell, plus an always-blocked column so that a step off the
        # right edge does not wrap around to the next row
        self.cols = w // BLOCK_SIZE
        self.rows = h // BLOCK_SIZE
        self.row_bits = self.cols + 1
        self.board = sum(
            ((1 << self.cols) - 1) << (r * self.row_bits) for r in range(self.rows)
        )
        # only the visible game owns the window; the others just play
        self.visible = visible
        self.display = pygame.display.set_mode((self.w + PANEL_W, self.h)) if visible else None
        if visible:
            pygame.display.set_caption("Snake")
        self.render = visible  # draw this game? main.py switches it on and off
        self.show_all = False  # SPACE toggles drawing all the time
        self.speedup = 0  # position in SPEEDUPS
        self.drawn_at = 0
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):  # game state
        self.direction = Direction.RIGHT
        self.head = Point(self.w // 2, self.h // 2)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - (2 * BLOCK_SIZE), self.head.y),
        ]
        # for every cell, the steps until the body leaves it: 1 at the tail, the
        # snake's length at the head, 0 where it is free
        self.leaves_in = np.zeros((self.rows, self.cols), dtype=np.int16)
        for i, pt in enumerate(self.snake):
            self.leaves_in[self._cell(pt)] = len(self.snake) - i
        self.score = 0
        self.food = None
        self._place_food()
        self.steps_since_food = 0
        self.timed_out = False  # the last game ended by starving, not by crashing

    def _place_food(self):
        taken = set(self.snake)
        free = [
            Point(x, y)
            for x in range(0, self.w, BLOCK_SIZE)
            for y in range(0, self.h, BLOCK_SIZE)
            if (x, y) not in taken
        ]
        # a full board has no room for food: the game is won
        self.food = random.choice(free) if free else Point(-BLOCK_SIZE, -BLOCK_SIZE)
        return bool(free)

    def is_collision(self, pt=None):
        if pt is None:  # pt is the head of the snake
            pt = self.head
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True  # if snake hits the side
        if pt in self.snake[1:]:
            return True  # if snake hits itself
        return False

    def _cell(self, pt):
        return pt.y // BLOCK_SIZE, pt.x // BLOCK_SIZE

    def _bit(self, pt):
        x, y = pt.x // BLOCK_SIZE, pt.y // BLOCK_SIZE
        if 0 <= x < self.cols and 0 <= y < self.rows:
            return 1 << (y * self.row_bits + x)
        return 0

    def look_ahead(self, cells):
        """What lies behind each of the given cells next to the head. Three lists:
        room: the share of the snake's length that fits in the space reachable from
              the cell (0 = blocked, 1 = enough)
        safe: the tail can be reached from the cell. The tail keeps moving out of the
              way, so a snake that can reach it always has a way out.
        path: the cell is on a shortest way to the food"""
        row = self.row_bits
        body = 0
        for pt in self.snake:
            body |= self._bit(pt)
        free = self.board & ~body
        length = len(self.snake)
        tail = self._bit(self.snake[-1])
        food = self._bit(self.food)
        by_tail = tail << 1 | tail >> 1 | tail << row | tail >> row
        starts = [self._bit(pt) & free for pt in cells]

        room = [0.0] * len(cells)
        safe = [False] * len(cells)
        for i, start in enumerate(starts):
            if not start or room[i]:  # blocked, or part of an area already measured
                continue
            area = start
            while True:
                grown = flood_step(area, free, row)
                if grown == area:
                    break
                area = grown
                if area & by_tail and area.bit_count() >= length:
                    break
            size = area.bit_count()
            for j, other in enumerate(starts):
                if other & area:
                    room[j] = min(1.0, size / length)
                    # the tail stays put while the snake eats, so food in a
                    # one-cell pocket is a trap even right next to the tail
                    safe[j] = bool(area & by_tail) and (size > 1 or other != food)

        # spread out from the food; the first cells it touches are the closest
        wanted = starts[0] | starts[1] | starts[2]
        area = food & free
        while area and not area & wanted:
            grown = flood_step(area, free, row)
            if grown == area:
                break
            area = grown
        path = [bool(start & area) for start in starts]
        return room, safe, path

    def starve_limit(self):
        """Steps allowed without eating: enough to cross the whole board twice."""
        return min(100 * len(self.snake), 2 * self.cols * self.rows)

    def play_step(self, action, thought=None):
        self.steps_since_food += 1
        if self.visible:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    quit()
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.show_all = not self.show_all
                    elif event.key == pygame.K_RIGHT:
                        self.speedup = min(self.speedup + 1, len(SPEEDUPS) - 1)
                    elif event.key == pygame.K_LEFT:
                        self.speedup = max(self.speedup - 1, 0)
            if self.render or self.show_all:
                speed = SPEED * (SPEEDUPS[self.speedup] or 0)  # 0: no limit
                now = time.monotonic()
                if 0 < speed <= MAX_FPS or now - self.drawn_at >= 1 / MAX_FPS:
                    # drawn before the move, so the panel shows the decision being made
                    self._update_ui(thought)
                    self.drawn_at = now
                self.clock.tick(speed)
        self._move(action)
        self.snake.insert(0, self.head)
        reward = 0
        game_over = False
        if self.is_collision():
            game_over = True
            reward = -10
            return reward, game_over, self.score
        if self.head == self.food:
            self.score += 1
            reward = 10
            self.steps_since_food = 0
            game_over = not self._place_food()
        else:
            self.snake.pop()
            self.leaves_in[self.leaves_in > 0] -= 1
            if self.steps_since_food > self.starve_limit():
                game_over = self.timed_out = True
        self.leaves_in[self._cell(self.head)] = len(self.snake)
        return reward, game_over, self.score

    def _move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)
        if np.array_equal(action, [1, 0, 0]):  # straight
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):  # right turn
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]
        else:  # [0,0,1] aka left turn
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]
        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)
