import random
import time
from collections import namedtuple
from enum import Enum

import numpy as np
import pygame

from screen import CELL, Screen


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x, y")

BLOCK_SIZE = CELL
SPEED = 30  # steps per second in games that are shown; hidden games run uncapped
SPEEDUPS = (1, 2, 4, 8, 16, None)  # chosen with the arrow keys; None is as fast as possible
MAX_FPS = 60  # at higher speeds, not every step is drawn


def flood_step(region, free, row):
    """Grows a region by one cell in every direction, staying on free cells.
    Boards are integers with one bit per cell, so this moves every cell at once."""
    return (region | region << 1 | region >> 1 | region << row | region >> row) & free


class SnakeGameAI:
    def _update_ui(self, thought=None):
        speedup = SPEEDUPS[self.speedup]
        speed = f"{speedup}x" if speedup else "maximum"
        self.screen.draw(self.snake, self.food, self.score, speed, thought)

    def show_status(self, lines):
        """Shown instead of the board while games are hidden for speed."""
        self.screen.show_status(lines)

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
        self.screen = Screen(w, h) if visible else None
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

    def _safe_to_eat(self, food, free, by_tail):
        """The tail stays put while the snake eats, so it must still be reachable from
        the food once the head is there."""
        row = self.row_bits
        free &= ~food
        if not free:
            return True  # the last free cell: eating wins the game
        area = flood_step(food, free, row)
        while not area & by_tail:
            grown = flood_step(area, free, row) | area
            if grown == area:
                return False
            area = grown
        return True

    def look_ahead(self, cells):
        """What lies behind each of the given cells next to the head. Three lists:
        room: the share of the snake's length that fits in the space reachable from
              the cell (0 = blocked, 1 = enough)
        safe: the tail can be reached from the cell. The tail keeps moving out of the
              way, so a snake that can reach it has a way out. The one exception is
              new food that lands right on that way out.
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
                    if other == food:
                        safe[j] = self._safe_to_eat(food, free, by_tail)
                    else:
                        safe[j] = bool(area & by_tail)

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
