"""What the snake is told about its situation."""

import numpy as np

from snake import BLOCK_SIZE, Direction, Point

# what get_state puts where
N_INPUTS = 20
DANGER = slice(0, 3)
HEADING = slice(3, 7)
FOOD = slice(7, 11)
ROOM = slice(11, 14)
SAFE = slice(14, 17)
PATH = slice(17, 20)

# (dx, dy) in clockwise order, matching SnakeGameAI._move
CLOCK_WISE = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
OFFSET = {
    Direction.RIGHT: (BLOCK_SIZE, 0),
    Direction.DOWN: (0, BLOCK_SIZE),
    Direction.LEFT: (-BLOCK_SIZE, 0),
    Direction.UP: (0, -BLOCK_SIZE),
}
ONE_HOT = ([1, 0, 0], [0, 1, 0], [0, 0, 1])  # straight, right, left


def cells_ahead(game):
    """The cells reached by going straight, turning right, turning left."""
    head = game.snake[0]
    idx = CLOCK_WISE.index(game.direction)
    cells = []
    for turn in (0, 1, -1):
        dx, dy = OFFSET[CLOCK_WISE[(idx + turn) % 4]]
        cells.append(Point(head.x + dx, head.y + dy))
    return cells


def allowed_moves(states):
    """The moves the agent may choose from, (n, 3): the safe ones, or all if none is."""
    safe = states[:, SAFE] > 0
    return safe | ~safe.any(1, keepdims=True)


def get_state(game):
    """The 20 hand-made inputs."""
    room, safe, path = game.look_ahead(cells_ahead(game))

    state = [
        room[0] == 0,  # danger straight
        room[1] == 0,  # danger right
        room[2] == 0,  # danger left
        game.direction == Direction.LEFT,  # direction
        game.direction == Direction.RIGHT,
        game.direction == Direction.UP,
        game.direction == Direction.DOWN,
        game.food.x < game.head.x,  # food left
        game.food.x > game.head.x,  # food right
        game.food.y < game.head.y,  # food up
        game.food.y > game.head.y,  # food down
        *room,  # room behind each move
        *safe,  # can the tail still be reached after each move
        *path,  # is each move on a shortest way to the food
    ]
    return np.array(state, dtype=np.float32)
