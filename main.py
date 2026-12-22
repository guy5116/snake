import random

import numpy as np
import torch
from helper import plot

from model import Linear_QNet, QTrainer
from snake import Direction, Point, SnakeGameAI

MAX_MEMORY = 100_000
BATCH_SIZE = 64  # replayed experiences per training step
N_SNAKES = 8  # games played at the same time; the first one is the one shown
TRAIN_EVERY = 4  # update the network once per this many game steps (1 = every step)
MIN_MEMORY = 1000  # collect this many steps before training starts
LR = 0.001
BLOCK = 20
RENDER_EVERY = 100  # show a game of the first snake about once per this many games

# (dx, dy) in clockwise order, matching SnakeGameAI._move
CLOCK_WISE = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
OFFSET = {
    Direction.RIGHT: (BLOCK, 0),
    Direction.DOWN: (0, BLOCK),
    Direction.LEFT: (-BLOCK, 0),
    Direction.UP: (0, -BLOCK),
}


# a network this small runs faster on one CPU thread than spread over many
torch.set_num_threads(1)


class ReplayMemory:
    """Fixed-size store of past moves in numpy arrays; the oldest are overwritten."""

    def __init__(self, capacity, n_features):
        self.states = np.zeros((capacity, n_features), dtype=np.float32)
        self.next_states = np.zeros((capacity, n_features), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.size = 0
        self.pos = 0

    def __len__(self):
        return self.size

    def push(self, state, action, reward, next_state, done):
        i = self.pos
        self.states[i] = state
        self.next_states[i] = next_state
        self.actions[i] = action
        self.rewards[i] = reward
        self.dones[i] = done
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        i = np.random.randint(0, self.size, n)
        return self.states[i], self.actions[i], self.rewards[i], self.next_states[i], self.dones[i]


def cells_ahead(game):
    """The cells reached by going straight, turning right, turning left."""
    head = game.snake[0]
    idx = CLOCK_WISE.index(game.direction)
    cells = []
    for turn in (0, 1, -1):
        dx, dy = OFFSET[CLOCK_WISE[(idx + turn) % 4]]
        cells.append(Point(head.x + dx, head.y + dy))
    return cells


class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0  # randomness
        self.gamma = 0.95  # discount rate
        self.memory = ReplayMemory(MAX_MEMORY, 14)
        self.model = Linear_QNet(14, 256, 3)  # input size, hidden size, output size
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)

    def get_state(self, game):
        ahead = cells_ahead(game)

        state = [
            game.is_collision(ahead[0]),  # danger straight
            game.is_collision(ahead[1]),  # danger right
            game.is_collision(ahead[2]),  # danger left
            game.direction == Direction.LEFT,  # direction
            game.direction == Direction.RIGHT,
            game.direction == Direction.UP,
            game.direction == Direction.DOWN,
            game.food.x < game.head.x,  # food left
            game.food.x > game.head.x,  # food right
            game.food.y < game.head.y,  # food up
            game.food.y > game.head.y,  # food down
            # room behind each move, so the snake can see a dead end before entering it
            game.free_space(ahead[0]),
            game.free_space(ahead[1]),
            game.free_space(ahead[2]),
        ]
        return np.array(state, dtype=np.float32)

    def remember(self, state, action, reward, next_state, done):
        # action is stored as its index (0 straight, 1 right, 2 left)
        self.memory.push(state, action.index(1), reward, next_state, done)

    def train(self):
        """One training step on a random batch of past experiences."""
        if len(self.memory) < MIN_MEMORY:
            return
        self.trainer.train_step(*self.memory.sample(BATCH_SIZE))

    def get_actions(self, states):
        """Chooses a move for every game at once. states: (n_games, 14).
        Returns the moves (0 straight, 1 right, 2 left), the network's expected
        rewards, and which moves were random."""
        self.epsilon = 80 - self.n_games
        with torch.no_grad():
            q_values = self.model(torch.from_numpy(states)).numpy()
        moves = q_values.argmax(1)
        explore = [random.randint(0, 200) < self.epsilon for _ in moves]
        for i, random_move in enumerate(explore):
            if random_move:
                moves[i] = random.randint(0, 2)
        return moves, q_values, explore

    def describe(self, game, state, q_values, move, explore):
        """What the agent saw and why it chose this move, for the game window."""
        food = " and ".join(
            name for name, on in zip(("left", "right", "up", "down"), state[7:11]) if on
        )
        return {
            "q": q_values.tolist(),
            "choice": int(move),
            "random": explore,
            "danger": state[0:3].tolist(),
            "room": state[11:14].tolist(),
            "food": ("to the " + food) if food else "",
            "cells": cells_ahead(game),
            "explore": max(0, self.epsilon) / 201,
        }


def train():
    scores = []
    record_games = []  # indices of games that set a new record
    record = 0
    agent = Agent()
    games = [SnakeGameAI(visible=(i == 0)) for i in range(N_SNAKES)]
    shown = games[0]
    states = np.stack([agent.get_state(game) for game in games])
    shown_game_no = 1  # which game number the shown snake is playing
    show_pending = False  # a RENDER_EVERY mark was passed; show the first snake's next game
    steps_owed = 0  # game steps not yet paid for with a network update
    while True:
        moves, q_values, explore = agent.get_actions(states)
        thought = None
        if shown.render or shown.show_all:
            thought = agent.describe(shown, states[0], q_values[0], moves[0], explore[0])
            thought.update(
                game=shown_game_no,
                record=record,
                avg20=sum(scores[-20:]) / max(1, len(scores[-20:])),
            )

        for i, game in enumerate(games):
            final_move = [0, 0, 0]
            final_move[moves[i]] = 1
            reward, done, score = game.play_step(final_move, thought if i == 0 else None)
            state_new = agent.get_state(game)
            agent.remember(states[i], final_move, reward, state_new, done)
            states[i] = state_new

            if done:
                game.reset()
                agent.n_games += 1
                states[i] = agent.get_state(game)
                scores.append(score)
                if score > record:
                    record = score
                    record_games.append(len(scores) - 1)
                    agent.model.save()

                print("Game", agent.n_games, "Score", score, "Record:", record)
                plot(scores, record_games)

                if agent.n_games % RENDER_EVERY == 0:
                    show_pending = True
                if game is shown:
                    shown.render = show_pending
                    show_pending = False
                    shown_game_no = agent.n_games + 1
                if not (shown.render or shown.show_all):
                    shown.show_status(
                        [
                            f"Training: {agent.n_games} games finished",
                            f"Last score {score}   Record {record}",
                            f"{N_SNAKES} snakes playing at once",
                            "SPACE: show every game",
                        ]
                    )

        steps_owed += N_SNAKES
        while steps_owed >= TRAIN_EVERY:
            agent.train()
            steps_owed -= TRAIN_EVERY


if __name__ == "__main__":
    train()
