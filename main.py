"""Snake that teaches itself to play.

python main.py                 stage 1: a small network learns the basics
python main.py board           stage 2: a network that sees the whole board builds on it
python main.py watch           watch the board network play
python main.py watch basics    watch the small network play
python main.py test            play 32 complete games and show the average score
python main.py test basics     the same for the small network
python main.py test rule       the same for a hand-written rule, to compare with
                               (add a number to any test for more or fewer games)
python main.py explain         draw how the networks make a decision, as two images

Training continues from the last run if there is one. Progress is kept in model/: delete
latest.pth and best.pth to start stage 1 over, and board.pth to start stage 2 over. Until
you have trained your own networks, the pretrained ones that come with the project are used.
"""

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from helper import plot

from model import Linear_QNet, QTrainer
from snake import SnakeGameAI
from state import (
    DANGER,
    FOOD,
    N_INPUTS,
    ONE_HOT,
    PATH,
    ROOM,
    SAFE,
    allowed_moves,
    cells_ahead,
    get_state,
)

MAX_MEMORY = 100_000
BATCH_SIZE = 64  # replayed experiences per training step
N_SNAKES = 8  # games played at the same time; the first one is the one shown
TRAIN_EVERY = 4  # update the network once per this many game steps (1 = every step)
MIN_MEMORY = 1000  # collect this many steps before training starts
LR = 0.001
GAMMA = 0.95  # discount rate

EXPLORE_START = 0.3  # share of random moves at the very beginning...
EXPLORE_END = 0.005  # ...and from EXPLORE_STEPS game steps on
EXPLORE_STEPS = 20_000
TEMPERATURE = 0.2  # moves whose expected rewards differ by less than about this are
# picked almost evenly; always taking the top one makes the snake circle forever

SHOW_SECONDS = 20  # length of a look at the first snake...
SHOW_EVERY = 120  # ...and seconds of full-speed training between two looks
REFRESH_SECONDS = 2  # how often the score plot and the status window are redrawn
SAVE_EVERY = 60  # seconds between saves of the latest network
AVERAGE_OVER = 20  # the best network is the one with the best average of this many games

MODEL_DIR = Path(__file__).resolve().parent / "model"
LATEST = MODEL_DIR / "latest.pth"
BEST = MODEL_DIR / "best.pth"
BOARD = MODEL_DIR / "board.pth"
# these come with the project and are never overwritten
PRETRAINED = MODEL_DIR / "pretrained.pth"
PRETRAINED_BOARD = MODEL_DIR / "pretrained_board.pth"
EXPLAINED_DIR = MODEL_DIR.parent / "explained"  # images from the explain command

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


class Agent:
    def __init__(self):
        self.steps = 0  # game steps trained on, over all runs
        self.scores = []  # score of every finished game, over all runs
        self.record_games = []  # indices of games that set a new record
        self.best_average = 0.0
        self.memory = ReplayMemory(MAX_MEMORY, N_INPUTS)
        self.model = Linear_QNet(N_INPUTS, 256, 3)  # input size, hidden size, output size
        self.trainer = QTrainer(self.model, lr=LR, gamma=GAMMA)

    @property
    def record(self):
        return self.scores[self.record_games[-1]] if self.record_games else 0

    @property
    def average(self):
        last = self.scores[-AVERAGE_OVER:]
        return sum(last) / max(1, len(last))

    @property
    def epsilon(self):
        """Share of moves made at random, to discover new things."""
        left = max(0.0, 1 - self.steps / EXPLORE_STEPS)
        return max(EXPLORE_END, EXPLORE_START * left)

    def add_score(self, score):
        """Notes a finished game. True if the average is now the best so far."""
        if score > self.record:
            self.record_games.append(len(self.scores))
        self.scores.append(score)
        if len(self.scores) < AVERAGE_OVER or self.average <= self.best_average:
            return False
        self.best_average = self.average
        return True

    def save(self, path):
        path.parent.mkdir(exist_ok=True)
        # written next to the old file and then swapped in, so that stopping the
        # program halfway through cannot leave a broken file
        unfinished = path.with_suffix(".tmp")
        torch.save(
            {
                "model": self.model.state_dict(),
                "target_model": self.trainer.target_model.state_dict(),
                "optimizer": self.trainer.optimizer.state_dict(),
                "steps": self.steps,
                "scores": self.scores,
                "record_games": self.record_games,
                "best_average": self.best_average,
            },
            unfinished,
        )
        os.replace(unfinished, path)

    def load(self, path):
        saved = torch.load(path, weights_only=True)
        self.model.load_state_dict(saved["model"])
        self.trainer.target_model.load_state_dict(saved["target_model"])
        self.trainer.optimizer.load_state_dict(saved["optimizer"])
        self.steps = saved["steps"]
        self.scores = saved["scores"]
        self.record_games = saved["record_games"]
        self.best_average = saved["best_average"]

    def train(self):
        """One training step on a random batch of past experiences."""
        if len(self.memory) < MIN_MEMORY:
            return
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)
        self.trainer.train_step(
            states, actions, rewards, next_states, dones, allowed_moves(next_states)
        )

    def get_actions(self, states, epsilon):
        """Chooses a move for every game at once. states: (n_games, N_INPUTS).
        Returns the moves (0 straight, 1 right, 2 left), the network's expected
        rewards, and which moves were random."""
        with torch.no_grad():
            q_values = self.model(torch.from_numpy(states)).numpy()
        allowed = allowed_moves(states)
        # adding this noise to q / T and taking the highest picks each move with
        # probability proportional to exp(q / T)
        noisy = q_values / TEMPERATURE + np.random.gumbel(size=q_values.shape)
        moves = np.where(allowed, noisy, -np.inf).argmax(1)
        explore = [random.random() < epsilon for _ in moves]
        for i, random_move in enumerate(explore):
            if random_move:
                moves[i] = random.choice(np.flatnonzero(allowed[i]))
        return moves, q_values, explore

    def describe(self, game, state, q_values, move, explore, game_no, epsilon):
        """What the agent saw and why it chose this move, for the game window."""
        food = " and ".join(
            name
            for name, on in zip(("to the left", "to the right", "above", "below"), state[FOOD])
            if on
        )
        return {
            "q": q_values.tolist(),
            "choice": int(move),
            "random": explore,
            "danger": state[DANGER].tolist(),
            "room": state[ROOM].tolist(),
            "safe": state[SAFE].tolist(),
            "path": state[PATH].tolist(),
            "food": food,
            "cells": cells_ahead(game),
            "explore": epsilon,
            "game": game_no,
            "record": self.record,
            "avg20": self.average,
        }


def train():
    agent = Agent()
    if LATEST.exists():
        agent.load(LATEST)
        print(f"Continuing after {len(agent.scores)} games. Record: {agent.record}")
    try:
        train_loop(agent)
    except KeyboardInterrupt:
        pass
    finally:  # also when the window is closed
        agent.save(LATEST)
        print("Saved to", LATEST)


def train_loop(agent):
    games = [SnakeGameAI(visible=(i == 0)) for i in range(N_SNAKES)]
    shown = games[0]
    states = np.stack([get_state(game) for game in games])
    shown_game_no = len(agent.scores) + 1  # which game number the shown snake is playing
    steps_owed = 0  # game steps not yet paid for with a network update
    now = time.monotonic()
    switch_at = now + SHOW_SECONDS  # when to start or stop showing the first snake
    refresh_at = now
    save_at = now + SAVE_EVERY
    plotted = 0  # number of games in the plot
    while True:
        epsilon = agent.epsilon
        moves, q_values, explore = agent.get_actions(states, epsilon)
        thought = None
        if shown.render or shown.show_all:
            thought = agent.describe(
                shown, states[0], q_values[0], moves[0], explore[0], shown_game_no, epsilon
            )

        for i, game in enumerate(games):
            reward, done, score = game.play_step(ONE_HOT[moves[i]], thought if i == 0 else None)
            state_new = get_state(game)
            # running out of time is not the fault of the last move, and the network
            # cannot see the clock, so it is not taught as the end of the game
            agent.memory.push(states[i], moves[i], reward, state_new, done and not game.timed_out)
            states[i] = state_new

            if done:
                end = "starved" if game.timed_out else "crashed"
                if agent.add_score(score):
                    agent.save(BEST)
                print(
                    f"Game {len(agent.scores)} Score {score} ({end}) "
                    f"Average {agent.average:.1f} Record {agent.record}"
                )
                game.reset()
                states[i] = get_state(game)
                if game is shown:
                    shown_game_no = len(agent.scores) + 1

        agent.steps += N_SNAKES
        steps_owed += N_SNAKES
        while steps_owed >= TRAIN_EVERY:
            agent.train()
            steps_owed -= TRAIN_EVERY

        now = time.monotonic()
        if now >= switch_at:
            shown.render = not shown.render
            switch_at = now + (SHOW_SECONDS if shown.render else SHOW_EVERY)
        if now >= save_at:
            agent.save(LATEST)
            save_at = now + SAVE_EVERY
        if now >= refresh_at:
            if len(agent.scores) > plotted:
                plot(agent.scores, agent.record_games)
                plotted = len(agent.scores)
            if not (shown.render or shown.show_all):
                shown.show_status(
                    [
                        f"Training: {len(agent.scores)} games finished",
                        f"Average of last {AVERAGE_OVER}: {agent.average:.1f}",
                        f"Record: {agent.record}",
                        "Playing now: " + "  ".join(str(game.score) for game in games),
                        f"Next look in {max(0, switch_at - now):.0f} seconds",
                        "SPACE: keep showing",
                    ]
                )
            refresh_at = time.monotonic() + REFRESH_SECONDS


def first_existing(*paths):
    path = next((path for path in paths if path.exists()), None)
    if path is None:
        sys.exit("No network found. Run python main.py first.")
    return path


def watch():
    path = first_existing(BEST, LATEST, PRETRAINED)
    print("Watching", path.name)
    agent = Agent()
    agent.load(path)
    game = SnakeGameAI()
    game_no = 1
    try:
        while True:
            state = get_state(game)
            moves, q_values, explore = agent.get_actions(state[None], epsilon=0)
            thought = agent.describe(game, state, q_values[0], moves[0], explore[0], game_no, 0)
            _, done, score = game.play_step(ONE_HOT[moves[0]], thought)
            if done:
                print(f"Game {game_no} Score {score}")
                game.reset()
                game_no += 1
    except KeyboardInterrupt:
        pass


def test(words):
    """words: what follows "test" on the command line"""
    import evaluate

    n_games = evaluate.GAMES
    if words and words[-1].isdecimal() and int(words[-1]) > 0:
        n_games = int(words.pop())
    if words == []:
        evaluate.test("board", first_existing(BOARD, PRETRAINED_BOARD), n_games)
    elif words == ["basics"]:
        evaluate.test("basics", first_existing(BEST, LATEST, PRETRAINED), n_games)
    elif words == ["rule"]:
        evaluate.test("rule", None, n_games)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    command = " ".join(sys.argv[1:])
    if command == "":
        train()
    elif command == "watch basics":
        watch()
    elif sys.argv[1] == "test":
        test(sys.argv[2:])
    elif command == "explain":
        import explain

        explain.explain(first_existing(BOARD, PRETRAINED_BOARD), EXPLAINED_DIR)
    elif command in ("board", "watch"):
        import board

        if command == "board":
            board.train(BOARD, first_existing(BEST, LATEST, PRETRAINED))
        else:
            path = first_existing(BOARD, PRETRAINED_BOARD)
            print("Watching", path.name)
            board.watch(path)
    else:
        sys.exit(__doc__)
