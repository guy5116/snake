"""The second stage: a network that sees the whole board.

It does not start from nothing. It learns a correction to the preferences of the small
network from main.py, so on its first move it plays exactly as well as that one.
"""

import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from helper import plot
from model import Linear_QNet
from snake import SnakeGameAI
from state import (
    DANGER,
    FOOD,
    HEADING,
    N_INPUTS,
    ONE_HOT,
    PATH,
    ROOM,
    SAFE,
    allowed_moves,
    cells_ahead,
    get_state,
)

ROWS, COLS = 24, 32
TEMPERATURE = 0.2  # turns the small network's expected rewards into preferences

N_GAMES = 64  # games played at the same time
STEPS = 64  # moves per game between two rounds of learning
BATCH_SIZE = 512
PASSES = 3  # how often each move is learned from
LR = 0.0005
GAMMA = 0.997  # discount rate; looks much further ahead than the small network
LAMBDA = 0.95  # how far a surprise is passed back to the moves before it
CLIP = 0.2  # how much one round of learning may change the odds of a move
ENTROPY = 0.002  # small bonus for staying undecided, which keeps it exploring

FRESH_GAMES = 0.1  # share of games that start from the beginning; the others continue
# from a saved position, because a new game takes thousands of moves to get difficult
POOL_SIZE = 20_000  # saved positions
POOL_EVERY = 300  # moves of a game between two saved positions
# the first positions come from the small network: this many games, for about as long as a
# game lasts, so that every stage of a game is among them
WARM_UP_GAMES = 8
WARM_UP_MOVES = 80_000
WARM_UP_EVERY = 100  # moves of a game between two saved positions

THREADS = 4
SHOW_SECONDS = 20
SHOW_EVERY = 120
REFRESH_SECONDS = 2
SAVE_EVERY = 60

NEAR = 4  # the close-up reaches this many cells in every direction
# (row, column) step for the headings in the order of get_state: left, right, up, down
STEP = ((0, -1), (0, 1), (-1, 0), (1, 0))
# heading before the move -> heading after going straight, right, left
TURN = torch.tensor([[0, 2, 3], [1, 3, 2], [2, 1, 0], [3, 0, 1]])
# the inputs in get_state that are about one particular move
OWN = torch.tensor([[s.start + move for s in (DANGER, ROOM, SAFE, PATH)] for move in range(3)])


def close_up_offsets():
    """Where the cells of a close-up are in the flattened, padded board, for each
    heading. The close-up is turned so that the snake always moves up in it."""
    width = COLS + 2 * NEAR
    offsets = []
    for d_row, d_col in STEP:
        right_row, right_col = d_col, -d_row
        offsets.append(
            [
                (-a * d_row + b * right_row) * width + (-a * d_col + b * right_col)
                for a in range(-NEAR, NEAR + 1)
                for b in range(-NEAR, NEAR + 1)
            ]
        )
    return torch.tensor(offsets)


CLOSE_UP = close_up_offsets()
STEP = torch.tensor(STEP)


def draw_board(leaves_in, food):
    """The board as six pictures, (n, 6, ROWS, COLS), and the cell the head is in."""
    n = len(leaves_in)
    left = leaves_in.float().view(n, -1)
    head = left.argmax(1)
    pictures = torch.zeros(n, 6, ROWS * COLS)
    pictures[:, 0] = 1  # inside the board; everything outside is 0
    pictures[:, 1] = left > 0  # body
    pictures[:, 2] = (left / 100).clamp(max=1)  # steps until the body leaves, in detail
    pictures[:, 3] = left / (ROWS * COLS)  # the same, over the full range
    pictures[torch.arange(n), 4, head] = 1  # head
    pictures[:, 4] -= (left == 1).float()  # tail
    there = food >= 0
    pictures[torch.arange(n)[there], 5, food[there]] = 1  # food
    return pictures.view(n, 6, ROWS, COLS), head


class BoardNet(nn.Module):
    """Judges each move by a close-up around the cell it leads to, a coarser look at
    the whole board, and the hand-made inputs."""

    def __init__(self):
        super().__init__()
        self.close_up = nn.Linear(4 * (2 * NEAR + 1) ** 2, 64)
        self.conv1 = nn.Conv2d(6, 24, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(24, 32, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.summary = nn.Linear(32 * (ROWS // 4) * (COLS // 4), 64)
        n_inputs = N_INPUTS + 4 + 4 + 2 + 1 + 64 + 24 + 32 + 64
        self.hidden1 = nn.Linear(n_inputs, 128)
        self.hidden2 = nn.Linear(128, 128)
        self.preference = nn.Linear(128, 1)
        self.value = nn.Linear(256, 1)
        # start without any correction to the small network
        for weight in (self.preference.weight, self.preference.bias, self.value.weight):
            nn.init.zeros_(weight)

    def forward(self, states, leaves_in, food, hunger, small_q, erased=None):
        """Returns how much it favours each move, (n, 3), and how well it expects the
        game to go on, (n,). erased: cells to draw without body and food, (n, ROWS, COLS);
        explain.py uses it to find out which ones matter."""
        n = len(states)
        rows = torch.arange(n)[:, None]
        pictures, head = draw_board(leaves_in, food)
        if erased is not None:
            pictures[:, [1, 2, 3, 5]] *= ~erased[:, None]
        length = leaves_in.flatten(1).amax(1).float()
        heading = TURN[states[:, HEADING].argmax(1)]  # after each of the moves

        # the cell each move leads to
        row = (head // COLS)[:, None] + STEP[heading][..., 0]
        col = (head % COLS)[:, None] + STEP[heading][..., 1]

        padded = F.pad(pictures[:, [0, 1, 2, 5]], (NEAR,) * 4).flatten(2)
        centre = (row + NEAR) * (COLS + 2 * NEAR) + col + NEAR
        cells = (centre[..., None] + CLOSE_UP[heading]).clamp(0, padded.shape[2] - 1)
        near = padded.gather(2, cells.view(n, 1, -1).expand(n, 4, -1))
        near = near.view(n, 4, 3, -1).transpose(1, 2).flatten(2)

        half = F.relu(self.conv1(pictures))
        quarter = F.relu(self.conv2(half))
        quarter = quarter + F.relu(self.conv3(quarter))
        summary = F.relu(self.summary(quarter.flatten(1)))
        row, col = row.clamp(0, ROWS - 1), col.clamp(0, COLS - 1)

        x = torch.cat(
            [
                states[:, None].expand(n, 3, N_INPUTS),
                states[:, OWN],
                F.one_hot(heading, 4).float(),
                torch.stack([length / (ROWS * COLS), hunger], 1)[:, None].expand(n, 3, 2),
                (small_q - small_q.mean(1, keepdim=True))[..., None],
                F.relu(self.close_up(near)),
                half[rows, :, row // 2, col // 2],
                quarter[rows, :, row // 4, col // 4],
                summary[:, None].expand(n, 3, 64),
            ],
            2,
        )
        x = F.relu(self.hidden1(x))
        x = F.relu(self.hidden2(x))
        preferences = self.preference(x).squeeze(2) + small_q / TEMPERATURE
        value = self.value(torch.cat([x.mean(1), x.amax(1)], 1)).squeeze(1)
        return preferences, value


def choose_from(preferences, allowed):
    return torch.distributions.Categorical(logits=preferences.masked_fill(~allowed, -1e9))


class BoardAgent:
    def __init__(self):
        self.small = Linear_QNet(N_INPUTS, 256, 3)
        self.net = BoardNet()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=LR, eps=1e-5)
        self.steps = 0  # game steps trained on, over all runs
        self.scores = []  # score of every game finished while training
        self.record_games = []  # indices of games that set a new record

    @property
    def record(self):
        return self.scores[self.record_games[-1]] if self.record_games else 0

    @property
    def average(self):
        last = self.scores[-20:]
        return sum(last) / max(1, len(last))

    def add_score(self, score):
        if score > self.record:
            self.record_games.append(len(self.scores))
        self.scores.append(score)

    def save(self, path):
        path.parent.mkdir(exist_ok=True)
        unfinished = path.with_suffix(".tmp")
        torch.save(
            {
                "small": self.small.state_dict(),
                "net": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "steps": self.steps,
                "scores": self.scores,
                "record_games": self.record_games,
            },
            unfinished,
        )
        os.replace(unfinished, path)

    def load(self, path):
        saved = torch.load(path, weights_only=True)
        self.small.load_state_dict(saved["small"])
        self.net.load_state_dict(saved["net"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.steps = saved["steps"]
        self.scores = saved["scores"]
        self.record_games = saved["record_games"]

    @torch.no_grad()
    def look(self, games):
        """Everything the network is shown, for every game."""
        states = torch.from_numpy(np.stack([get_state(game) for game in games]))
        food = [
            row * COLS + col if row >= 0 else -1
            for row, col in (game._cell(game.food) for game in games)
        ]
        return (
            states,
            torch.from_numpy(np.stack([game.leaves_in for game in games])),
            torch.tensor(food),
            torch.tensor([game.steps_since_food / game.starve_limit() for game in games]),
            self.small(states),
        )

    def allowed(self, seen):
        return torch.from_numpy(allowed_moves(seen[0].numpy()))

    @torch.no_grad()
    def choose_basics(self, seen):
        """Moves of the small network alone and their probabilities. Takes much less time."""
        odds = choose_from(seen[4] / TEMPERATURE, self.allowed(seen))
        return odds.sample(), odds.probs

    @torch.no_grad()
    def choose(self, seen):
        """Moves, their probabilities and everything learn() needs to know about them."""
        preferences, value = self.net(*seen)
        allowed = self.allowed(seen)
        odds = choose_from(preferences, allowed)
        moves = odds.sample()
        return moves, odds.probs, (allowed, moves, odds.log_prob(moves), value)

    def learn(self, history, seen):
        """Proximal policy optimization. history: one (seen, choice, reward, done) per
        step; seen: the situation after the last one."""
        with torch.no_grad():
            next_value = self.net(*seen)[1]
        advantages, advantage = [], 0
        for _, (_, _, _, value), reward, done in reversed(history):
            surprise = reward + GAMMA * next_value * (1 - done) - value
            advantage = surprise + GAMMA * LAMBDA * (1 - done) * advantage
            advantages.append(advantage)
            next_value = value
        advantages = torch.stack(advantages[::-1]).flatten()

        seen = [torch.cat(parts) for parts in zip(*(step[0] for step in history))]
        allowed, moves, log_probs, values = (
            torch.cat(parts) for parts in zip(*(step[1] for step in history))
        )
        targets = advantages + values
        real_choice = allowed.sum(1) > 1  # nothing to learn from a forced move
        mean, std = advantages[real_choice].mean(), advantages[real_choice].std()
        advantages = (advantages - mean) / (std + 1e-6)

        for _ in range(PASSES):
            for i in torch.randperm(len(moves)).split(BATCH_SIZE):
                preferences, value = self.net(*(part[i] for part in seen))
                odds = choose_from(preferences, allowed[i])
                weight = real_choice[i].float() / real_choice[i].sum().clamp(min=1)
                ratio = (odds.log_prob(moves[i]) - log_probs[i]).exp()
                gain = torch.min(
                    ratio * advantages[i], ratio.clamp(1 - CLIP, 1 + CLIP) * advantages[i]
                )
                loss = (
                    -((gain + ENTROPY * odds.entropy()) * weight).sum()
                    + 0.25 * F.mse_loss(value, targets[i])
                )
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.optimizer.step()

    def describe(self, game, state, odds, move, game_no):
        """What the agent saw and why it chose this move, for the game window."""
        food = " and ".join(
            name
            for name, on in zip(("to the left", "to the right", "above", "below"), state[FOOD])
            if on
        )
        return {
            "title": "Chance of picking each move",
            "q": odds.tolist(),
            "choice": int(move),
            "random": False,
            "danger": state[DANGER].tolist(),
            "room": state[ROOM].tolist(),
            "safe": state[SAFE].tolist(),
            "path": state[PATH].tolist(),
            "food": food,
            "cells": cells_ahead(game),
            "game": game_no,
            "record": self.record,
            "avg20": self.average,
        }


def save_position(game):
    return {
        "snake": list(game.snake),
        "head": game.head,
        "direction": game.direction,
        "food": game.food,
        "score": game.score,
        "leaves_in": game.leaves_in.copy(),
    }


def load_position(game, position):
    game.reset()
    for name, value in position.items():
        setattr(game, name, value.copy() if name in ("snake", "leaves_in") else value)


class Window:
    """Shows the first game now and then, and the progress in between."""

    def __init__(self, game):
        self.game = game
        self.switch_at = time.monotonic() + SHOW_SECONDS
        self.refresh_at = 0
        self.game_no = 1  # number of the game being shown

    @property
    def showing(self):
        return self.game.render or self.game.show_all

    def update(self, lines):
        now = time.monotonic()
        if now >= self.switch_at:
            self.game.render = not self.game.render
            self.switch_at = now + (SHOW_SECONDS if self.game.render else SHOW_EVERY)
        if now >= self.refresh_at and not self.showing:
            self.game.show_status(
                [*lines, f"Next look in {self.switch_at - now:.0f} seconds", "SPACE: keep showing"]
            )
            self.refresh_at = now + REFRESH_SECONDS


def train(path, small_path):
    """path: where the board network is kept; small_path: the small network to build on."""
    torch.set_num_threads(min(THREADS, os.cpu_count() or 1))
    agent = BoardAgent()
    if path.exists():
        agent.load(path)
        print(f"Continuing after {agent.steps} steps")
    else:
        agent.small.load_state_dict(torch.load(small_path, weights_only=True)["model"])
        print("Building on", small_path.name)
    try:
        train_loop(agent, path)
    except KeyboardInterrupt:
        pass
    finally:  # also when the window is closed
        if agent.steps:  # otherwise an untrained network would replace the one that comes along
            agent.save(path)
            print("Saved to", path)


def think(agent, games, window, seen, moves, odds):
    """What the game window shows about the first game, or None while it is hidden."""
    if window.showing:
        state = seen[0][0].numpy()
        return agent.describe(games[0], state, odds[0], moves[0], window.game_no)


def collect_positions(agent, games, window):
    """Lets the small network play, and returns positions from all stages of its games."""
    print("Collecting positions to practise from. Training starts after this.")
    pool = []
    for played in range(WARM_UP_MOVES):
        seen = agent.look(games)
        moves, odds = agent.choose_basics(seen)
        thought = think(agent, games, window, seen, moves, odds)
        if thought:  # the record belongs to the board network, which is not playing yet
            thought |= {"title": "Collecting positions first", "record": 0}
        for i, (game, move) in enumerate(zip(games, moves.tolist())):
            if (played + 7 * i) % WARM_UP_EVERY == 0:
                pool.append(save_position(game))
            if game.play_step(ONE_HOT[move], thought if i == 0 else None)[1]:
                game.reset()
        lengths = sorted(game.score for game in games)
        window.update(
            [
                f"Collecting positions: {played / WARM_UP_MOVES:.0%}",
                f"Playing now: {lengths[0]} to {lengths[-1]}",
                "The small network plays first. Training starts after this.",
            ]
        )
    return pool


def train_loop(agent, path):
    games = [SnakeGameAI(visible=(i == 0)) for i in range(N_GAMES)]
    window = Window(games[0])
    pool = collect_positions(agent, games[:WARM_UP_GAMES], window)

    def restart(game):
        if random.random() < FRESH_GAMES:
            game.reset()
        else:
            load_position(game, random.choice(pool))

    for game in games:
        restart(game)
    window.game_no = len(agent.scores) + 1
    rounds = 0
    save_at = time.monotonic() + SAVE_EVERY
    plotted = len(agent.scores)
    seen = agent.look(games)

    while True:
        history = []
        for _ in range(STEPS):
            moves, odds, choice = agent.choose(seen)
            thought = think(agent, games, window, seen, moves, odds)
            rewards = torch.zeros(N_GAMES)
            dones = torch.zeros(N_GAMES)
            for i, (game, move) in enumerate(zip(games, moves.tolist())):
                reward, done, score = game.play_step(ONE_HOT[move], thought if i == 0 else None)
                rewards[i] = reward / 10
                if done:
                    dones[i] = 1
                    agent.add_score(score)
                    print(
                        f"Game {len(agent.scores)} Score {score} "
                        f"Average {agent.average:.1f} Record {agent.record}"
                    )
                    restart(game)
                    if i == 0:
                        window.game_no = len(agent.scores) + 1
                elif (rounds + 7 * i) % POOL_EVERY == 0:
                    if len(pool) < POOL_SIZE:
                        pool.append(save_position(game))
                    else:
                        pool[random.randrange(POOL_SIZE)] = save_position(game)
            history.append((seen, choice, rewards, dones))
            seen = agent.look(games)
            rounds += 1
            lengths = sorted(game.score for game in games)
            window.update(
                [
                    f"Training: {agent.steps:,} steps",
                    f"Finished games: {len(agent.scores)}",
                    f"Average of last 20: {agent.average:.1f}",
                    f"Record: {agent.record}",
                    f"Playing now: {lengths[0]} to {lengths[-1]}",
                ]
            )

        agent.learn(history, seen)
        agent.steps += N_GAMES * STEPS
        if len(agent.scores) > plotted:
            plot(agent.scores, agent.record_games)
            plotted = len(agent.scores)
        if time.monotonic() >= save_at:
            agent.save(path)
            save_at = time.monotonic() + SAVE_EVERY


def watch(path):
    torch.set_num_threads(1)
    agent = BoardAgent()
    agent.load(path)
    game = SnakeGameAI()
    game_no = 1
    try:
        while True:
            seen = agent.look([game])
            moves, odds, _ = agent.choose(seen)
            thought = agent.describe(game, seen[0][0].numpy(), odds[0], moves[0], game_no)
            _, done, score = game.play_step(ONE_HOT[moves[0]], thought)
            if done:
                print(f"Game {game_no} Score {score}")
                agent.add_score(score)
                game.reset()
                game_no += 1
    except KeyboardInterrupt:
        sys.exit()
