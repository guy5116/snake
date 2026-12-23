"""Plays many complete games without a window, to find out how good a player really is."""

import multiprocessing
import os
import queue
import random
import signal
import statistics
import sys
import time
from collections import Counter

import numpy as np
import torch

from snake import SnakeGameAI
from state import ONE_HOT, PATH, allowed_moves, get_state

GAMES = 32  # unless another number is asked for
BATCH = 8  # games one process plays side by side, which is faster than one at a time
PROCESSES = 4
ENOUGH_GAMES = 20  # with fewer, it is not even clear how uncertain the average is
SEED = 1000  # the same seed plays the same games again


class Rule:
    """The hand-written rule: a shortest safe way to the food, or else any safe move."""

    def moves(self, games):
        states = np.stack([get_state(game) for game in games])
        allowed = allowed_moves(states)
        good = allowed & (states[:, PATH] > 0)
        options = np.where(good.any(1, keepdims=True), good, allowed)
        return (options * np.random.random(options.shape)).argmax(1)


class SmallNetwork:
    def __init__(self, path):
        from main import Agent

        self.agent = Agent()
        self.agent.load(path)

    def moves(self, games):
        states = np.stack([get_state(game) for game in games])
        return self.agent.get_actions(states, epsilon=0)[0]


class BoardNetwork:
    def __init__(self, path):
        from board import BoardAgent

        self.agent = BoardAgent()
        self.agent.load(path)

    def moves(self, games):
        return self.agent.choose(self.agent.look(games))[0].numpy()


PLAYERS = {"board": BoardNetwork, "basics": SmallNetwork, "rule": lambda path: Rule()}


def how_it_ended(game):
    if game.timed_out:
        return "ran out of time"
    return "crashed" if game.food.x >= 0 else "filled the board"


def play_games(player, seed, n):
    """Plays n games side by side and yields (score, ending, moves) as each one ends."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    games = [SnakeGameAI(visible=False) for _ in range(n)]
    moves = 0
    while games:
        moves += 1
        playing = []
        for game, move in zip(games, player.moves(games)):
            _, done, score = game.play_step(ONE_HOT[move])
            if done:
                yield score, how_it_ended(game), moves
            else:
                playing.append(game)
        games = playing


def work(who, path, batches, results):
    """One process: plays its batches and reports every game."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process
    torch.set_num_threads(1)
    player = PLAYERS[who](path)
    for seed, n in batches:
        for result in play_games(player, seed, n):
            results.put(result)


def play_all(who, path, n_games):
    """Yields the result of every game, in the order in which they end."""
    batches = [
        (SEED + i, min(BATCH, n_games - start))
        for i, start in enumerate(range(0, n_games, BATCH))
    ]
    n_processes = min(PROCESSES, os.cpu_count() or 1, len(batches))
    os.environ["SDL_VIDEODRIVER"] = "dummy"  # the processes need no window
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    processes = [
        context.Process(
            target=work, args=(who, path, batches[i::n_processes], results), daemon=True
        )
        for i in range(n_processes)
    ]
    for process in processes:
        process.start()
    try:
        for _ in range(n_games):
            while True:
                try:
                    yield results.get(timeout=1)
                    break
                except queue.Empty:
                    if any(process.exitcode for process in processes):
                        sys.exit("A process stopped unexpectedly, so there is no result.")
    finally:
        for process in processes:
            process.kill()  # terminate() is not enough, because pygame catches that signal


def summary(results):
    """The lines printed at the end. results: (score, ending, moves) of every game."""
    scores = [score for score, _, _ in results]
    average = f"{statistics.mean(scores):.0f}"
    if len(scores) >= ENOUGH_GAMES:
        # the average of endlessly many games is this close in about 19 out of 20 cases
        margin = 1.96 * statistics.stdev(scores) / len(scores) ** 0.5
        average += f"  (give or take {margin:.0f})"
    else:
        average += "  (a rough figure, from so few games)"
    endings = Counter(ending for _, ending, _ in results)
    return [
        f"Average  {average}",
        f"Median   {statistics.median(scores):.0f}",
        f"Best     {max(scores)}",
        f"Worst    {min(scores)}",
        "Endings  " + ", ".join(f"{n} {ending}" for ending, n in endings.most_common()),
    ]


def test(who, path, n_games=GAMES):
    name = path.name if path else "the hand-written rule"
    print(f"Testing {name}: {n_games} complete games. This can take several minutes.")
    started = time.monotonic()
    results = []
    try:
        for result in play_all(who, path, n_games):
            results.append(result)
            print(f"{len(results)} of {n_games}: score {result[0]}, {result[1]}", flush=True)
    except KeyboardInterrupt:
        # the games that end first are the bad ones, so an average now would be misleading
        sys.exit("\nStopped before all games were finished, so there is no result.")
    print()
    print("\n".join(summary(results)))
    print(f"Played in {(time.monotonic() - started) / 60:.1f} minutes")
